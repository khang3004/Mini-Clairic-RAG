"""Autonomous SQuAD 2.0 downloader, GroupShuffleSplit, Hybrid Retrieval & 3-bucket synthesis."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.hybrid_retriever import HybridRetriever, normalize_text

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def extract_evidence_span(chunk: str, char_start: int, char_end: int) -> str:
    """Return the exact sentence in chunk containing [char_start, char_end)."""
    pos = 0
    for part in SENT_SPLIT_RE.split(chunk):
        start = chunk.find(part, pos)
        if start == -1:
            continue
        end = start + len(part)
        if start <= char_start and char_end <= end:
            return part
        pos = end
    # Fallback when punctuation splits across answer boundaries (e.g. "U.S. Army" at char_start=0).
    left_hits = [idx + 2 for sep in (". ", "! ", "? ") if (idx := chunk.rfind(sep, 0, char_start)) != -1]
    left = min(max(left_hits, default=0), char_start)
    right_hits = [idx + 1 for sep in (". ", "! ", "? ") if (idx := chunk.find(sep, char_end)) != -1]
    right = max(min(right_hits, default=len(chunk)), char_end)
    span = chunk[left:right].strip()
    ans = chunk[char_start:char_end]
    return span if (ans in span and span in chunk) else ans


def align_answer_span(chunk: str, answer: str, raw_start: int) -> tuple[int, int] | None:
    """Verify or re-align answer substring inside normalized chunk."""
    ans_norm = normalize_text(answer)
    if not ans_norm:
        return None
    if 0 <= raw_start and chunk[raw_start : raw_start + len(ans_norm)] == ans_norm:
        return raw_start, raw_start + len(ans_norm)
    idx = chunk.find(ans_norm)
    if idx != -1:
        return idx, idx + len(ans_norm)
    return None


def compute_chunk_score(
    is_gold: bool,
    same_article: bool,
    cosine_sim: float,
) -> float:
    if is_gold:
        return 5.0
    s = float(np.clip(cosine_sim, 0.0, 1.0))
    if same_article:
        return round(0.5 + 2.0 * s, 6)
    return round(0.5 * s, 6)


def filter_rows_by_titles(rows: list[dict[str, Any]], titles: set[str]) -> list[dict[str, Any]]:
    return [r for r in rows if r["title"] in titles]


def subsample_titles(rows: list[dict[str, Any]], max_articles: int | None, rng: random.Random) -> list[dict[str, Any]]:
    if max_articles is None:
        return rows
    unique_titles = sorted({r["title"] for r in rows})
    if len(unique_titles) <= max_articles:
        return rows
    chosen = set(rng.sample(unique_titles, max_articles))
    return filter_rows_by_titles(rows, chosen)


def pick_fallback_distractors(
    corpus_len: int,
    exclude: set[int],
    needed: int,
    rng: random.Random,
) -> list[int]:
    pool = [i for i in range(corpus_len) if i not in exclude]
    if len(pool) <= needed:
        return pool
    return rng.sample(pool, needed)


def synthesize_split(
    split_name: str,
    rows: list[dict[str, Any]],
    target_size: int,
    bucket_ratios: list[float],
    cfg: dict[str, Any],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    data_cfg = cfg["data"]
    processed_dir = ROOT / data_cfg["processed_dir"]

    # Build unique per-split corpus (zero cross-split contamination).
    seen_texts: dict[str, int] = {}
    corpus: list[dict[str, str]] = []
    for r in rows:
        ctx = normalize_text(r["context"])
        if ctx not in seen_texts:
            seen_texts[ctx] = len(corpus)
            corpus.append({"text": ctx, "article_title": r["title"]})

    assert len(corpus) >= 4, f"Split {split_name} needs >=4 unique contexts, got {len(corpus)}"

    cache_dir = processed_dir / "retrieval_index" / split_name
    retriever = HybridRetriever.build_or_load(
        corpus=corpus,
        cache_dir=cache_dir,
        dense_model_name=data_cfg["dense_model"],
        rrf_k=data_cfg.get("rrf_k", 60),
        rrf_candidates=data_cfg.get("rrf_candidates", 50),
    )

    answerable_pool: list[dict[str, Any]] = []
    impossible_pool: list[dict[str, Any]] = []
    for r in rows:
        ctx = normalize_text(r["context"])
        doc_idx = seen_texts[ctx]
        q = normalize_text(r["question"])
        answers = r["answers"]["text"]
        starts = r["answers"]["answer_start"]
        if answers:
            ans_norm = normalize_text(answers[0])
            span = align_answer_span(ctx, ans_norm, int(starts[0]))
            if span is None:
                continue
            answerable_pool.append(
                {
                    "id": r["id"],
                    "article_title": r["title"],
                    "question": q,
                    "gold_doc_idx": doc_idx,
                    "gold_answer": ctx[span[0] : span[1]],
                    "raw_char_start": span[0],
                    "raw_char_end": span[1],
                }
            )
        else:
            impossible_pool.append(
                {
                    "id": r["id"],
                    "article_title": r["title"],
                    "question": q,
                    "gold_doc_idx": doc_idx,
                }
            )

    rng.shuffle(answerable_pool)
    rng.shuffle(impossible_pool)

    n_pos = round(target_size * bucket_ratios[0])
    n_sem = round(target_size * bucket_ratios[1])
    n_miss = target_size - n_pos - n_sem

    # Disjoint answerable subsets for Bucket 1 (positive) and Bucket 3 (retrieval_miss).
    pos_items = answerable_pool[:n_pos]
    miss_items = answerable_pool[n_pos : n_pos + n_miss]
    sem_items = impossible_pool[:n_sem]

    if len(pos_items) < n_pos or len(miss_items) < n_miss or len(sem_items) < n_sem:
        raise ValueError(
            f"Insufficient items in {split_name}: "
            f"pos={len(pos_items)}/{n_pos}, sem={len(sem_items)}/{n_sem}, miss={len(miss_items)}/{n_miss}. "
            "Increase max_articles_per_split or reduce target size."
        )

    all_queries = [x["question"] for x in pos_items] + [x["question"] for x in sem_items] + [x["question"] for x in miss_items]
    retrieved_lists, q_embs = retriever.retrieve_batch(all_queries, top_k=25)

    samples: list[dict[str, Any]] = []
    offset = 0

    # Bucket 1 — Positive (is_null = 0)
    for i, item in enumerate(pos_items):
        q_idx = offset + i
        gold_idx = item["gold_doc_idx"]
        distractors = [d for d in retrieved_lists[q_idx] if d != gold_idx][:2]
        if len(distractors) < 2:
            distractors += pick_fallback_distractors(len(corpus), {gold_idx, *distractors}, 2 - len(distractors), rng)

        doc_ids = [gold_idx] + distractors[:2]
        rng.shuffle(doc_ids)
        gold_chunk_idx = doc_ids.index(gold_idx)

        chunks = [corpus[d]["text"] for d in doc_ids]
        gold_chunk = chunks[gold_chunk_idx]
        c_start, c_end = item["raw_char_start"], item["raw_char_end"]
        ans = item["gold_answer"]
        assert gold_chunk[c_start:c_end] == ans
        evidence_span = extract_evidence_span(gold_chunk, c_start, c_end)
        assert ans in evidence_span and evidence_span in gold_chunk

        scores = [
            compute_chunk_score(
                is_gold=(k == gold_chunk_idx),
                same_article=(corpus[d]["article_title"] == item["article_title"]),
                cosine_sim=retriever.cosine_similarity(q_embs[q_idx], d),
            )
            for k, d in enumerate(doc_ids)
        ]

        samples.append(
            {
                "id": f"{split_name}_pos_{item['id']}",
                "article_title": item["article_title"],
                "bucket": "positive",
                "is_null": 0,
                "question": item["question"],
                "chunks": chunks,
                "chunk_titles": [corpus[d]["article_title"] for d in doc_ids],
                "chunk_scores": scores,
                "gold_chunk_idx": gold_chunk_idx,
                "answer": ans,
                "evidence_span": evidence_span,
                "char_start": c_start,
                "char_end": c_end,
            }
        )
    offset += len(pos_items)

    # Bucket 2 — Semantic Unanswerable (is_null = 1)
    for i, item in enumerate(sem_items):
        q_idx = offset + i
        confusing_idx = item["gold_doc_idx"]
        distractors = [d for d in retrieved_lists[q_idx] if d != confusing_idx][:2]
        if len(distractors) < 2:
            distractors += pick_fallback_distractors(len(corpus), {confusing_idx, *distractors}, 2 - len(distractors), rng)

        doc_ids = [confusing_idx] + distractors[:2]
        rng.shuffle(doc_ids)
        scores = [
            compute_chunk_score(
                is_gold=False,
                same_article=(corpus[d]["article_title"] == item["article_title"]),
                cosine_sim=retriever.cosine_similarity(q_embs[q_idx], d),
            )
            for d in doc_ids
        ]

        samples.append(
            {
                "id": f"{split_name}_sem_{item['id']}",
                "article_title": item["article_title"],
                "bucket": "unanswerable_semantic",
                "is_null": 1,
                "question": item["question"],
                "chunks": [corpus[d]["text"] for d in doc_ids],
                "chunk_titles": [corpus[d]["article_title"] for d in doc_ids],
                "chunk_scores": scores,
                "gold_chunk_idx": None,
                "answer": None,
                "evidence_span": None,
                "char_start": None,
                "char_end": None,
            }
        )
    offset += len(sem_items)

    # Bucket 3 — Retrieval-Miss Negative (is_null = 1; exclude gold & answer-bearing chunks)
    for i, item in enumerate(miss_items):
        q_idx = offset + i
        gold_idx = item["gold_doc_idx"]
        ans_lower = item["gold_answer"].lower()
        excluded = {gold_idx}
        distractors = [
            d
            for d in retrieved_lists[q_idx]
            if d != gold_idx and ans_lower not in corpus[d]["text"].lower()
        ][:3]
        if len(distractors) < 3:
            extra_pool = [
                d
                for d in range(len(corpus))
                if d not in excluded and d not in distractors and ans_lower not in corpus[d]["text"].lower()
            ]
            if len(extra_pool) >= 3 - len(distractors):
                distractors += rng.sample(extra_pool, 3 - len(distractors))
            else:
                distractors += pick_fallback_distractors(len(corpus), excluded | set(distractors), 3 - len(distractors), rng)

        doc_ids = distractors[:3]
        scores = [
            compute_chunk_score(
                is_gold=False,
                same_article=(corpus[d]["article_title"] == item["article_title"]),
                cosine_sim=retriever.cosine_similarity(q_embs[q_idx], d),
            )
            for d in doc_ids
        ]

        samples.append(
            {
                "id": f"{split_name}_miss_{item['id']}",
                "article_title": item["article_title"],
                "bucket": "retrieval_miss",
                "is_null": 1,
                "question": item["question"],
                "chunks": [corpus[d]["text"] for d in doc_ids],
                "chunk_titles": [corpus[d]["article_title"] for d in doc_ids],
                "chunk_scores": scores,
                "gold_chunk_idx": None,
                "answer": None,
                "evidence_span": None,
                "char_start": None,
                "char_end": None,
            }
        )

    rng.shuffle(samples)

    out_path = processed_dir / f"{split_name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    bucket_counts: dict[str, int] = defaultdict(int)
    chunk_lens: list[int] = []
    for s in samples:
        bucket_counts[s["bucket"]] += 1
        chunk_lens.extend(len(c.split()) for c in s["chunks"])

    stats = {
        "n_samples": len(samples),
        "n_articles": len({s["article_title"] for s in samples}),
        "n_corpus_chunks": len(corpus),
        "buckets": dict(bucket_counts),
        "mean_chunk_words": round(float(np.mean(chunk_lens)), 2),
        "max_chunk_words": int(np.max(chunk_lens)),
        "output_path": str(out_path.relative_to(ROOT)),
    }
    return samples, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    rng = random.Random(seed)
    data_cfg = cfg["data"]
    raw_dir = ROOT / data_cfg["raw_dir"]
    processed_dir = ROOT / data_cfg["processed_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"[DATA] Loading {data_cfg['dataset_name']} (cache={raw_dir})...")
    ds = load_dataset(data_cfg["dataset_name"], cache_dir=str(raw_dir))

    test_rows = list(ds["validation"])
    test_titles_all = {r["title"] for r in test_rows}

    raw_train_rows = [r for r in ds["train"] if r["title"] not in test_titles_all]
    groups = [r["title"] for r in raw_train_rows]
    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=float(data_cfg.get("val_split_ratio", 0.1)),
        random_state=seed,
    )
    train_idx, val_idx = next(gss.split(raw_train_rows, groups=groups))
    train_rows = [raw_train_rows[i] for i in train_idx]
    val_rows = [raw_train_rows[i] for i in val_idx]

    caps = data_cfg.get("max_articles_per_split") or {}
    train_rows = subsample_titles(train_rows, caps.get("train"), rng)
    val_rows = subsample_titles(val_rows, caps.get("val"), rng)
    test_rows = subsample_titles(test_rows, caps.get("test"), rng)

    t_titles = {r["title"] for r in train_rows}
    v_titles = {r["title"] for r in val_rows}
    e_titles = {r["title"] for r in test_rows}
    assert t_titles.isdisjoint(v_titles), "LEAKAGE: train/val title overlap!"
    assert t_titles.isdisjoint(e_titles), "LEAKAGE: train/test title overlap!"
    assert v_titles.isdisjoint(e_titles), "LEAKAGE: val/test title overlap!"

    ratios = data_cfg["bucket_ratios"]
    eda: dict[str, Any] = {
        "seed": seed,
        "dataset": data_cfg["dataset_name"],
        "dense_model": data_cfg["dense_model"],
        "splits": {},
        "leakage_checks": {
            "train_val_title_overlap": len(t_titles & v_titles),
            "train_test_title_overlap": len(t_titles & e_titles),
            "val_test_title_overlap": len(v_titles & e_titles),
        },
    }

    for split_name, rows, size, split_seed in [
        ("train", train_rows, int(data_cfg["train_size"]), seed),
        ("val", val_rows, int(data_cfg["val_size"]), seed + 1),
        ("test", test_rows, int(data_cfg["test_size"]), seed + 2),
    ]:
        print(f"[DATA] Building {split_name} split (target={size}, source_rows={len(rows)})...")
        _, stats = synthesize_split(split_name, rows, size, ratios, cfg, split_seed)
        eda["splits"][split_name] = stats
        print(f"[DATA] {split_name}: {stats}")

    eda_path = processed_dir / "eda_stats.json"
    eda_path.write_text(json.dumps(eda, indent=2), encoding="utf-8")
    print(f"[DATA] Saved EDA stats to {eda_path}")


if __name__ == "__main__":
    main()
