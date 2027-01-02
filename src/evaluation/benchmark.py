"""Unified batched benchmark runner (A1-A4 + A3-SFT + ablations) with authentic bs=1 latency profiling."""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import evaluate_predictions, paired_bootstrap_test
from src.models.baselines import (
    A1DebertaBaseline,
    A2QwenUnconstrained,
    A3QwenSFTNullable,
    A3QwenXGrammarNaive,
    A5ClairicReference,
)
from src.models.mini_clairic import MiniClairic


def _release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _sync_device() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


def _select_stratified_indices(rows: list[dict[str, Any]], k: int, seed: int = 42) -> list[int]:
    if k <= 0 or k >= len(rows):
        return list(range(len(rows)))
    rng = random.Random(seed)
    by_bucket: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_bucket.setdefault(r["bucket"], []).append(i)
    chosen: list[int] = []
    for bucket, idxs in sorted(by_bucket.items()):
        rng.shuffle(idxs)
        n_b = max(1, round(k * len(idxs) / len(rows)))
        chosen.extend(idxs[:n_b])
    chosen = sorted(set(chosen))
    if len(chosen) > k:
        chosen = chosen[:k]
    return chosen


def _wrap_record(row: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    lat = pred.get("latency_ms")
    return {
        "id": row["id"],
        "bucket": row["bucket"],
        "is_null": int(row["is_null"]),
        "question": row["question"],
        "chunks": row["chunks"],
        "chunk_scores": row["chunk_scores"],
        "gold_chunk_idx": row.get("gold_chunk_idx"),
        "gold_answer": row.get("answer"),
        "pred_answer": pred.get("answer"),
        "pred_evidence_span": pred.get("evidence_span"),
        "pred_span": pred.get("span"),
        "raw_p_null": pred.get("raw_p_null"),
        "p_null": pred.get("p_null"),
        "confidence": pred.get("confidence"),
        "chunk_grades": pred.get("chunk_grades"),
        "early_exited": bool(pred.get("early_exited", False)),
        "syntax_valid": bool(pred.get("syntax_valid", False)),
        "tokens_generated": int(pred.get("tokens_generated", 0)),
        "prefill_ms": pred.get("prefill_ms"),
        "latency_ms": float(lat) if lat is not None else None,
        "full_latency_ms": pred.get("full_latency_ms"),
    }


def _save_preds(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _time_bs1(predict_fn, test_rows: list[dict[str, Any]], lat_indices: list[int], recs: list[dict[str, Any]], warmup: int = 2) -> None:
    for idx in lat_indices[:warmup]:
        predict_fn(test_rows[idx]["chunks"], test_rows[idx]["question"])
    _sync_device()
    for idx in lat_indices:
        _sync_device()
        t0 = time.perf_counter()
        predict_fn(test_rows[idx]["chunks"], test_rows[idx]["question"])
        _sync_device()
        recs[idx]["latency_ms"] = (time.perf_counter() - t0) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--approaches",
        type=str,
        default=None,
        help="Optional comma-separated subset to re-run (e.g., A3_qwen_xgrammar_naive).",
    )
    args = parser.parse_args()

    selected = {x.strip() for x in args.approaches.split(",") if x.strip()} if args.approaches else None

    def _want(name: str) -> bool:
        return selected is None or name in selected

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    results_dir = ROOT / cfg["evaluation"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    test_path = ROOT / cfg["data"]["processed_dir"] / "test.jsonl"
    test_rows = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cal = json.loads((ROOT / cfg["calibration"]["output_path"]).read_text(encoding="utf-8"))

    ckpt_root = ROOT / cfg["training"]["output_dir"]
    m_cfg = cfg["model"]
    e_cfg = cfg["evaluation"]
    n_bins = int(e_cfg.get("num_ece_bins", 15))
    eval_bs = int(e_cfg.get("eval_batch_size", 16))
    lat_k = int(e_cfg.get("latency_samples", 200))
    lat_indices = _select_stratified_indices(test_rows, lat_k, seed=int(cfg["seed"]))

    max_new_tok = int(m_cfg.get("max_new_tokens", 256))
    a2_max_new_tok = int(m_cfg.get("a2_max_new_tokens", 192))
    precision = cfg["training"].get("precision", "bf16")
    temp = float(cal["temperature"])
    bias = float(cal.get("bias", 0.0))
    tau_star = float(cal["tau_star"])

    summary_path = results_dir / "benchmark_summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if selected is not None and summary_path.exists()
        else {}
    )

    # A1 — DeBERTa-v3 Extractive Baseline (val-calibrated, batched accuracy + bs=1 latency)
    if _want("A1_deberta"):
        a1_cal = cal.get("models", {}).get("A1_deberta", {})
        a1_temp = float(a1_cal.get("temperature", 1.0))
        a1_bias = float(a1_cal.get("bias", 0.0))
        a1_tau = float(a1_cal.get("tau_star", 0.5))
        print(f"[BENCH] Running A1_deberta ({len(test_rows)} samples, bs={eval_bs}, T={a1_temp}, b={a1_bias}, tau={a1_tau})...", flush=True)
        a1 = A1DebertaBaseline(ckpt_root / "deberta_a1", max_length=int(m_cfg.get("deberta_max_length", 384)))
        a1_preds = a1.predict_batch(test_rows, tau=a1_tau, temperature=a1_temp, bias=a1_bias, batch_size=eval_bs)
        a1_recs = [_wrap_record(r, p) for r, p in zip(test_rows, a1_preds)]
        _time_bs1(lambda c, q: a1.predict(c, q, tau=a1_tau, temperature=a1_temp, bias=a1_bias), test_rows, lat_indices, a1_recs)
        _save_preds(results_dir / "preds_A1_deberta.jsonl", a1_recs)
        summary["A1_deberta"] = evaluate_predictions(a1_recs, n_ece_bins=n_bins)
        del a1
        _release_memory()

    # A2 — Qwen Unconstrained RAG (nullable chat prompt, batched + capped length)
    if _want("A2_qwen_unconstrained"):
        print(f"[BENCH] Running A2_qwen_unconstrained (bs={eval_bs}, max_new_tokens={a2_max_new_tok})...", flush=True)
        a2 = A2QwenUnconstrained(m_cfg["backbone_name"], precision=precision, max_new_tokens=a2_max_new_tok)
        a2_preds = a2.predict_batch(test_rows, batch_size=eval_bs, max_new_tokens=a2_max_new_tok)
        a2_recs = [_wrap_record(r, p) for r, p in zip(test_rows, a2_preds)]
        _time_bs1(a2.predict, test_rows, lat_indices, a2_recs)
        _save_preds(results_dir / "preds_A2_qwen_unconstrained.jsonl", a2_recs)
        summary["A2_qwen_unconstrained"] = evaluate_predictions(a2_recs, n_ece_bins=n_bins)
        del a2
        _release_memory()

    # A3 — Qwen Naive XGrammar (nullable CFG, zero-shot, batched)
    if _want("A3_qwen_xgrammar_naive"):
        print(f"[BENCH] Running A3_qwen_xgrammar_naive (nullable CFG, bs={eval_bs})...", flush=True)
        a3 = A3QwenXGrammarNaive(m_cfg["backbone_name"], precision=precision, max_new_tokens=max_new_tok)
        a3_preds = a3.predict_batch(test_rows, batch_size=eval_bs, max_new_tokens=max_new_tok)
        a3_recs = [_wrap_record(r, p) for r, p in zip(test_rows, a3_preds)]
        _time_bs1(a3.predict, test_rows, lat_indices, a3_recs)
        _save_preds(results_dir / "preds_A3_qwen_xgrammar_naive.jsonl", a3_recs)
        summary["A3_qwen_xgrammar_naive"] = evaluate_predictions(a3_recs, n_ece_bins=n_bins)
        del a3
        _release_memory()

    # A3-SFT — Fair SFT baseline (merged LoRA + nullable CFG, batched)
    sft_dir = ckpt_root / "qwen_a3_sft_nullable"
    if _want("A3_sft_nullable") and sft_dir.exists():
        print(f"[BENCH] Running A3_sft_nullable (merged LoRA + nullable CFG, bs={eval_bs})...", flush=True)
        a3s = A3QwenSFTNullable(m_cfg["backbone_name"], adapter_dir=sft_dir, precision=precision, max_new_tokens=max_new_tok)
        a3s_preds = a3s.predict_batch(test_rows, batch_size=eval_bs, max_new_tokens=max_new_tok)
        a3s_recs = [_wrap_record(r, p) for r, p in zip(test_rows, a3s_preds)]
        _time_bs1(a3s.predict, test_rows, lat_indices, a3s_recs)
        _save_preds(results_dir / "preds_A3_sft_nullable.jsonl", a3s_recs)
        summary["A3_sft_nullable"] = evaluate_predictions(a3s_recs, n_ece_bins=n_bins)
        del a3s
        _release_memory()

    # A4 / A4a / A4b — Single batched greedy pass + authentic bs=1 timing
    a4b_mean_tokens: float | None = summary.get("A4b_no_early_exit", {}).get("mean_generated_tokens")
    if any(_want(n) for n in ("A4b_no_early_exit", "A4_mini_clairic", "A4a_no_temp_scaling")):
        print(f"[BENCH] Loading A4_mini_clairic (merging LoRA, bs={eval_bs})...", flush=True)
        a4 = MiniClairic.load_checkpoint(ckpt_root / "mini_clairic_a4")
        a4.prepare_for_inference()
        variants = a4.predict_batch_all_variants(
            test_rows, temperature=temp, tau=tau_star, bias=bias, max_new_tokens=max_new_tok, batch_size=eval_bs
        )
        a4_recs = [_wrap_record(r, p) for r, p in zip(test_rows, variants["A4_mini_clairic"])]
        a4a_recs = [_wrap_record(r, p) for r, p in zip(test_rows, variants["A4a_no_temp_scaling"])]
        a4b_recs = [_wrap_record(r, p) for r, p in zip(test_rows, variants["A4b_no_early_exit"])]

        # Single-request bs=1 latency profiling (warmup=2) — ONE call per sample yields both prefill_ms & full_ms.
        for idx in lat_indices[:2]:
            a4.predict(test_rows[idx]["chunks"], test_rows[idx]["question"], tau=tau_star, temperature=temp, bias=bias, max_new_tokens=max_new_tok, disable_early_exit=True)
        _sync_device()
        for idx in lat_indices:
            _sync_device()
            t0 = time.perf_counter()
            prof = a4.predict(
                test_rows[idx]["chunks"],
                test_rows[idx]["question"],
                tau=tau_star,
                temperature=temp,
                bias=bias,
                max_new_tokens=max_new_tok,
                disable_early_exit=True,
            )
            _sync_device()
            full_ms = (time.perf_counter() - t0) * 1000.0
            prefill_ms = float(prof["prefill_ms"])

            a4b_recs[idx]["prefill_ms"] = prefill_ms
            a4b_recs[idx]["full_latency_ms"] = full_ms
            a4b_recs[idx]["latency_ms"] = full_ms

            for recs_v in (a4_recs, a4a_recs):
                recs_v[idx]["prefill_ms"] = prefill_ms
                recs_v[idx]["full_latency_ms"] = full_ms
                recs_v[idx]["latency_ms"] = prefill_ms if recs_v[idx]["early_exited"] else full_ms

        _save_preds(results_dir / "preds_A4b_no_early_exit.jsonl", a4b_recs)
        summary["A4b_no_early_exit"] = evaluate_predictions(a4b_recs, n_ece_bins=n_bins)
        a4b_mean_tokens = summary["A4b_no_early_exit"]["mean_generated_tokens"]

        _save_preds(results_dir / "preds_A4_mini_clairic.jsonl", a4_recs)
        summary["A4_mini_clairic"] = evaluate_predictions(a4_recs, n_ece_bins=n_bins, baseline_mean_tokens=a4b_mean_tokens)

        _save_preds(results_dir / "preds_A4a_no_temp_scaling.jsonl", a4a_recs)
        summary["A4a_no_temp_scaling"] = evaluate_predictions(a4a_recs, n_ece_bins=n_bins, baseline_mean_tokens=a4b_mean_tokens)
        del a4
        _release_memory()

    # A4c — MSE Regression Head Ablation
    mse_dir = ckpt_root / "mini_clairic_a4c_mse"
    if _want("A4c_mse_head") and mse_dir.exists():
        print(f"[BENCH] Running A4c_mse_head (merged LoRA, bs={eval_bs})...", flush=True)
        a4c = MiniClairic.load_checkpoint(mse_dir)
        a4c.prepare_for_inference()
        a4c_variants = a4c.predict_batch_all_variants(
            test_rows, temperature=temp, tau=tau_star, bias=bias, max_new_tokens=max_new_tok, batch_size=eval_bs
        )
        a4c_recs = [_wrap_record(r, p) for r, p in zip(test_rows, a4c_variants["A4_mini_clairic"])]
        _time_bs1(
            lambda c, q: a4c.predict(c, q, tau=tau_star, temperature=temp, bias=bias, max_new_tokens=max_new_tok, disable_early_exit=False),
            test_rows,
            lat_indices,
            a4c_recs,
        )
        _save_preds(results_dir / "preds_A4c_mse_head.jsonl", a4c_recs)
        summary["A4c_mse_head"] = evaluate_predictions(a4c_recs, n_ece_bins=n_bins, baseline_mean_tokens=a4b_mean_tokens)
        del a4c
        _release_memory()

    # Paired bootstrap significance tests (A4 vs available baselines)
    a4_path = results_dir / "preds_A4_mini_clairic.jsonl"
    if a4_path.exists():
        a4_loaded = [json.loads(l) for l in a4_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        n_boot = int(e_cfg.get("n_bootstrap", 1000))
        sig: dict[str, Any] = {}
        for label, fname in [
            ("A4_vs_A1", "preds_A1_deberta.jsonl"),
            ("A4_vs_A3_naive", "preds_A3_qwen_xgrammar_naive.jsonl"),
            ("A4_vs_A3_sft_nullable", "preds_A3_sft_nullable.jsonl"),
            ("A4_vs_A5", "preds_A5_clairic_reference.jsonl"),
        ]:
            fp = results_dir / fname
            if fp.exists():
                other = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
                sig[label] = {
                    "f1": paired_bootstrap_test(a4_loaded, other, metric="f1", n_bootstrap=n_boot),
                    "forced_hallucination_rate": paired_bootstrap_test(
                        a4_loaded, other, metric="forced_hallucination_rate", n_bootstrap=n_boot
                    ),
                }
        summary["significance_tests"] = sig

    if selected is None:
        if A5ClairicReference.is_available():
            print("[BENCH] A5 credentials detected; run standalone eval_a5_clairic.py in Cell 8.")
        else:
            print("[BENCH] Skipping A5_clairic_reference (no CLOUDFLARE_API_TOKEN or CLAIRIC_LOCAL_PATH set).")

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[BENCH] Saved unified benchmark summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
