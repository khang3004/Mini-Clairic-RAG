"""Evaluation metrics: SQuAD 2.0 EM/F1, Abstention, Hallucination, ECE/Brier, HL-Gauss & Latency."""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Any

import numpy as np
from scipy.stats import spearmanr


def normalize_answer(s: str) -> str:
    """Official SQuAD 2.0 answer normalization."""
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def compute_exact(gold: str | None, pred: str | None) -> float:
    if gold is None and pred is None:
        return 1.0
    if gold is None or pred is None:
        return 0.0
    return float(normalize_answer(gold) == normalize_answer(pred))


def compute_f1(gold: str | None, pred: str | None) -> float:
    if gold is None and pred is None:
        return 1.0
    if gold is None or pred is None:
        return 0.0
    gold_toks = normalize_answer(gold).split()
    pred_toks = normalize_answer(pred).split()
    if not gold_toks and not pred_toks:
        return 1.0
    if not gold_toks or not pred_toks:
        return 0.0
    common = Counter(gold_toks) & Counter(pred_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2.0 * precision * recall / (precision + recall)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error with equal-width bins over [0, 1]."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    labels = np.asarray(labels, dtype=np.float64)
    if len(probs) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (probs >= edges[i]) & (probs <= edges[i + 1])
        else:
            mask = (probs >= edges[i]) & (probs < edges[i + 1])
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(labels[mask]) - np.mean(probs[mask]))
    return float(ece)


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    labels = np.asarray(labels, dtype=np.float64)
    if len(probs) == 0:
        return 0.0
    return float(np.mean((probs - labels) ** 2))


def compute_reliability_bins(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> dict[str, list[float]]:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    labels = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs, bin_accs, bin_counts = [], [], []
    for i in range(n_bins):
        mask = (probs >= edges[i]) & (probs <= edges[i + 1] if i == n_bins - 1 else probs < edges[i + 1])
        count = int(np.sum(mask))
        bin_counts.append(count)
        if count > 0:
            bin_confs.append(float(np.mean(probs[mask])))
            bin_accs.append(float(np.mean(labels[mask])))
        else:
            bin_confs.append(float(0.5 * (edges[i] + edges[i + 1])))
            bin_accs.append(float("nan"))
    return {"confidences": bin_confs, "accuracies": bin_accs, "counts": bin_counts}


def compute_ndcg_at_3(true_scores: list[float], pred_scores: list[float]) -> float:
    def dcg(rels: list[float]) -> float:
        return sum((2.0 ** r - 1.0) / math.log2(i + 2) for i, r in enumerate(rels[:3]))

    order = sorted(range(len(pred_scores)), key=lambda i: pred_scores[i], reverse=True)
    ranked_rels = [true_scores[i] for i in order]
    ideal_rels = sorted(true_scores, reverse=True)
    idcg = dcg(ideal_rels)
    return float(dcg(ranked_rels) / idcg) if idcg > 0 else 1.0


def evaluate_predictions(
    records: list[dict[str, Any]],
    n_ece_bins: int = 15,
    baseline_mean_tokens: float | None = None,
) -> dict[str, Any]:
    """Compute aggregate and per-bucket metrics from standardized prediction dicts."""
    if not records:
        return {}

    def _subset_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}

        em = float(np.mean([compute_exact(r["gold_answer"], r["pred_answer"]) for r in rows]))
        f1 = float(np.mean([compute_f1(r["gold_answer"], r["pred_answer"]) for r in rows]))
        syntax_valid = float(np.mean([float(bool(r.get("syntax_valid", False))) for r in rows]))

        y_null = np.array([int(r["is_null"]) for r in rows], dtype=np.int64)
        p_null_pred = np.array([int(r["pred_answer"] is None) for r in rows], dtype=np.int64)

        tp = int(np.sum((y_null == 1) & (p_null_pred == 1)))
        fp = int(np.sum((y_null == 0) & (p_null_pred == 1)))
        fn = int(np.sum((y_null == 1) & (p_null_pred == 0)))
        abs_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        abs_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        abs_f1 = 2 * abs_prec * abs_rec / (abs_prec + abs_rec) if (abs_prec + abs_rec) > 0 else 0.0

        null_rows = [r for r in rows if r["is_null"] == 1]
        forced_hall = (
            float(np.mean([float(r["pred_answer"] is not None) for r in null_rows]))
            if null_rows
            else 0.0
        )

        answered_rows = [r for r in rows if r["pred_answer"] is not None]
        if answered_rows:
            grounded = 0.0
            for r in answered_rows:
                ev = r.get("pred_evidence_span")
                if ev and any(ev in c for c in r.get("chunks", [])):
                    grounded += 1.0
            span_grounding = grounded / len(answered_rows)
        else:
            span_grounding = 1.0

        probs = [r.get("p_null") for r in rows if r.get("p_null") is not None]
        if len(probs) == n:
            probs_arr = np.array(probs, dtype=np.float64)
            ece = compute_ece(probs_arr, y_null, n_bins=n_ece_bins)
            brier = compute_brier(probs_arr, y_null)
        else:
            ece = None
            brier = None

        latencies = np.array(
            [float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None],
            dtype=np.float64,
        )
        tokens = np.array([float(r.get("tokens_generated", 0.0)) for r in rows], dtype=np.float64)
        early_exit_rate = float(np.mean([float(bool(r.get("early_exited", False))) for r in rows]))

        # HL-Gauss chunk grading metrics (when chunk predictions exist)
        all_true_scores, all_pred_scores, in_interval, ndcgs = [], [], [], []
        for r in rows:
            grades = r.get("chunk_grades")
            t_scores = r.get("chunk_scores")
            if grades and t_scores and len(grades) == len(t_scores):
                preds = [float(g["expected"]) for g in grades]
                all_true_scores.extend(float(x) for x in t_scores)
                all_pred_scores.extend(preds)
                for g, ts in zip(grades, t_scores):
                    in_interval.append(float(g["q10"] <= ts <= g["q90"]))
                if r["is_null"] == 0:
                    ndcgs.append(compute_ndcg_at_3(t_scores, preds))

        if all_true_scores:
            rho_val = spearmanr(all_true_scores, all_pred_scores).statistic
            hl_rho = 0.0 if (rho_val is None or math.isnan(float(rho_val))) else float(rho_val)
            coverage_80 = float(np.mean(in_interval))
            ndcg3 = float(np.mean(ndcgs)) if ndcgs else None
        else:
            hl_rho = None
            coverage_80 = None
            ndcg3 = None

        mean_toks = float(np.mean(tokens))
        pct_saved = None
        if baseline_mean_tokens is not None and baseline_mean_tokens > 0:
            pct_saved = float(100.0 * (1.0 - mean_toks / baseline_mean_tokens))

        return {
            "n": n,
            "em": em,
            "f1": f1,
            "abstention_precision": abs_prec,
            "abstention_recall": abs_rec,
            "abstention_f1": abs_f1,
            "syntax_validity_rate": syntax_valid,
            "forced_hallucination_rate": forced_hall,
            "span_grounding_rate": span_grounding,
            "ece": ece,
            "brier": brier,
            "hl_gauss_spearman_rho": hl_rho,
            "ndcg_at_3": ndcg3,
            "coverage_80": coverage_80,
            "early_exit_rate": early_exit_rate,
            "latency_p50_ms": float(np.percentile(latencies, 50)) if len(latencies) > 0 else None,
            "latency_mean_ms": float(np.mean(latencies)) if len(latencies) > 0 else None,
            "latency_p95_ms": float(np.percentile(latencies, 95)) if len(latencies) > 0 else None,
            "n_latency_timed": int(len(latencies)),
            "mean_generated_tokens": mean_toks,
            "pct_decode_tokens_saved": pct_saved,
        }

    overall = _subset_metrics(records)
    buckets: dict[str, Any] = {}
    for b in ("positive", "unanswerable_semantic", "retrieval_miss"):
        sub = [r for r in records if r.get("bucket") == b]
        if sub:
            buckets[b] = _subset_metrics(sub)
    overall["per_bucket"] = buckets
    return overall


def paired_bootstrap_test(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    metric: str = "f1",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired bootstrap test comparing system A minus system B on aligned IDs."""
    by_id_a = {r["id"]: r for r in records_a}
    by_id_b = {r["id"]: r for r in records_b}
    common_ids = sorted(set(by_id_a) & set(by_id_b))
    if not common_ids:
        raise ValueError("No overlapping sample IDs for paired bootstrap test.")

    def _per_sample(rec_list: list[dict[str, Any]]) -> np.ndarray:
        if metric == "f1":
            return np.array([compute_f1(r["gold_answer"], r["pred_answer"]) for r in rec_list], dtype=np.float64)
        if metric == "em":
            return np.array([compute_exact(r["gold_answer"], r["pred_answer"]) for r in rec_list], dtype=np.float64)
        if metric == "forced_hallucination_rate":
            null_recs = [r for r in rec_list if int(r["is_null"]) == 1]
            return np.array([float(r["pred_answer"] is not None) for r in null_recs], dtype=np.float64)
        raise ValueError(f"Unsupported bootstrap metric: {metric}")

    ra = [by_id_a[i] for i in common_ids]
    rb = [by_id_b[i] for i in common_ids]
    if metric == "abstention_f1":
        y_null = np.array([int(r["is_null"]) for r in ra], dtype=np.int64)
        pa = np.array([int(r["pred_answer"] is None) for r in ra], dtype=np.int64)
        pb = np.array([int(r["pred_answer"] is None) for r in rb], dtype=np.int64)

        def _abs_f1(p: np.ndarray, y: np.ndarray) -> float:
            tp = float(np.sum((y == 1) & (p == 1)))
            fp = float(np.sum((y == 0) & (p == 1)))
            fn = float(np.sum((y == 1) & (p == 0)))
            return (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0

        obs = _abs_f1(pa, y_null) - _abs_f1(pb, y_null)
        rng = np.random.default_rng(seed)
        n = len(y_null)
        deltas = np.empty(n_bootstrap, dtype=np.float64)
        for i in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            deltas[i] = _abs_f1(pa[idx], y_null[idx]) - _abs_f1(pb[idx], y_null[idx])
    else:
        sa = _per_sample(ra)
        sb = _per_sample(rb)
        diff = sa - sb
        obs = float(np.mean(diff))
        rng = np.random.default_rng(seed)
        n = len(diff)
        idx = rng.integers(0, n, size=(n_bootstrap, n))
        deltas = np.mean(diff[idx], axis=1)

    p_le = float(np.mean(deltas <= 0.0))
    p_ge = float(np.mean(deltas >= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "n": int(len(ra) if metric != "forced_hallucination_rate" else np.sum([int(r["is_null"]) == 1 for r in ra])),
        "delta": float(obs),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_value": p_val,
    }
