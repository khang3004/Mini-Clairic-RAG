"""Unified benchmark runner across A1-A4 (+ A4a/b/c ablations & optional A5)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import evaluate_predictions
from src.models.baselines import (
    A1DebertaBaseline,
    A2QwenUnconstrained,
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


def _wrap_record(row: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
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
        "latency_ms": float(pred.get("latency_ms", 0.0)),
        "full_latency_ms": pred.get("full_latency_ms"),
    }


def _save_preds(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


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
    n_bins = int(cfg["evaluation"].get("num_ece_bins", 15))
    max_new_tok = int(m_cfg.get("max_new_tokens", 128))
    precision = cfg["training"].get("precision", "bf16")
    temp = float(cal["temperature"])
    tau_star = float(cal["tau_star"])

    summary_path = results_dir / "benchmark_summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if selected is not None and summary_path.exists()
        else {}
    )

    # A1 — DeBERTa-v3 Extractive Baseline
    if _want("A1_deberta"):
        print(f"[BENCH] Running A1_deberta ({len(test_rows)} test samples)...")
        a1 = A1DebertaBaseline(ckpt_root / "deberta_a1", max_length=int(m_cfg.get("deberta_max_length", 384)))
        a1_recs = [_wrap_record(r, a1.predict(r["chunks"], r["question"])) for r in test_rows]
        _save_preds(results_dir / "preds_A1_deberta.jsonl", a1_recs)
        summary["A1_deberta"] = evaluate_predictions(a1_recs, n_ece_bins=n_bins)
        del a1
        _release_memory()

    # A2 — Qwen2.5 Unconstrained RAG
    if _want("A2_qwen_unconstrained"):
        print("[BENCH] Running A2_qwen_unconstrained...")
        a2 = A2QwenUnconstrained(m_cfg["backbone_name"], precision=precision, max_new_tokens=max_new_tok)
        a2_recs = [_wrap_record(r, a2.predict(r["chunks"], r["question"])) for r in test_rows]
        _save_preds(results_dir / "preds_A2_qwen_unconstrained.jsonl", a2_recs)
        summary["A2_qwen_unconstrained"] = evaluate_predictions(a2_recs, n_ece_bins=n_bins)
        del a2
        _release_memory()

    # A3 — Qwen2.5 Naive XGrammar (measures Forced Hallucination)
    if _want("A3_qwen_xgrammar_naive"):
        print("[BENCH] Running A3_qwen_xgrammar_naive...")
        a3 = A3QwenXGrammarNaive(m_cfg["backbone_name"], precision=precision, max_new_tokens=max_new_tok)
        a3_recs = [_wrap_record(r, a3.predict(r["chunks"], r["question"])) for r in test_rows]
        _save_preds(results_dir / "preds_A3_qwen_xgrammar_naive.jsonl", a3_recs)
        summary["A3_qwen_xgrammar_naive"] = evaluate_predictions(a3_recs, n_ece_bins=n_bins)
        del a3
        _release_memory()

    # A4 — Mini-Clairic (Full) + A4a (No Temp Scaling) + A4b (No Early-Exit)
    a4b_mean_tokens: float | None = (
        summary.get("A4b_no_early_exit", {}).get("mean_generated_tokens")
    )
    if any(_want(n) for n in ("A4b_no_early_exit", "A4_mini_clairic", "A4a_no_temp_scaling")):
        print("[BENCH] Loading A4_mini_clairic...")
        a4 = MiniClairic.load_checkpoint(ckpt_root / "mini_clairic_a4")

        a4b_recs: list[dict[str, Any]] | None = None
        if _want("A4b_no_early_exit"):
            print(f"[BENCH] Running A4b_no_early_exit (T={temp}, tau={tau_star})...")
            a4b_recs = [
                _wrap_record(r, a4.predict(r["chunks"], r["question"], tau=tau_star, temperature=temp, max_new_tokens=max_new_tok, disable_early_exit=True))
                for r in test_rows
            ]
            _save_preds(results_dir / "preds_A4b_no_early_exit.jsonl", a4b_recs)
            summary["A4b_no_early_exit"] = evaluate_predictions(a4b_recs, n_ece_bins=n_bins)
            a4b_mean_tokens = summary["A4b_no_early_exit"]["mean_generated_tokens"]
        elif (results_dir / "preds_A4b_no_early_exit.jsonl").exists():
            a4b_recs = [
                json.loads(l)
                for l in (results_dir / "preds_A4b_no_early_exit.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]

        if _want("A4_mini_clairic"):
            print(f"[BENCH] Running A4_mini_clairic (Early-Exit, T={temp}, tau={tau_star})...")
            a4_recs = [
                _wrap_record(r, a4.predict(r["chunks"], r["question"], tau=tau_star, temperature=temp, max_new_tokens=max_new_tok, disable_early_exit=False))
                for r in test_rows
            ]
            if a4b_recs is not None:
                for rec, rec_b in zip(a4_recs, a4b_recs):
                    if rec["full_latency_ms"] is None:
                        rec["full_latency_ms"] = rec_b["latency_ms"]
            _save_preds(results_dir / "preds_A4_mini_clairic.jsonl", a4_recs)
            summary["A4_mini_clairic"] = evaluate_predictions(
                a4_recs, n_ece_bins=n_bins, baseline_mean_tokens=a4b_mean_tokens
            )

        if _want("A4a_no_temp_scaling"):
            print("[BENCH] Running A4a_no_temp_scaling (T=1.0, tau=0.5)...")
            a4a_recs = [
                _wrap_record(r, a4.predict(r["chunks"], r["question"], tau=0.5, temperature=1.0, max_new_tokens=max_new_tok, disable_early_exit=False))
                for r in test_rows
            ]
            _save_preds(results_dir / "preds_A4a_no_temp_scaling.jsonl", a4a_recs)
            summary["A4a_no_temp_scaling"] = evaluate_predictions(
                a4a_recs, n_ece_bins=n_bins, baseline_mean_tokens=a4b_mean_tokens
            )
        del a4
        _release_memory()

    # A4c — MSE Regression Head Ablation
    mse_dir = ckpt_root / "mini_clairic_a4c_mse"
    if _want("A4c_mse_head") and mse_dir.exists():
        print("[BENCH] Running A4c_mse_head...")
        a4c = MiniClairic.load_checkpoint(mse_dir)
        a4c_recs = [
            _wrap_record(r, a4c.predict(r["chunks"], r["question"], tau=tau_star, temperature=temp, max_new_tokens=max_new_tok, disable_early_exit=False))
            for r in test_rows
        ]
        _save_preds(results_dir / "preds_A4c_mse_head.jsonl", a4c_recs)
        summary["A4c_mse_head"] = evaluate_predictions(
            a4c_recs, n_ece_bins=n_bins, baseline_mean_tokens=a4b_mean_tokens
        )
        del a4c
        _release_memory()

    # A5 — Optional Cloudflare Clairic reference
    if selected is None:
        if A5ClairicReference.is_available():
            print("[BENCH] A5 credentials detected; adapter ready for manual endpoint wiring.")
        else:
            print("[BENCH] Skipping A5_clairic_reference (no CLOUDFLARE_API_TOKEN or CLAIRIC_LOCAL_PATH set).")

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[BENCH] Saved unified benchmark summary to {summary_path}")


if __name__ == "__main__":
    main()
