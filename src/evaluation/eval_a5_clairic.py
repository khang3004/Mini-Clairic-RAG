"""Standalone evaluator for A5 (Cloudflare/clairic-flash 9B) in an isolated venv.

Supports reusing completed test predictions (`--reuse_test_preds`) and fair validation-only
Platt/Temperature calibration (`--val_calibrate_samples 500`), recording both raw
`A5_clairic_reference` and calibrated `A5_clairic_calibrated` in `benchmark_summary.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import evaluate_predictions
from src.training.calibrate import _calibrate_logits


def _extract_field(ans_dict: dict[str, Any], key: str) -> tuple[str | None, float | None, float | None, bool]:
    entry = ans_dict.get(key)
    if not isinstance(entry, dict):
        val = entry if isinstance(entry, str) and entry.strip() else None
        return val, None, None, val is not None
    raw_val = entry.get("value")
    val = str(raw_val).strip() if raw_val is not None and str(raw_val).strip() else None
    p_null = float(entry["p_null"]) if entry.get("p_null") is not None else None
    conf = float(entry["confidence"]) if entry.get("confidence") is not None else None
    valid = bool(entry.get("valid", True))
    return val, p_null, conf, valid


def _stratified_sample(rows: list[dict[str, Any]], k: int, seed: int = 42) -> list[dict[str, Any]]:
    if k <= 0 or k >= len(rows):
        return rows
    rng = random.Random(seed)
    by_b: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_b.setdefault(r["bucket"], []).append(r)
    chosen: list[dict[str, Any]] = []
    for _, items in sorted(by_b.items()):
        rng.shuffle(items)
        n_b = max(1, round(k * len(items) / len(rows)))
        chosen.extend(items[:n_b])
    return chosen[:k]


def _load_clairic_flash(model_id: str, device: str, max_length: int):
    from huggingface_hub import snapshot_download

    hf_token = os.environ.get("HF_TOKEN") or None
    print(f"[A5] Downloading/locating {model_id}...", flush=True)
    model_path = snapshot_download(model_id, token=hf_token)
    sys.path.insert(0, model_path)

    if str(device).startswith("cuda") and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(torch.device(device))
        if major < 9:
            from contextlib import nullcontext
            import clairic_runtime.decoder_graph as _dg
            import clairic_runtime.math as _cmath
            import clairic_runtime.native as _native

            print(
                f"[A5] GPU SM{major}{minor} (< SM90): bypassing Hopper deep_gemm "
                "(install_math, ReadoutMath, prepare_decoder_graphs) -> native PyTorch CUDA bf16.",
                flush=True,
            )
            _dg.prepare = lambda *_a, **_kw: None
            _native.prepare_decoder_graphs = lambda *_a, **_kw: None
            _cmath.install = lambda *_a, **_kw: (lambda: None)
            _native.install_math = lambda *_a, **_kw: (lambda: None)
            _native.ReadoutMath = nullcontext
            _cmath._matmul = lambda a, b, bias=None: (
                torch.addmm(bias, a, b) if bias is not None else torch.matmul(a, b)
            )

    from clairic_model import load_release_model, systemone

    print(f"[A5] Loading {model_id} on {device} (max_length={max_length}, batch_size=1)...", flush=True)
    model, processor = load_release_model(
        model_path, device=device, max_length=max_length, batch_size=1, text_batch_size=1
    )
    return model, processor, systemone


def _run_split(
    model,
    processor,
    systemone,
    rows: list[dict[str, Any]],
    out_path: Path,
    resume: bool,
    drive_results_dir: str | None,
    tag: str,
) -> list[dict[str, Any]]:
    done_by_id: dict[str, dict[str, Any]] = {}
    if resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_id[rec["id"]] = rec
        print(f"[{tag}] Resuming with {len(done_by_id)}/{len(rows)} already completed.", flush=True)

    # Static fields keep clairic_runtime caching ONE grammar instead of leaking thousands in RAM.
    static_fields = {
        "answer": {
            "type": "text",
            "nullable": True,
            "instructions": "Answer the [Question] strictly using only the provided chunks. Return null if unanswerable.",
        },
        "evidence_span": {
            "type": "text",
            "nullable": True,
            "instructions": "Verbatim sentence from the provided chunks supporting the answer to the [Question], or null if unanswerable.",
        },
    }

    records: list[dict[str, Any]] = []
    mode = "a" if (resume and out_path.exists()) else "w"
    with out_path.open(mode, encoding="utf-8") as fout:
        for idx, row in enumerate(rows, start=1):
            if row["id"] in done_by_id:
                records.append(done_by_id[row["id"]])
                continue
            chunks = row["chunks"]
            state = (
                f"[Chunk 1]: {chunks[0]}\n"
                f"[Chunk 2]: {chunks[1]}\n"
                f"[Chunk 3]: {chunks[2]}\n\n"
                f"[Question]: {row['question']}"
            )
            t0 = time.perf_counter()
            resp = systemone(model, processor, {"state": state, "fields": static_fields})
            latency_ms = (time.perf_counter() - t0) * 1000.0

            answers = resp.get("answers") or {}
            pred_ans, p_null, conf, valid_ans = _extract_field(answers, "answer")
            pred_ev, _, _, valid_ev = _extract_field(answers, "evidence_span")
            usage = resp.get("usage") or {}
            gen_toks = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)

            rec = {
                "id": row["id"],
                "bucket": row["bucket"],
                "is_null": int(row["is_null"]),
                "question": row["question"],
                "chunks": chunks,
                "chunk_scores": row["chunk_scores"],
                "gold_chunk_idx": row.get("gold_chunk_idx"),
                "gold_answer": row.get("answer"),
                "pred_answer": pred_ans,
                "pred_evidence_span": pred_ev,
                "pred_span": (answers.get("evidence_span") or {}).get("span") if isinstance(answers.get("evidence_span"), dict) else None,
                "raw_p_null": p_null,
                "p_null": p_null,
                "confidence": conf,
                "chunk_grades": None,
                "early_exited": pred_ans is None and gen_toks == 0,
                "syntax_valid": bool(valid_ans and valid_ev),
                "tokens_generated": gen_toks,
                "prefill_ms": None,
                "latency_ms": latency_ms,
                "full_latency_ms": latency_ms,
            }
            records.append(rec)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 25 == 0 or idx == len(rows):
                fout.flush()
                if drive_results_dir:
                    dst = Path(drive_results_dir)
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(out_path, dst / out_path.name)
                if idx % 50 == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                print(f"[{tag}] {idx}/{len(rows)} done (last latency={latency_ms:.0f}ms)", flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model_id", type=str, default="Cloudflare/clairic-flash")
    parser.add_argument("--max_samples", type=int, default=0, help="0 = evaluate entire test.jsonl")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--drive_results_dir", type=str, default=None)
    parser.add_argument("--reuse_test_preds", type=str, default=None, help="Reuse completed test JSONL if present.")
    parser.add_argument("--val_calibrate_samples", type=int, default=0, help="Stratified val.jsonl count for fair calibration.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    results_dir = ROOT / cfg["evaluation"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    test_rows = [json.loads(l) for l in (ROOT / cfg["data"]["processed_dir"] / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_samples > 0:
        test_rows = test_rows[: args.max_samples]

    preds_path = results_dir / "preds_A5_clairic_reference.jsonl"
    test_records: list[dict[str, Any]] | None = None
    if args.reuse_test_preds and Path(args.reuse_test_preds).is_file():
        reused = [json.loads(l) for l in Path(args.reuse_test_preds).read_text(encoding="utf-8").splitlines() if l.strip()]
        reused_ids = {r["id"] for r in reused}
        if all(r["id"] in reused_ids for r in test_rows):
            print(f"[A5] Reusing completed {len(reused)} test predictions from {args.reuse_test_preds}", flush=True)
            by_id = {r["id"]: r for r in reused}
            test_records = [by_id[r["id"]] for r in test_rows]
            if Path(args.reuse_test_preds).resolve() != preds_path.resolve():
                shutil.copy2(args.reuse_test_preds, preds_path)

    model = processor = systemone = None
    if test_records is None:
        model, processor, systemone = _load_clairic_flash(args.model_id, args.device, args.max_length)
        test_records = _run_split(model, processor, systemone, test_rows, preds_path, args.resume, args.drive_results_dir, "A5-test")

    summary_path = results_dir / "benchmark_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    n_bins = int(cfg["evaluation"].get("num_ece_bins", 15))
    summary["A5_clairic_reference"] = evaluate_predictions(test_records, n_ece_bins=n_bins)

    if args.val_calibrate_samples > 0:
        val_rows = [json.loads(l) for l in (ROOT / cfg["data"]["processed_dir"] / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        val_sub = _stratified_sample(val_rows, args.val_calibrate_samples, seed=int(cfg["seed"]))
        val_preds_path = results_dir / "preds_A5_val_cal.jsonl"
        if model is None:
            model, processor, systemone = _load_clairic_flash(args.model_id, args.device, args.max_length)
        val_recs = _run_split(model, processor, systemone, val_sub, val_preds_path, args.resume, args.drive_results_dir, "A5-val")

        p_raw = np.clip(np.array([float(r.get("raw_p_null", r.get("p_null", 0.5))) for r in val_recs]), 1e-6, 1.0 - 1e-6)
        y_val = np.array([int(r["is_null"]) for r in val_recs], dtype=np.int64)
        z_val = np.log(p_raw / (1.0 - p_raw))
        c_hall = float(cfg["calibration"]["cost_hallucination"])
        c_abs = float(cfg["calibration"]["cost_false_abstain"])
        a5_cal = _calibrate_logits(z_val, y_val, c_hall, c_abs, n_bins)

        cal_path = ROOT / cfg["calibration"]["output_path"]
        cal_payload = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {"models": {}}
        cal_payload.setdefault("models", {})["A5_clairic_reference"] = a5_cal
        cal_path.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")

        t_a5 = float(a5_cal["temperature"])
        b_a5 = float(a5_cal["bias"])
        tau_a5 = float(a5_cal["tau_star"])
        cal_records: list[dict[str, Any]] = []
        cal_preds_path = results_dir / "preds_A5_clairic_calibrated.jsonl"
        with cal_preds_path.open("w", encoding="utf-8") as fout:
            for r in test_records:
                rc = dict(r)
                pr = float(np.clip(float(r.get("raw_p_null", r.get("p_null", 0.5))), 1e-6, 1.0 - 1e-6))
                zr = math.log(pr / (1.0 - pr))
                pc = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (zr + b_a5) / max(t_a5, 1e-4)))))
                rc["p_null"] = pc
                if pc > tau_a5:
                    rc["pred_answer"] = None
                    rc["pred_evidence_span"] = None
                    rc["pred_span"] = None
                cal_records.append(rc)
                fout.write(json.dumps(rc, ensure_ascii=False) + "\n")
        summary["A5_clairic_calibrated"] = evaluate_predictions(cal_records, n_ece_bins=n_bins)
        print(f"[A5] Saved calibrated A5 (method={a5_cal['method']}, T={t_a5}, b={b_a5}, tau={tau_a5})", flush=True)

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[A5] Merged A5 results into {summary_path}", flush=True)


if __name__ == "__main__":
    main()
