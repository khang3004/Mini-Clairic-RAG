"""Standalone evaluator for A5 (Cloudflare/clairic-flash 9B vanilla reference) in an isolated venv.

Run inside `/content/clairic_a5_venv` (installed with Cloudflare/clairic-flash's requirements.txt)
so its `transformers==5.10.2` / `torch==2.13.0` pins never collide with the main training venv.
Merges `A5_clairic_reference` directly into `results/benchmark_summary.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import evaluate_predictions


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model_id", type=str, default="Cloudflare/clairic-flash")
    parser.add_argument("--max_samples", type=int, default=0, help="0 = evaluate entire test.jsonl")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--drive_results_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    results_dir = ROOT / cfg["evaluation"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    test_path = ROOT / cfg["data"]["processed_dir"] / "test.jsonl"
    test_rows = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_samples > 0:
        test_rows = test_rows[: args.max_samples]

    preds_path = results_dir / "preds_A5_clairic_reference.jsonl"
    done_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and preds_path.exists():
        for line in preds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_id[rec["id"]] = rec
        print(f"[A5] Resuming with {len(done_by_id)}/{len(test_rows)} already completed.", flush=True)

    from huggingface_hub import snapshot_download

    hf_token = os.environ.get("HF_TOKEN") or None
    print(f"[A5] Downloading/locating {args.model_id}...", flush=True)
    model_path = snapshot_download(args.model_id, token=hf_token)
    sys.path.insert(0, model_path)

    # Clairic's custom math (install_math, ReadoutMath) and decoder_graph call Hopper-only
    # deep_gemm.bf16_gemm_nn (SM90+). On L4 (SM89) / A100 (SM80), bypass all 3 so standard
    # PyTorch CUDA bf16 matmuls + Transformers Qwen3_5ForConditionalGeneration run natively.
    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(torch.device(args.device))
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

    print(
        f"[A5] Loading {args.model_id} on {args.device} (max_length={args.max_length}, batch_size=1)...",
        flush=True,
    )
    model, processor = load_release_model(
        model_path,
        device=args.device,
        max_length=args.max_length,
        batch_size=1,
        text_batch_size=1,
    )

    # Keep field definitions 100% static across all requests so clairic_runtime caches ONE grammar
    # instead of compiling 2,500 unique grammars in CPU RAM (which triggered Linux OOM SIGKILL -9).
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
    mode = "a" if (args.resume and preds_path.exists()) else "w"
    with preds_path.open(mode, encoding="utf-8") as fout:
        for idx, row in enumerate(test_rows, start=1):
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
            req = {"state": state, "fields": static_fields}
            t0 = time.perf_counter()
            resp = systemone(model, processor, req)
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
            if idx % 25 == 0 or idx == len(test_rows):
                fout.flush()
                if args.drive_results_dir:
                    dst = Path(args.drive_results_dir)
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(preds_path, dst / preds_path.name)
                if idx % 50 == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                print(f"[A5] {idx}/{len(test_rows)} done (last latency={latency_ms:.0f}ms)", flush=True)

    summary_path = results_dir / "benchmark_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    n_bins = int(cfg["evaluation"].get("num_ece_bins", 15))
    summary["A5_clairic_reference"] = evaluate_predictions(records, n_ece_bins=n_bins)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[A5] Merged A5_clairic_reference into {summary_path}", flush=True)


if __name__ == "__main__":
    main()
