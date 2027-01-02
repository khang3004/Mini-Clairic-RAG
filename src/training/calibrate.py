"""Post-hoc Temperature Scaling (L-BFGS NLL) & Bayes-optimal tau* strictly on val.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import compute_brier, compute_ece
from src.models.mini_clairic import MiniClairic


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar T > 0 via L-BFGS minimizing binary cross-entropy NLL on val logits."""
    z = torch.tensor(logits, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    log_temp = torch.zeros(1, dtype=torch.float32, requires_grad=True)

    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = F.binary_cross_entropy_with_logits(z / temp, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())


def find_bayes_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    cost_hallucination: float = 2.0,
    cost_false_abstain: float = 1.0,
) -> dict[str, float]:
    """Sweep tau in [0.05, 0.95] minimizing asymmetric expected risk."""
    best_tau = 0.5
    best_risk = float("inf")
    best_abs_f1 = 0.0
    sweep = []

    for tau in np.linspace(0.05, 0.95, 91):
        pred_null = (probs > tau).astype(np.int64)
        hall = float(np.mean((labels == 1) & (pred_null == 0)))
        false_abs = float(np.mean((labels == 0) & (pred_null == 1)))
        risk = cost_hallucination * hall + cost_false_abstain * false_abs

        tp = int(np.sum((labels == 1) & (pred_null == 1)))
        fp = int(np.sum((labels == 0) & (pred_null == 1)))
        fn = int(np.sum((labels == 1) & (pred_null == 0)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        abs_f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        sweep.append({"tau": round(float(tau), 4), "risk": risk, "abs_f1": abs_f1})
        if risk < best_risk or (abs(risk - best_risk) < 1e-12 and abs_f1 > best_abs_f1):
            best_risk = risk
            best_tau = float(tau)
            best_abs_f1 = abs_f1

    theoretical_tau = cost_false_abstain / (cost_hallucination + cost_false_abstain)
    return {
        "tau_star": round(best_tau, 4),
        "val_min_bayes_risk": float(best_risk),
        "val_abstention_f1_at_tau": float(best_abs_f1),
        "theoretical_bayes_tau": round(float(theoretical_tau), 4),
    }


def _calibrate_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    c_hall: float,
    c_abs: float,
    n_bins: int,
) -> dict[str, float]:
    raw_probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    temp = fit_temperature(logits, labels)
    cal_probs = 1.0 / (1.0 + np.exp(-np.clip(logits / temp, -30.0, 30.0)))
    tau_info = find_bayes_threshold(cal_probs, labels, c_hall, c_abs)
    pred_null = (cal_probs > tau_info["tau_star"]).astype(np.int64)
    val_acc = float(np.mean(pred_null == labels))
    return {
        "temperature": round(temp, 6),
        "cost_hallucination": c_hall,
        "cost_false_abstain": c_abs,
        **tau_info,
        "val_gate_accuracy": val_acc,
        "val_ece_before": compute_ece(raw_probs, labels, n_bins=n_bins),
        "val_ece_after": compute_ece(cal_probs, labels, n_bins=n_bins),
        "val_brier_before": compute_brier(raw_probs, labels),
        "val_brier_after": compute_brier(cal_probs, labels),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--a5_val_preds", type=str, default=None, help="Optional A5 val.jsonl predictions for fair calibration.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ckpt_root = ROOT / cfg["training"]["output_dir"]
    ckpt_dir = Path(args.checkpoint) if args.checkpoint else ckpt_root / "mini_clairic_a4"
    val_path = ROOT / cfg["data"]["processed_dir"] / "val.jsonl"
    out_path = ROOT / cfg["calibration"]["output_path"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cal_cfg = cfg["calibration"]
    c_hall = float(cal_cfg["cost_hallucination"])
    c_abs = float(cal_cfg["cost_false_abstain"])
    n_bins = int(cfg["evaluation"].get("num_ece_bins", 15))

    val_rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = np.array([int(r["is_null"]) for r in val_rows], dtype=np.int64)

    print(f"[CALIBRATE] Loading Mini-Clairic from {ckpt_dir} ({len(val_rows)} val samples)...")
    model = MiniClairic.load_checkpoint(ckpt_dir)
    model.prepare_for_inference()
    a4_logits = np.array(
        [model.score_null_logit(row["chunks"], row["question"]) for row in val_rows],
        dtype=np.float64,
    )
    a4_cal = _calibrate_logits(a4_logits, labels, c_hall, c_abs, n_bins)
    del model

    models_cal: dict[str, dict[str, float]] = {"A4_mini_clairic": a4_cal}

    deberta_dir = ckpt_root / "deberta_a1"
    if deberta_dir.exists():
        from src.models.baselines import A1DebertaBaseline

        print(f"[CALIBRATE] Calibrating A1_deberta from {deberta_dir} on identical val.jsonl...")
        a1 = A1DebertaBaseline(deberta_dir, max_length=int(cfg["model"].get("deberta_max_length", 384)))
        a1_logits = np.array(
            [a1.score_null_logit(row["chunks"], row["question"]) for row in val_rows],
            dtype=np.float64,
        )
        models_cal["A1_deberta"] = _calibrate_logits(a1_logits, labels, c_hall, c_abs, n_bins)
        del a1

    if args.a5_val_preds and Path(args.a5_val_preds).exists():
        a5_rows = [json.loads(l) for l in Path(args.a5_val_preds).read_text(encoding="utf-8").splitlines() if l.strip()]
        p_raw = np.clip(np.array([float(r.get("raw_p_null", r.get("p_null", 0.5))) for r in a5_rows]), 1e-6, 1.0 - 1e-6)
        a5_y = np.array([int(r["is_null"]) for r in a5_rows], dtype=np.int64)
        a5_logits = np.log(p_raw / (1.0 - p_raw))
        models_cal["A5_clairic_reference"] = _calibrate_logits(a5_logits, a5_y, c_hall, c_abs, n_bins)

    # Preserve top-level A4 keys for backward compatibility.
    payload = {
        "checkpoint": str(ckpt_dir.relative_to(ROOT)) if ckpt_dir.is_relative_to(ROOT) else str(ckpt_dir),
        "val_path": str(val_path.relative_to(ROOT)),
        "n_val": len(val_rows),
        **a4_cal,
        "models": models_cal,
    }

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[CALIBRATE] Saved {out_path}:\n{json.dumps(payload, indent=2)}")


if __name__ == "__main__":
    main()
