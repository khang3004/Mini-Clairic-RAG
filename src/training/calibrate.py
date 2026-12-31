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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ckpt_dir = Path(args.checkpoint) if args.checkpoint else ROOT / cfg["training"]["output_dir"] / "mini_clairic_a4"
    val_path = ROOT / cfg["data"]["processed_dir"] / "val.jsonl"
    out_path = ROOT / cfg["calibration"]["output_path"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    val_rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[CALIBRATE] Loading Mini-Clairic from {ckpt_dir} ({len(val_rows)} val samples)...")
    model = MiniClairic.load_checkpoint(ckpt_dir)
    model.eval()

    logits_list: list[float] = []
    labels_list: list[int] = []
    for row in val_rows:
        z_null = model.score_null_logit(row["chunks"], row["question"])
        logits_list.append(z_null)
        labels_list.append(int(row["is_null"]))

    logits = np.array(logits_list, dtype=np.float64)
    labels = np.array(labels_list, dtype=np.int64)
    raw_probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    temp = fit_temperature(logits, labels)
    cal_probs = 1.0 / (1.0 + np.exp(-np.clip(logits / temp, -30.0, 30.0)))

    cal_cfg = cfg["calibration"]
    c_hall = float(cal_cfg["cost_hallucination"])
    c_abs = float(cal_cfg["cost_false_abstain"])
    n_bins = int(cfg["evaluation"].get("num_ece_bins", 15))

    tau_info = find_bayes_threshold(cal_probs, labels, c_hall, c_abs)
    # Also compute simple accuracy / QA-proxy score at tau* (abstention F1 already included).
    pred_null = (cal_probs > tau_info["tau_star"]).astype(np.int64)
    val_acc = float(np.mean(pred_null == labels))

    payload = {
        "checkpoint": str(ckpt_dir.relative_to(ROOT)) if ckpt_dir.is_relative_to(ROOT) else str(ckpt_dir),
        "val_path": str(val_path.relative_to(ROOT)),
        "n_val": len(val_rows),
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

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[CALIBRATE] Saved {out_path}:\n{json.dumps(payload, indent=2)}")


if __name__ == "__main__":
    main()
