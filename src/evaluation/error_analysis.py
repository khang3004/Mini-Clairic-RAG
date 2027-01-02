"""ACL Short Paper artifact exporter: LaTeX tables, PDF figures & top-50 error taxonomy."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import compute_ece, compute_reliability_bins


def _fmt(val: float | None, pct: bool = False, decimals: int = 3) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "--"
    if pct:
        return f"{val * 100:.1f}"
    return f"{val:.{decimals}f}"


def _bold_best(rows: list[tuple[str, dict[str, Any]]], key: str, higher: bool = True, pct: bool = False, decimals: int = 3) -> dict[str, str]:
    vals = {name: d.get(key) for name, d in rows if d.get(key) is not None}
    if not vals:
        return {name: "--" for name, _ in rows}
    best_val = max(vals.values()) if higher else min(vals.values())
    out = {}
    for name, d in rows:
        v = d.get(key)
        s = _fmt(v, pct=pct, decimals=decimals)
        if v is not None and abs(v - best_val) < 1e-9:
            out[name] = f"\\textbf{{{s}}}"
        else:
            out[name] = s
    return out


def export_table1(summary: dict[str, Any], out_path: Path) -> None:
    keys = [
        ("A1\\_deberta", "A1_deberta"),
        ("A2\\_qwen\\_uncon.", "A2_qwen_unconstrained"),
        ("A3\\_qwen\\_xgr.", "A3_qwen_xgrammar_naive"),
        ("A3\\_sft\\_nullable", "A3_sft_nullable"),
        ("A4\\_mini\\_clairic (4B)", "A4_mini_clairic"),
        ("A5\\_clairic\\_flash (9B)", "A5_clairic_reference"),
    ]
    rows = [(label, summary[k]) for label, k in keys if k in summary]
    cols = [
        ("em", True, True, 1),
        ("f1", True, True, 1),
        ("abstention_f1", True, True, 1),
        ("syntax_validity_rate", True, True, 1),
        ("forced_hallucination_rate", False, True, 1),
        ("span_grounding_rate", True, True, 1),
        ("ece", False, False, 3),
        ("latency_p50_ms", False, False, 1),
        ("latency_mean_ms", False, False, 1),
        ("latency_p95_ms", False, False, 1),
    ]
    formatted = {c[0]: _bold_best(rows, c[0], higher=c[1], pct=c[2], decimals=c[3]) for c in cols}
    cap_range = "A1--A5" if "A5_clairic_reference" in summary else "A1--A4"

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lcccccccccc}",
        "\\toprule",
        "System & EM & F1 & Abs-F1 & Valid\\% & F-Hall\\% & Ground\\% & ECE & p50(ms) & Mean(ms) & p95(ms) \\\\",
        "\\midrule",
    ]
    for label, _ in rows:
        cells = " & ".join(formatted[c[0]][label] for c in cols)
        lines.append(f"{label} & {cells} \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            f"\\caption{{Main comparison on frozen test split across {cap_range} (bold = best).}}",
            "\\label{tab:main_comparison}",
            "\\end{table*}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_table2(summary: dict[str, Any], out_path: Path) -> None:
    keys = [
        ("A4 (Full)", "A4_mini_clairic"),
        ("A4a (No Temp)", "A4a_no_temp_scaling"),
        ("A4b (No Early-Exit)", "A4b_no_early_exit"),
        ("A4c (MSE Head)", "A4c_mse_head"),
    ]
    rows = [(label, summary[k]) for label, k in keys if k in summary]
    cols = [
        ("f1", True, True, 1),
        ("abstention_f1", True, True, 1),
        ("forced_hallucination_rate", False, True, 1),
        ("ece", False, False, 3),
        ("hl_gauss_spearman_rho", True, False, 3),
        ("coverage_80", True, True, 1),
        ("mean_generated_tokens", False, False, 1),
        ("latency_p50_ms", False, False, 1),
    ]
    formatted = {c[0]: _bold_best(rows, c[0], higher=c[1], pct=c[2], decimals=c[3]) for c in cols}

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        "Variant & F1 & Abs-F1 & F-Hall\\% & ECE & $\\rho$ & Cov80\\% & Tok & p50(ms) \\\\",
        "\\midrule",
    ]
    for label, _ in rows:
        cells = " & ".join(formatted[c[0]][label] for c in cols)
        lines.append(f"{label} & {cells} \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Ablation study on Mini-Clairic components (bold = best).}",
            "\\label{tab:ablation}",
            "\\end{table}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_reliability_diagram(
    raw_preds: list[dict[str, Any]],
    cal_preds: list[dict[str, Any]],
    n_bins: int,
    out_path: Path,
) -> None:
    y = np.array([int(r["is_null"]) for r in cal_preds], dtype=np.float64)
    p_before = np.array([float(r.get("raw_p_null", r.get("p_null", 0.5))) for r in raw_preds], dtype=np.float64)
    p_after = np.array([float(r.get("p_null", 0.5)) for r in cal_preds], dtype=np.float64)

    ece_before = compute_ece(p_before, y, n_bins=n_bins)
    ece_after = compute_ece(p_after, y, n_bins=n_bins)

    b_before = compute_reliability_bins(p_before, y, n_bins=n_bins)
    b_after = compute_reliability_bins(p_after, y, n_bins=n_bins)

    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.2, label="Perfect calibration")

    for bins, label, color, marker in [
        (b_before, f"Before Temp Scaling (ECE={ece_before:.3f})", "#d95f02", "s"),
        (b_after, f"After Temp Scaling (ECE={ece_after:.3f})", "#1b9e77", "o"),
    ]:
        xs = [c for c, a in zip(bins["confidences"], bins["accuracies"]) if not math.isnan(a)]
        ys = [a for a in bins["accuracies"] if not math.isnan(a)]
        if xs:
            ax.plot(xs, ys, marker=marker, color=color, linewidth=1.8, markersize=5, label=label)

    ax.set_xlabel("Predicted $p_{\\mathrm{null}}$")
    ax.set_ylabel("Empirical Unanswerable Rate")
    ax.set_title("Reliability Diagram — Abstention Gate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_hallucination_latency_pareto(
    cal_preds: list[dict[str, Any]],
    tau_star: float,
    out_path: Path,
) -> None:
    taus = np.linspace(0.05, 0.95, 37)
    y_null = np.array([int(r["is_null"]) for r in cal_preds], dtype=np.int64)
    probs = np.array([float(r.get("p_null", 0.5)) for r in cal_preds], dtype=np.float64)
    # Use only authentically bs=1 timed rows for the latency curve (batched rows have latency_ms=None).
    timed = [
        r for r in cal_preds
        if r.get("prefill_ms") is not None and r.get("full_latency_ms") is not None
    ]
    if not timed:
        timed = [r for r in cal_preds if r.get("latency_ms") is not None]
    y_lat_probs = np.array([float(r.get("p_null", 0.5)) for r in timed], dtype=np.float64)
    prefill_ms = np.array(
        [float(r["prefill_ms"]) if r.get("prefill_ms") is not None else float(r["latency_ms"]) * 0.35 for r in timed]
    )
    full_ms = np.array(
        [float(r["full_latency_ms"]) if r.get("full_latency_ms") is not None else float(r["latency_ms"]) for r in timed]
    )

    hall_rates, recalls, lats = [], [], []
    for t in taus:
        pred_null = (probs > t).astype(np.int64)
        null_mask = y_null == 1
        hall_rates.append(float(np.mean(pred_null[null_mask] == 0)) * 100 if np.any(null_mask) else 0.0)
        recalls.append(float(np.mean(pred_null[null_mask] == 1)) * 100 if np.any(null_mask) else 0.0)
        if len(timed) > 0:
            est_lat = np.where((y_lat_probs > t), prefill_ms, np.maximum(full_ms, prefill_ms))
            lats.append(float(np.mean(est_lat)))
        else:
            lats.append(0.0)

    fig, ax1 = plt.subplots(figsize=(5.4, 4.0))
    ax1.plot(taus, hall_rates, color="#d95f02", linewidth=2.0, label="Forced Hallucination (%)")
    ax1.plot(taus, recalls, color="#1b9e77", linewidth=2.0, label="Abstention Recall (%)")
    ax1.axvline(tau_star, color="#7570b3", linestyle="--", linewidth=1.4, label=f"$\\tau^*={tau_star:.2f}$")
    ax1.set_xlabel("Abstention Threshold $\\tau$")
    ax1.set_ylabel("Rate (%)")
    ax1.set_ylim(-2, 105)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(taus, lats, color="#386cb0", linestyle=":", linewidth=1.8, label="Mean Latency (ms)")
    ax2.set_ylabel("Estimated Mean Latency (ms)", color="#386cb0")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)
    ax1.set_title("Threshold Sweep: Hallucination, Recall & Latency")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_hl_gauss_examples(cal_preds: list[dict[str, Any]], out_path: Path) -> None:
    edges = np.linspace(0.0, 5.0, 51)
    centers = 0.5 * (edges[:-1] + edges[1:])

    gold_ex, hard_ex, irr_ex = None, None, None
    for r in cal_preds:
        grades = r.get("chunk_grades")
        scores = r.get("chunk_scores")
        if not grades or not scores:
            continue
        for g, s in zip(grades, scores):
            if not g.get("pmf"):
                continue
            if gold_ex is None and s >= 4.9:
                gold_ex = (g, s)
            elif hard_ex is None and 0.5 <= s < 4.9:
                hard_ex = (g, s)
            elif irr_ex is None and s < 0.5:
                irr_ex = (g, s)
        if gold_ex and hard_ex and irr_ex:
            break

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
    specs = [
        ("Gold Chunk", gold_ex, "#1b9e77"),
        ("Hard Distractor", hard_ex, "#d95f02"),
        ("Cross-Article Distractor", irr_ex, "#7570b3"),
    ]
    for ax, (title, item, color) in zip(axes, specs):
        if item is None:
            ax.text(0.5, 0.5, "No sample", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            continue
        g, true_s = item
        pmf = np.asarray(g["pmf"], dtype=np.float64)
        ax.bar(centers, pmf, width=0.095, color=color, alpha=0.75, label="Predicted PMF")
        ax.axvspan(g["q10"], g["q90"], color=color, alpha=0.18, label="80% Interval")
        ax.axvline(true_s, color="black", linestyle="--", linewidth=1.4, label=f"True y={true_s:.2f}")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Relevance Score")
        ax.set_xlim(0, 5)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Probability Mass")
    fig.suptitle("Predicted Truncated HL-Gauss Distributions", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def export_error_cases(cal_preds: list[dict[str, Any]], out_path: Path, limit: int = 50) -> None:
    errors: list[dict[str, Any]] = []
    for r in cal_preds:
        is_null = int(r["is_null"])
        pred_ans = r.get("pred_answer")
        cat = None
        if is_null == 0 and pred_ans is None:
            cat = "false_abstention"
        elif is_null == 1 and pred_ans is not None:
            cat = "uncaught_hallucination"
        elif is_null == 0 and pred_ans is not None:
            ev = r.get("pred_evidence_span")
            if not ev or not any(ev in c for c in r.get("chunks", [])):
                cat = "span_drift"
            elif r.get("chunk_grades") and r.get("gold_chunk_idx") is not None:
                preds = [g["expected"] for g in r["chunk_grades"]]
                if int(np.argmax(preds)) != int(r["gold_chunk_idx"]):
                    cat = "retriever_miss"

        if cat is not None:
            errors.append(
                {
                    "id": r["id"],
                    "category": cat,
                    "bucket": r["bucket"],
                    "question": r["question"],
                    "is_null": is_null,
                    "gold_answer": r.get("gold_answer"),
                    "pred_answer": pred_ans,
                    "pred_evidence_span": r.get("pred_evidence_span"),
                    "p_null": r.get("p_null"),
                    "early_exited": r.get("early_exited"),
                }
            )
    with out_path.open("w", encoding="utf-8") as f:
        for row in errors[:limit]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    results_dir = ROOT / cfg["evaluation"]["results_dir"]
    art_dir = results_dir / "acl_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((results_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    cal_meta = json.loads((ROOT / cfg["calibration"]["output_path"]).read_text(encoding="utf-8"))

    a4_path = results_dir / "preds_A4_mini_clairic.jsonl"
    a4a_path = results_dir / "preds_A4a_no_temp_scaling.jsonl"
    a4_preds = [json.loads(l) for l in a4_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    a4a_preds = [json.loads(l) for l in a4a_path.read_text(encoding="utf-8").splitlines() if l.strip()] if a4a_path.exists() else a4_preds

    export_table1(summary, art_dir / "table1_main_comparison.tex")
    export_table2(summary, art_dir / "table2_ablation_study.tex")
    plot_reliability_diagram(a4a_preds, a4_preds, int(cfg["evaluation"].get("num_ece_bins", 15)), art_dir / "fig1_reliability_diagram.pdf")
    plot_hallucination_latency_pareto(a4_preds, float(cal_meta["tau_star"]), art_dir / "fig2_hallucination_latency_pareto.pdf")
    plot_hl_gauss_examples(a4_preds, art_dir / "fig3_hl_gauss_examples.pdf")
    export_error_cases(a4_preds, art_dir / "error_cases_top50.jsonl", limit=50)

    print(f"[ACL] Exported all tables, PDF figures, and error cases to {art_dir}")


if __name__ == "__main__":
    main()
