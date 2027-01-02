"""
Deterministic Verification Gate for Mini-Clairic RAG Project.
Blocks progression if ANY data leakage, mathematical, or early-exit invariant is violated.
"""
import argparse
import json
import sys
from pathlib import Path


def check_data_leakage(processed_dir: Path) -> None:
    splits = {}
    for name in ["train", "val", "test"]:
        path = processed_dir / f"{name}.jsonl"
        assert path.exists(), f"Missing dataset split: {path}"
        titles = set()
        buckets = {"positive": 0, "unanswerable_semantic": 0, "retrieval_miss": 0}
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                titles.add(row["article_title"])
                buckets[row["bucket"]] = buckets.get(row["bucket"], 0) + 1
                assert len(row["chunks"]) == 3, f"Expected 3 chunks, got {len(row['chunks'])}"
                assert len(row["chunk_scores"]) == 3, "Missing 3 HL-Gauss chunk scores"
                for s in row["chunk_scores"]:
                    assert 0.0 <= s <= 5.0, f"HL-Gauss target out of bounds: {s}"
                if row["is_null"] == 0:
                    c = row["chunks"][row["gold_chunk_idx"]]
                    extracted = c[row["char_start"]:row["char_end"]]
                    assert extracted == row["answer"], (
                        f"Span mismatch: '{extracted}' != '{row['answer']}'"
                    )
        splits[name] = titles
        print(f"[PASS] {name}: {sum(buckets.values())} samples | buckets={buckets}")

    assert splits["train"].isdisjoint(splits["val"]), "LEAKAGE: train/val share article_title!"
    assert splits["train"].isdisjoint(splits["test"]), "LEAKAGE: train/test share article_title!"
    assert splits["val"].isdisjoint(splits["test"]), "LEAKAGE: val/test share article_title!"
    print("[PASS] Zero article_title overlap across train / val / test.")


def check_hl_gauss_math() -> None:
    import torch
    from src.models.hl_gauss import HLGaussHead

    head = HLGaussHead(hidden_size=64, num_bins=50, v_min=0.0, v_max=5.0)
    boundary_y = torch.tensor([0.0, 0.05, 2.5, 4.95, 5.0])
    q = head.encode_targets(boundary_y)
    assert q.shape == (5, 50), f"Bad HL-Gauss shape: {q.shape}"
    row_sums = q.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5), (
        f"Truncated HL-Gauss PMF does not sum to 1: {row_sums}"
    )
    assert (q >= 0).all(), "Negative probability in HL-Gauss target!"

    # Verify CDF quantile monotonicity: q10 <= q50 <= q90
    dummy_logits = torch.randn(5, 50)
    stats = head.predict_distribution(dummy_logits)
    assert (stats["q10"] <= stats["median"] + 1e-6).all(), "q10 > median!"
    assert (stats["median"] <= stats["q90"] + 1e-6).all(), "median > q90!"
    print("[PASS] Truncated HL-Gauss normalization & CDF quantile monotonicity verified.")


def check_acl_artifacts(results_dir: Path) -> None:
    required = [
        results_dir / "calibration.json",
        results_dir / "benchmark_summary.json",
        results_dir / "acl_artifacts" / "table1_main_comparison.tex",
        results_dir / "acl_artifacts" / "table2_ablation_study.tex",
        results_dir / "acl_artifacts" / "fig1_reliability_diagram.pdf",
        results_dir / "acl_artifacts" / "fig2_hallucination_latency_pareto.pdf",
        results_dir / "acl_artifacts" / "error_cases_top50.jsonl",
    ]
    missing = [str(p) for p in required if not p.exists()]
    assert not missing, f"Missing required ACL artifacts: {missing}"

    summary = json.loads((results_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    for key in ["A1_deberta", "A2_qwen_unconstrained", "A3_qwen_xgrammar_naive", "A4_mini_clairic"]:
        assert key in summary, f"Missing benchmark entry: {key}"
    assert summary["A3_qwen_xgrammar_naive"]["syntax_validity_rate"] >= 0.999, (
        "XGrammar failed to enforce 100% syntax validity!"
    )
    print("[PASS] All benchmark entries and ACL paper artifacts verified.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["pre_train", "post_eval"], required=True)
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()

    if args.stage == "pre_train":
        check_data_leakage(Path("data/processed"))
        check_hl_gauss_math()
    elif args.stage == "post_eval":
        check_acl_artifacts(Path(args.results_dir))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[INVARIANT FAILURE] {exc}", file=sys.stderr)
        sys.exit(1)
