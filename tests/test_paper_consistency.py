"""Automated consistency checks keeping paper/main.tex locked to real code and JSON metrics."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_paper_macros_match_json_and_zero_stale_claims() -> None:
    macros_path = ROOT / "paper" / "generated_metrics.tex"
    main_tex_path = ROOT / "paper" / "main.tex"
    bib_path = ROOT / "paper" / "references.bib"
    summary_path = ROOT / "docs" / "results" / "benchmark_summary.json"
    cal_path = ROOT / "docs" / "results" / "calibration.json"

    assert macros_path.exists(), "Run src/evaluation/generate_paper_macros.py first."
    macros_text = macros_path.read_text(encoding="utf-8")
    main_tex = main_tex_path.read_text(encoding="utf-8")
    bib_text = bib_path.read_text(encoding="utf-8")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cal = json.loads(cal_path.read_text(encoding="utf-8"))

    # Parse \newcommand{\foo}{bar} pairs
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", macros_text))

    assert macros["calTemp"] == f"{float(cal['temperature']):.3f}"
    assert macros["calTau"] == f"{float(cal['tau_star']):.2f}"
    assert macros["aFourFOne"] == f"{summary['A4_mini_clairic']['f1']*100:.1f}"
    assert macros["aFourHall"] == f"{summary['A4_mini_clairic']['forced_hallucination_rate']*100:.1f}"
    assert macros["aFiveHall"] == f"{summary['A5_clairic_reference']['forced_hallucination_rate']*100:.1f}"
    assert macros["trainableTotalM"] == "36.4M"

    # Zero stale hallucinated claims permitted in main.tex
    banned = [
        "4.8 to gold",
        "1.5 to same-article",
        "9.2M",
        "johnson2019faiss",
        "linear gate",
        "System-One Structured Reader Model",
    ]
    for phrase in banned:
        assert phrase not in main_tex, f"Stale claim found in paper/main.tex: {phrase!r}"
        assert phrase not in bib_text, f"Stale claim found in paper/references.bib: {phrase!r}"

    # Required related-work citations must exist in both main.tex and references.bib
    for cite_key in ["asai2024selfrag", "yan2024corrective", "tam-etal-2024-speak", "johnson2021faiss"]:
        assert cite_key in main_tex, f"Missing citation in main.tex: {cite_key}"
        assert cite_key in bib_text, f"Missing BibTeX entry: {cite_key}"
