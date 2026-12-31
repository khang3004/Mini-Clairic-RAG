---
name: eval-and-acl-report
description: 5-approach benchmark harness, calibration metrics (ECE/Brier), Forced Hallucination audit, ablation suite, error taxonomy, and publication-ready ACL Short Paper LaTeX tables and PDF plots.
---

# Skill: Evaluation, Calibration & ACL Short Paper Artifacts

## 1. Five Comparative Approaches (Minimum 4 Required)

Evaluate all systems on the EXACT same frozen `data/processed/test.jsonl` (using identical Top-3 retrieved chunks):

- **A1 (`DeBERTa-v3-base` Extractive Baseline):** Fine-tuned encoder with Start/End span pointers + `[CLS]` No-Answer binary head.
- **A2 (`Qwen2.5-3B` Unconstrained RAG):** Zero/few-shot structured JSON prompting without grammar constraints.
- **A3 (`Qwen2.5-3B` + Naive XGrammar):** Identical backbone + XGrammar JSON schema enforcement WITHOUT `p_null` gate (specifically designed to measure **Forced Hallucination** on unanswerable & retrieval-miss buckets).
- **A4 (`Mini-Clairic` — Ours):** Fine-tuned LoRA + Early-Exit `p_null` Gate + Temp Scaling + HL-Gauss Chunk Grader + XGrammar + Span Grounding.
  - **Mandatory Ablations on A4:**
    - `A4a`: Without Temperature Scaling ($T = 1.0, \tau = 0.5$).
    - `A4b`: Without Early-Exit (always decode, post-filter by `p_null`) — proves latency savings.
    - `A4c`: MSE Regression Head vs. HL-Gauss Head on chunk grading — proves distributional superiority.
- **A5 (`Cloudflare/clairic-flash` Optional Reference):** Clean adapter enabled only if `CLOUDFLARE_API_TOKEN` or local weights are provided; skipped gracefully with clear log otherwise.

## 2. Quantitative Metrics (`src/evaluation/metrics.py`)

Compute and export per-approach AND per-bucket (`positive`, `unanswerable_semantic`, `retrieval_miss`):

1. **Standard QA:** Exact Match (EM), Token F1 (SQuAD v2 official normalization), Abstention Precision / Recall / F1.
2. **Hallucination & Structure:**
   - `Syntax Validity Rate (%)`: Valid JSON conforming strictly to schema.
   - `Forced Hallucination Rate (%)`: On `is_null == 1` samples, fraction where model outputs a non-null answer string.
   - `Span Grounding Rate (%)`: On predicted non-null answers, fraction whose `evidence_span` matches exact substring in input chunks.
3. **Probabilistic Calibration & HL-Gauss:**
   - `ECE` (Expected Calibration Error, 15 bins) and `Brier Score` for `p_null`.
   - `HL-Gauss Spearman rho`, `nDCG@3` (gold chunk ranking), and `Empirical 80% Interval Coverage` (fraction of true $y_k \in [q_{0.10}, q_{0.90}]$).
4. **System-One Efficiency:** `Latency p50 / p95 (ms)`, `Mean Generated Tokens`, `% Decode Tokens Saved by Early-Exit`.

## 3. ACL Short Paper Exports (`src/evaluation/error_analysis.py`)

Automatically generate under `results/acl_artifacts/`:

- `table1_main_comparison.tex`: Booktabs LaTeX table comparing A1–A4 across all primary metrics (bolding best values).
- `table2_ablation_study.tex`: Ablations (`A4` vs `A4a/A4b/A4c`).
- `fig1_reliability_diagram.pdf`: Reliability diagram (Before vs. After Temperature Scaling) showing ECE drop.
- `fig2_hallucination_latency_pareto.pdf`: Risk–Coverage / Threshold $\tau$ sweep curve (Forced Hallucination Rate vs. Recall & Latency).
- `fig3_hl_gauss_examples.pdf`: Example predicted PMFs over $[0, 5]$ for Gold Chunk vs. Hard Distractor vs. Irrelevant Chunk with 80% intervals.
- `error_cases_top50.jsonl`: Categorized failure cases (False Abstention, Uncaught Hallucination, Span Drift, Retriever Miss) ready for Section 5 (Error Analysis) of the ACL paper.
