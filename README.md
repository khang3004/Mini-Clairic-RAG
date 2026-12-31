# Mini-Clairic: Null-Gated System-One Reader for Anti-Hallucination RAG

A reproducible 4B-parameter System-One Hybrid Reader that grades retrieved passages, decides whether to abstain before decoding, and enforces schema-valid JSON only when evidence is present. Built for **HCMUS Text Mining — Topic E.5 (Question-Answering Methods: Extractive, Generative, and RAG with Abstention)**, inspired by Cloudflare Clairic/Clef.

![Mini-Clairic Benchmark Overview](docs/figures/hero_benchmark.png)

| Headline Metric (Frozen Test, `n = 2,500`) | Mini-Clairic (A4, 4B LoRA) | DeBERTa-v3 (A1) | Naive XGrammar (A3) | Clairic-Flash (A5, 9B) | Delta (A4 vs. A5 / Best) |
|---|---:|---:|---:|---:|---:|
| Overall F1 | **78.6%** | 76.3% | 25.9% | 43.6% | +35.0 pts vs. A5 / +2.3 vs. A1 |
| Abstention F1 | **86.4%** | 83.4% | 0.0% | 8.1% | +78.3 pts vs. A5 / +3.0 vs. A1 |
| Forced Hallucination Rate (lower is better) | **8.2%** | 19.0% | 100.0% | 95.8% | **11.7× lower** vs. A5 / 2.3× vs. A1 |
| JSON Syntax Validity | **100.0%** | 100.0% | 100.0% | 99.9% | Hard CFG guarantee |
| Calibration ECE (lower is better) | **0.087** | 0.123 | — | 0.465 | **5.3× lower** vs. A5 |
| Empirical 80% Interval Coverage (HL-Gauss) | **80.3%** | — | — | — | +0.3 pts from 80.0% target |
| Median Latency p50 | **227 ms** | 83 ms | 3,523 ms | 2,010 ms | **8.8× faster** vs. A5 / **24.2×** vs. A4b |

---

## Why Naive Constrained Decoding Fails on Unanswerable RAG

Applying grammar constraints (`xgrammar`) directly to a generative RAG reader guarantees `100.0%` valid JSON, yet **forces the model to fabricate an answer on `100.0%` of unanswerable and retrieval-miss queries** (A3 above). Mini-Clairic decouples abstention and evidence grading from autoregressive decoding in a single backbone prefill pass:

```mermaid
flowchart LR
    P["Prompt: Top-3 Chunks + Question<br/>[CHUNK_1_END] [CHUNK_2_END] [CHUNK_3_END] &lt;ABS_GATE&gt;"] --> B["Single Backbone Prefill<br/>Qwen3-4B LoRA (use_cache=True)"]
    B --> G["&lt;ABS_GATE&gt; Hidden State<br/>p_null = sigmoid(z_null / T)"]
    B --> H["[CHUNK_k_END] Hidden States<br/>Truncated HL-Gauss (50 bins, [0, 5])"]
    G -- "p_null &gt; tau* (56.2% of test)" --> E["Early-Exit: return null<br/>0 tokens generated · 227 ms p50"]
    G -- "p_null &lt;= tau*" --> D["Reuse KV-Cache + XGrammar CFG<br/>Strict JSON + Span Grounding"]
    H --> Q["Per-Chunk PMF &amp; 80% Interval<br/>[q10, q50, q90] · nDCG@3 = 0.767"]
```

---

## Architecture & Mathematical Contracts

Every invariant is enforced by unit tests (`tests/test_math_invariants.py`) and deterministic pre-train / post-eval verification gates (`.agent/hooks/verify_invariants.py`).

1. **Leak-Free 3-Bucket RAG Synthesis (`data/prepare_data.py`)**
   - Splits `rajpurkar/squad_v2` strictly by `article_title` (`GroupShuffleSplit`, `0` title overlap across `train` / `val` / `test`; official `validation` locked as `test.jsonl`).
   - Per-split Hybrid Retrieval (`scipy.sparse` exact `BM25Okapi` + `BAAI/bge-small-en-v1.5` FAISS `IndexFlatIP` + RRF with `k = 60`).
   - Balanced regimes (`20,000` train / `2,500` val / `2,500` test): **50% `positive`** (verified exact character offsets + sentence-level `evidence_span`), **30% `unanswerable_semantic`** (high lexical-overlap traps), and **20% `retrieval_miss`** (gold chunk and answer-bearing chunks excluded to enforce parametric suppression).

2. **Truncated HL-Gauss Distributional Chunk Grading (`src/models/hl_gauss.py`)**
   - Discretizes continuous relevance $y_k \in [0, 5]$ into $B = 50$ uniform bins ($w = 0.1, \sigma = 0.75w$) using exact truncated Gaussian CDF integrals via `erf`, ensuring $\sum_{i=1}^{50} q_i(y) = 1.0 \pm 10^{-6}$ even at boundaries $y \in \{0, 5\}$.
   - Piecewise-linear inverse CDF extracts calibrated quantiles $[q_{0.10}, q_{0.50}, q_{0.90}]$ per chunk.

3. **Strict Multi-Task Loss Masking (`src/models/mini_clairic.py`)**
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \lambda_1 \mathcal{L}_{\text{null}} + \lambda_2 \mathcal{L}_{\text{HL-Gauss}}$$
   - $\mathcal{L}_{\text{LM}}$ masks (`-100`) all prompt tokens and every token of `is_null == 1` samples (safe zero-gradient handling on all-null micro-batches).
   - Four newly registered special tokens (`[CHUNK_1_END]`, `[CHUNK_2_END]`, `[CHUNK_3_END]`, `<ABS_GATE>`) train via a 4-row `special_token_delta` forward hook so AdamW never allocates state for the frozen 152k vocabulary.

4. **Post-Hoc Calibration on Validation Only (`src/training/calibrate.py`)**
   - Fits scalar temperature $T > 0$ via L-BFGS minimizing binary NLL on `val.jsonl` ($T = 1.764$), then sweeps $\tau^*$ minimizing asymmetric Bayes risk ($C_{\text{hallucination}} = 2.0, C_{\text{false\_abstain}} = 1.0 \Rightarrow \tau^* = 0.48$). Both parameters freeze in `calibration.json` before `test.jsonl` is evaluated.

5. **Zero-Fallback XGrammar Constrained Decoding (`src/models/xgrammar_wrapper.py`)**
   - Reuses prefill `past_key_values` in a direct greedy step loop with `xgrammar.GrammarMatcher` bitmasking and schema-level `maxLength` bounds (`120` / `240` chars), guaranteeing `100.0%` valid JSON without silent fallback.

---

## Full Benchmark Results (`Qwen3-4B-Instruct-2507`, `test = 2,500`)

### Main Comparison (`docs/tables/table1_main_comparison.tex`)

| System | EM | F1 | Abstention F1 | Valid % | Forced Hall. % | Grounding % | ECE | Brier | p50 (ms) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A1** `DeBERTa-v3-base` (Extractive) | 69.2 | 76.3 | 83.4 | 100.0 | 19.0 | 100.0 | 0.123 | 0.140 | **82.6** | 0.0 |
| **A2** `Qwen3-4B` Unconstrained RAG | 28.6 | 37.1 | 33.5 | 76.2 | 75.3 | 78.7 | — | — | 3,927.8 | 112.1 |
| **A3** `Qwen3-4B` + Naive XGrammar | 16.8 | 25.9 | 0.0 | 100.0 | 100.0 | 67.4 | — | — | 3,522.7 | 60.7 |
| **A4** **Mini-Clairic (Ours, 4B LoRA)** | **72.1** | **78.6** | **86.4** | **100.0** | **8.2** | 88.2 | **0.087** | **0.110** | 227.2 | **22.6** |
| **A5** `Cloudflare/clairic-flash` (9B Zero-Shot) | 36.4 | 43.6 | 8.1 | 99.9 | 95.8 | 88.9 | 0.465 | 0.447 | 2,010.1 | 14.6 |

> **Key Finding vs. Vanilla `Cloudflare/clairic-flash` (A5, 9B):** Even a 2.25× larger off-the-shelf System-One reader achieves the highest answerable-bucket quality (`82.9%` positive F1, `99.8%` positive grounding) yet collapses on adversarial unanswerable RAG (`96.8%` hallucination on `unanswerable_semantic`, `94.2%` on `retrieval_miss`, `ECE = 0.465`). Explicit `<ABS_GATE>` supervision + post-hoc Temperature Scaling ($T = 1.764$) + Bayes thresholding ($\tau^* = 0.48$) cuts Forced Hallucination **11.7×** while running **8.8× faster** at p50 on the same L4 GPU.

### Per-Bucket Breakdown

| System | `positive` (`n=1,250`) F1 | `unanswerable_semantic` (`n=750`) Hall. % | `retrieval_miss` (`n=500`) Hall. % | Early-Exit Rate |
|---|---:|---:|---:|---:|
| **A1** `DeBERTa-v3-base` | 71.7 | 26.8% | 7.4% | 47.0% |
| **A2** `Qwen3-4B` Unconstrained | 49.6 | 76.0% | 74.2% | 0.0% |
| **A3** `Qwen3-4B` + Naive XGrammar | 51.8 | 100.0% | 100.0% | 0.0% |
| **A4** **Mini-Clairic (Ours, 4B)** | 65.5 | **9.9%** | **5.8%** | **56.2%** |
| **A5** `Cloudflare/clairic-flash` (9B) | **82.9** | 96.8% | 94.2% | 0.0% |

### Ablation Study (`docs/tables/table2_ablation_study.tex`)

| Variant | F1 | Abs-F1 | Forced Hall. % | ECE | Brier | Cov@80% | Mean Tok | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A4 (Full: Temp Scaling + Early-Exit + HL-Gauss)** | 78.6 | **86.4** | **8.2** | 0.087 | **0.110** | **80.3%** | **22.6** | **227.2** |
| **A4a** (No Temp Scaling: $T=1.0, \tau=0.5$) | 78.7 | 86.4 | 8.8 | 0.078 | 0.115 | 80.3% | 22.9 | 228.6 |
| **A4b** (No Early-Exit: always decode, post-filter) | 78.6 | 86.4 | 8.2 | 0.087 | 0.110 | 80.3% | 50.3 | 5,488.0 |

---

## Diagnostic Figures

| Calibration Reliability (`fig1`) | Threshold Pareto Sweep (`fig2`) |
|---|---|
| ![Reliability Diagram](docs/figures/fig1_reliability_diagram.png) | ![Hallucination Latency Pareto](docs/figures/fig2_hallucination_latency_pareto.png) |

**Truncated HL-Gauss Distributional Predictions (`fig3`)** — multi-modal mass over `[0, 5]` separating gold passages, hard same-article distractors, and cross-article distractors (`Empirical 80% Coverage = 80.3%`, `nDCG@3 = 0.767`):

![HL-Gauss Example PMFs](docs/figures/fig3_hl_gauss_examples.png)

---

## Quickstart

### 1. Local Smoke Test (<5 min on Apple Silicon MPS or CPU)

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

# Gate 1: Download SQuAD 2.0, GroupShuffleSplit, Hybrid Retrieval & 3-bucket synthesis
.venv/bin/python data/prepare_data.py --config configs/smoke_test.yaml

# Gate 2: Mathematical & anti-leakage verification
.venv/bin/python -m pytest tests/test_math_invariants.py -v
PYTHONPATH=. .venv/bin/python .agent/hooks/verify_invariants.py --stage pre_train

# Gate 3: Smoke train A1 + A4 + A4c & calibrate on val.jsonl
.venv/bin/python src/training/train_deberta.py --config configs/smoke_test.yaml
.venv/bin/python src/training/train_mini_clairic.py --config configs/smoke_test.yaml
.venv/bin/python src/training/calibrate.py --config configs/smoke_test.yaml

# Gate 4: Benchmark, ACL LaTeX/PDF export & post-eval gate
.venv/bin/python src/evaluation/benchmark.py --config configs/smoke_test.yaml
.venv/bin/python src/evaluation/error_analysis.py --config configs/smoke_test.yaml
PYTHONPATH=. .venv/bin/python .agent/hooks/verify_invariants.py --stage post_eval
```

### 2. Full Publication Run on Google Colab (L4 24GB / A100 40GB)

Open [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb) with an **A100** or **L4** runtime. Cells 1–7 reproduce the complete `20k / 2.5k / 2.5k` run using [`configs/full_colab_l4.yaml`](configs/full_colab_l4.yaml) (`Qwen/Qwen3-4B-Instruct-2507`), checkpointing every 500 steps to Google Drive and exporting `acl_artifacts_overleaf.zip`. Cell 8 benchmarks `Cloudflare/clairic-flash` (9B, A5) in an isolated `uv venv` with automatic SM80/SM89 fallback and 25-sample Drive resume.

---

## Repository Layout

```text
.
├── AGENTS.md                        # Project constitution & mathematical invariants
├── GLOSSARY.md                      # Canonical domain vocabulary
├── configs/
│   ├── smoke_test.yaml              # 200/50/50 fast verification (Qwen2.5-0.5B)
│   └── full_colab_l4.yaml           # 20k/2.5k/2.5k ACL run (Qwen3-4B-Instruct-2507)
├── data/
│   └── prepare_data.py              # SQuAD 2.0 download, GroupShuffleSplit, 3-bucket synthesis
├── src/
│   ├── retrieval/hybrid_retriever.py# Exact sparse-CSC BM25Okapi + BGE-small FAISS + RRF
│   ├── models/
│   │   ├── hl_gauss.py              # Truncated HL-Gauss head, CDF quantile inverter & MSE ablation
│   │   ├── xgrammar_wrapper.py      # Strict JSON CFG compiler + HF LogitsProcessor
│   │   ├── mini_clairic.py          # Qwen LoRA + <ABS_GATE> Early-Exit + KV-cache decode loop
│   │   └── baselines.py             # A1 DeBERTa, A2 Unconstrained, A3 Naive XGrammar, A5 stub
│   ├── training/
│   │   ├── train_deberta.py         # Supervised extractive QA baseline
│   │   ├── train_mini_clairic.py    # Multi-task LoRA trainer with 500-step Drive resume
│   │   └── calibrate.py             # Post-hoc L-BFGS Temperature Scaling & Bayes tau* on val
│   └── evaluation/
│       ├── metrics.py               # EM, Token F1, Abstention F1, ECE, Brier, nDCG@3, Cov@80%
│       ├── benchmark.py             # Unified A1–A4 + ablations runner with p50/p95 profiling
│       ├── eval_a5_clairic.py       # Standalone Cloudflare/clairic-flash 9B evaluator
│       └── error_analysis.py        # Booktabs LaTeX tables, matplotlib PDF plots, error taxonomy
├── tests/test_math_invariants.py    # Pytest suite enforcing all mathematical contracts
├── notebooks/run_on_colab.ipynb     # Turnkey Colab runner with live streaming & Drive backup
├── docs/
│   ├── adr/                         # Architecture Decision Records (0001–0003)
│   ├── figures/                     # High-DPI benchmark & diagnostic PNGs
│   ├── results/                     # Frozen benchmark_summary.json & calibration.json
│   └── tables/                      # Publication-ready LaTeX tables
└── .agent/                          # Project skills & deterministic invariant verification hooks
```

---

## Architecture Decision Records & Documentation

- [GLOSSARY.md](GLOSSARY.md) — Canonical definitions for System-One Reader, Abstention Gate, Sample Buckets, Truncated HL-Gauss, Forced Hallucination, and Span Grounding.
- [ADR 0001](docs/adr/0001-dual-backbone-smoke-vs-full.md) — Dual backbone selection (`Qwen2.5-0.5B` for local MPS smoke tests vs. `Qwen3-4B-Instruct-2507` for Colab L4/A100).
- [ADR 0002](docs/adr/0002-manual-kv-cache-xgrammar-decode.md) — Single prefill + manual KV-cache decode loop with direct `xgrammar.GrammarMatcher` bitmasking.
- [ADR 0003](docs/adr/0003-cost-sensitive-bayes-threshold.md) — Cost-sensitive Bayes risk minimization ($C_{\text{hall}} = 2.0, C_{\text{abs}} = 1.0$) on post-hoc calibrated validation probabilities.

---

## Citation

See [`CITATION.bib`](CITATION.bib) or cite:

```bibtex
@misc{khangds2026miniclairic,
  title  = {Mini-Clairic: Null-Gated System-One Reader for Anti-Hallucination RAG},
  author = {KhangDS},
  year   = {2026},
  url    = {https://github.com/khang3004/Mini-Clairic-RAG}
}
```
