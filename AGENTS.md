# AGENTS.md — Mini-Clairic: Null-Gated System-One Reader for Anti-Hallucination RAG

## 1. Mission & Academic Scope

Build a fully reproducible, mathematically rigorous end-to-end research codebase for **Topic E.5: Question-Answering Methods (Extractive + Generative + RAG with Abstention)** formatted for an **ACL Short Paper**.

We are NOT building a toy wrapper around an LLM API. We are engineering, training, calibrating, and benchmarking **Mini-Clairic** (a 3B-parameter System-One Hybrid Reader inspired by Cloudflare Clairic/Clef) against 4 comparative baselines on a **200 CCU Google Colab budget** (target GPU: L4 24GB or A100 40GB).

## 2. Repository Architecture (Enforced Layout)

```text
.
├── AGENTS.md
├── .agent/
│   ├── skills/
│   │   ├── data-pipeline/SKILL.md
│   │   ├── mini-clairic-math/SKILL.md
│   │   └── eval-and-acl-report/SKILL.md
│   └── hooks/
│       ├── hooks.json
│       └── verify_invariants.py
├── configs/
│   ├── smoke_test.yaml            # 200 samples, 1 epoch, runs in <3 mins (MANDATORY before full run)
│   └── full_colab_l4.yaml         # 20k train / 2.5k val / 2.5k test, Qwen2.5-3B-Instruct LoRA
├── data/
│   ├── raw/                       # Auto-downloaded SQuAD 2.0 cache
│   ├── processed/                 # train.jsonl, val.jsonl, test.jsonl, retrieval_index/
│   └── prepare_data.py            # End-to-end auto-download, Group Split, Hybrid Retrieval, 3-bucket synthesis
├── src/
│   ├── retrieval/
│   │   └── hybrid_retriever.py    # BM25 (rank_bm25) + Dense (BAAI/bge-small-en-v1.5 + faiss-cpu) + RRF
│   ├── models/
│   │   ├── hl_gauss.py            # Truncated HL-Gauss target encoding, Cross-Entropy loss, CDF quantile inverter
│   │   ├── xgrammar_wrapper.py    # Strict JSON CFG compiler + HF LogitsProcessor
│   │   ├── mini_clairic.py        # Qwen-3B LoRA + <ABS_GATE> Early-Exit p_null + Per-Chunk HL-Gauss + KV-Cache reuse
│   │   └── baselines.py           # A1 (DeBERTa-v3), A2 (Unconstrained Qwen), A3 (Naive XGrammar), A5 (Optional Clairic Ref)
│   ├── training/
│   │   ├── train_mini_clairic.py  # Multi-task trainer with masked LM loss & checkpoint resume
│   │   ├── train_deberta.py       # Supervised extractive baseline trainer
│   │   └── calibrate.py           # Post-hoc Temperature Scaling (T) & Bayes threshold (tau*) on VAL ONLY
│   └── evaluation/
│       ├── metrics.py             # EM, Token F1, Abstention F1, Syntax Validity, Forced Hallucination, ECE, Brier, Coverage@80%
│       ├── benchmark.py           # Unified runner across A1–A4 (+ optional A5) + latency p50/p95 profiler
│       └── error_analysis.py      # Failure taxonomy exporter + ACL LaTeX tables & matplotlib PDF figures
├── tests/
│   └── test_math_invariants.py    # Pytest suite enforcing all mathematical contracts
├── notebooks/
│   └── run_on_colab.ipynb         # Turnkey Colab notebook calling CLI scripts with Drive checkpoint mount
├── results/                       # JSON metrics, LaTeX tables, figures, error cases
└── requirements.txt
```

## 3. Non-Negotiable Mathematical & Engineering Invariants

Every agent writing or modifying code MUST obey these hard laws:

1. **Zero Data Leakage:** Dataset splitting MUST be strictly grouped by `article_title` (`GroupShuffleSplit`). `val` and `test` articles MUST be mathematically disjoint from `train` articles. SQuAD 2.0 official `validation` split is locked strictly as `test.jsonl`.
2. **Exact Truncated HL-Gauss Normalization:** For continuous relevance $y \in [0, 5]$ discretized into $B = 50$ uniform bins (width $w = 0.1$, $\sigma = 0.75w$), bin targets $q_i(y)$ MUST use exact truncated Gaussian integrals via `erf` so that $\sum_{i=1}^{B} q_i(y) = 1.0 \pm 10^{-6}$ even at boundaries $y = 0$ and $y = 5$.
3. **Strict Multi-Task Loss Masking:**
   $$
   \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \lambda_1 \mathcal{L}_{\text{null}} + \lambda_2 \mathcal{L}_{\text{HL-Gauss}}
   $$
   - $\mathcal{L}_{\text{LM}}$ MUST mask (`label = -100`) all prompt tokens AND all tokens of samples where `is_null == 1`.
   - $\mathcal{L}_{\text{null}}$ is computed via `BCEWithLogitsLoss` strictly on the final hidden state at `<ABS_GATE>`.
   - $\mathcal{L}_{\text{HL-Gauss}}$ is computed via Cross-Entropy on the final hidden states at `[CHUNK_1_END]`, `[CHUNK_2_END]`, `[CHUNK_3_END]`.
4. **True Early-Exit Inference (Zero Wasted Decode):** During inference, run backbone prefill ONCE (`use_cache=True`). Compute calibrated $p_{\text{null}} = \sigma(z_{\text{null}} / T)$. If $p_{\text{null}} > \tau^*$, return `null` immediately with `tokens_generated == 0`. Only when $p_{\text{null}} \le \tau^*$ pass `past_key_values` into XGrammar-constrained generation.
5. **No Silent Fallback on XGrammar:** If `xgrammar` fails to compile the JSON schema or apply the `LogitsProcessor`, raise a hard runtime error. NEVER silently fall back to unconstrained decoding.
6. **Calibration Integrity:** Temperature $T > 0$ and threshold $\tau^*$ MUST be fitted ONLY on `val.jsonl`, saved to `results/calibration.json`, and frozen before evaluating `test.jsonl`.
7. **Reproducibility & Resource Discipline:** Fix `seed = 42` everywhere. Default training uses `bf16` + LoRA ($r = 16, \alpha = 32$) + gradient checkpointing so L4 (24GB) never OOMs. Always pass `configs/smoke_test.yaml` before launching full runs.

## 4. Orchestrator Delegation Rules

- Break execution into 4 strict phases with mandatory verification gates between phases.
- Never proceed to Phase $k+1$ if `.agent/hooks/verify_invariants.py` fails for Phase $k$.
- Always load the matching `.agent/skills/<skill-name>/SKILL.md` before writing code in that domain.
