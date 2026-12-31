---
name: mini-clairic-math
description: Exact PyTorch implementation of Mini-Clairic (Qwen-3B LoRA + Early-Exit p_null Gate + Truncated HL-Gauss Distributional Head + XGrammar CFG LogitsProcessor + Shared KV-Cache).
---

# Skill: Mini-Clairic Architecture & Mathematical Contracts

## 1. Prompt Template & Special Tokens

Register four dedicated special tokens in the tokenizer and resize token embeddings:

```python
["[CHUNK_1_END]", "[CHUNK_2_END]", "[CHUNK_3_END]", "<ABS_GATE>"]
```

Exact input sequence format:

```text
[CONTEXT]
[Chunk 1]: {c1} [CHUNK_1_END]
[Chunk 2]: {c2} [CHUNK_2_END]
[Chunk 3]: {c3} [CHUNK_3_END]
[QUESTION]: {question}
[SCHEMA]: {"answer": "string", "evidence_span": "string"}
<ABS_GATE>
```

For `is_null == 0`, append target JSON string followed by `eos_token`:

```text
{"answer": "...", "evidence_span": "..."}<|im_end|>
```

## 2. Truncated HL-Gauss Module (`src/models/hl_gauss.py`)

Implement class `HLGaussHead(hidden_size, num_bins=50, v_min=0.0, v_max=5.0, sigma_ratio=0.75)`:

- Bin width $w = (v_{\max} - v_{\min}) / B$, $\sigma = \text{sigma\_ratio} \cdot w$.
- Bin edges $e_0, \dots, e_B$ via `torch.linspace(v_min, v_max, B + 1)`, centers $c_i = 0.5(e_i + e_{i+1})$.
- Target encoding `encode_targets(y)`:
  $$
  \Phi(u) = \frac{1}{2}\left(1 + \operatorname{erf}\left(\frac{u}{\sqrt{2}}\right)\right)
  $$
  $$
  q_i(y) = \frac{\Phi\left(\frac{e_{i+1} - y}{\sigma}\right) - \Phi\left(\frac{e_i - y}{\sigma}\right)}{\Phi\left(\frac{v_{\max} - y}{\sigma}\right) - \Phi\left(\frac{v_{\min} - y}{\sigma}\right)}
  $$
- **Head network:** 2-layer MLP (`Linear(d, d//4) -> GELU -> LayerNorm -> Linear(d//4, B)`).
- **Loss:** `-(q * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()`.
- **Inference stats `predict_distribution(logits)`:**
  - `pmf = softmax(logits)`
  - `expected = sum(pmf * centers)`
  - Compute exact piecewise-linear inverse CDF $F^{-1}(\alpha)$ for $\alpha \in \{0.10, 0.50, 0.90\}$, returning `median` ($q_{0.50}$) and `interval_80` ($[q_{0.10}, q_{0.90}]$).

## 3. Early-Exit Abstention Head (`p_null` Gate)

- Extract final layer hidden state $\mathbf{h}_{\text{gate}} \in \mathbb{R}^{B \times d}$ at the exact index of `<ABS_GATE>`.
- **Network:** `Linear(d, d//4) -> GELU -> Dropout(0.1) -> Linear(d//4, 1)` producing scalar logit $z_{\text{null}}$.
- **Training loss:** `BCEWithLogitsLoss(z_null, y_null.float())`.
- **Calibration parameter:** `temperature` ($T > 0$, initialized to `1.0`, fitted post-hoc on `val.jsonl` via L-BFGS minimizing NLL).

## 4. Multi-Task Training Forward (`src/models/mini_clairic.py`)

- **Backbone:** `Qwen/Qwen2.5-3B-Instruct` with `peft` LoRA (`r=16`, `lora_alpha=32`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`).
- Keep custom heads (`null_head`, `hl_gauss_head`) and newly added special token embeddings trainable in full precision (`float32` / `bf16`).
- **Critical Masking Rule:**
  - Set `labels[prompt_positions] = -100`.
  - For any sample in the batch with `is_null == 1`, set ALL labels of that sample to `-100`.
  - Compute `loss_lm` safely (handle edge case where an entire micro-batch has `is_null == 1` by setting `loss_lm = 0.0 * logits.sum()`).
- **Combined objective** (default $\lambda_1 = 1.0, \lambda_2 = 0.5$, configurable in YAML):
  $$
  \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \lambda_1 \mathcal{L}_{\text{null}} + \lambda_2 \mathcal{L}_{\text{HL-Gauss}}
  $$

## 5. XGrammar Constrained Decoding + Shared KV-Cache Inference

Implement `predict(chunks, question, tau, temperature)`:

1. **Prefill Once:** Run `backbone(input_ids=prompt_ids, attention_mask=attn_mask, use_cache=True, output_hidden_states=True)`.
2. **System-One Heads:**
   - Compute `p_null = sigmoid(null_head(h_gate) / temperature)`.
   - Compute per-chunk HL-Gauss distributions (`expected`, `median`, `q10`, `q90`) from `[CHUNK_k_END]` hidden states.
3. **Early-Exit Gate:**
   - If `p_null > tau`: immediately return `{answer: None, evidence_span: None, p_null, chunk_grades, early_exited: True, tokens_generated: 0, latency_ms}`.
4. **Constrained Decode with Shared KV-Cache** (only if `p_null <= tau`):
   - Compile strict JSON Schema via `xgrammar.GrammarCompiler`:
     ```json
     {
       "type": "object",
       "properties": {
         "answer": {"type": "string"},
         "evidence_span": {"type": "string"}
       },
       "required": ["answer", "evidence_span"],
       "additionalProperties": false
     }
     ```
   - Reuse the prefill `past_key_values` (properly handle `DynamicCache` / `cache_position` in Transformers) and run greedy/low-temp generation with XGrammar `LogitsProcessor` + `return_dict_in_generate=True`, `output_scores=True`.
5. **Compute Full-Sequence Confidence** from masked log-probs:
   $$
   \text{Conf}(y^*) = \exp\left(\sum_{t=1}^{T} \log P_{\mathcal{G}}(y_t \mid S, y_{<t})\right)
   $$
6. **Run Span Grounding Check:** Locate exact `evidence_span` in `chunks`; attach `span = {"chunk_idx": k, "char_start": s, "char_end": e}` if uniquely matched, else `span = None`.

## 6. Verified Runtime & Hardware Guardrails

- **Special Token Trainability:** Do NOT set `embed_tokens.weight.requires_grad_(True)` on the full vocabulary (wastes >2.5 GB AdamW state on 152k vocab). Train a 4-row `special_token_delta` parameter added via a `forward_hook` on `embed_tokens` and call `backbone.enable_input_require_grads()` when gradient checkpointing is enabled.
- **`xgrammar 0.2.9`:** Check version via `importlib.metadata.version("xgrammar")` (no `__version__`); apply bitmask with `backend="cpu"` when logits are on MPS; include JSON Schema `maxLength` bounds on `answer`/`evidence_span` so greedy decoding always closes `"}` within `max_new_tokens`.
- **Apple Silicon MPS (`torch 2.6`):** Pass `attn_implementation="eager"` on MPS to avoid Metal SDPA GQA crashes, and bucket padded batch lengths to multiples of 64 to prevent MPSGraph cache bloat.
- **Large-Scale BM25:** Precompute exact `BM25Okapi` weights as a `scipy.sparse.csc_matrix` rather than calling `BM25Okapi.get_scores()` in a Python loop over 20k+ queries.
