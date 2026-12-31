# Manual KV-Cache Decode Loop with XGrammar Bitmask

`transformers.generate()` combined with prefill `past_key_values` (`DynamicCache`), `cache_position`, and third-party `LogitsProcessor` wrappers frequently breaks across `transformers` minor versions or triggers silent re-prefill. We perform one explicit backbone prefill (`use_cache=True, output_hidden_states=True`), check the calibrated abstention gate, and only when answering run a greedy step loop reusing `past_key_values` while masking logits directly with `xgrammar.GrammarMatcher`.

## Consequences

- Zero wasted decode tokens on early-exit (`tokens_generated == 0`) is guaranteed by construction.
- Full-sequence confidence `exp(sum log P_G(y_t | S, y_<t))` is computed directly from the exact grammar-masked log-probabilities used to choose each token.
- XGrammar bitmasks run on CPU tensors when the model sits on MPS, then transfer back to the model device — hard failure if anything goes wrong, no unconstrained fallback.
