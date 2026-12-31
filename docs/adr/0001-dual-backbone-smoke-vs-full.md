# Dual Backbone for Smoke Test vs. Full Colab Run

Local development runs on an 18 GB Apple Silicon Mac (MPS), while full paper experiments run on a 24 GB L4 or 40 GB A100 Colab GPU under a 200 CCU budget. We use `Qwen/Qwen2.5-0.5B-Instruct` in `configs/smoke_test.yaml` for fast local verification (<3 min data/tests, ~5 min full smoke train) and `Qwen/Qwen3-4B-Instruct-2507` (non-thinking dense Transformer, Apache 2.0, ~8 GB in bf16) in `configs/full_colab_l4.yaml` for publication numbers.

## Considered Options

- `Qwen/Qwen2.5-3B-Instruct`: earlier generation; dropped in favor of `Qwen3-4B-Instruct-2507` for stronger modern instruction following while retaining standard `DynamicCache` + `xgrammar 0.2.9` support.
- `Qwen/Qwen3.5-4B`: hybrid Gated DeltaNet linear-attention + vision encoder; rejected because non-standard cache layout breaks our verified manual KV-cache decode loop.
- `Qwen/Qwen4-35B-A3B` & `meta-models/Muse-Glimmer-1.5-30B`: 30B–35B weights (~60–70 GB bf16) exceed L4 24GB / A100 40GB VRAM and contradict the lightweight System-One Reader scope.

## Consequences

- Smoke-test metrics verify mathematical invariants, pipeline wiring, and artifact contracts — never paper claims.
- `Qwen3-4B-Instruct-2507` keeps identical LoRA target modules, `DynamicCache` layout, and verified `xgrammar 0.2.9` compilation with zero `<think>` latency overhead.
