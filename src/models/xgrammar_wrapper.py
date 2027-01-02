"""Strict XGrammar JSON Schema CFG compiler & Hugging Face LogitsProcessor (no silent fallback)."""

from __future__ import annotations

from typing import Any

import torch
from transformers import LogitsProcessor

ANSWER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        # CFG-level maxLength guarantees greedy decode closes '"}' before max_new_tokens.
        "answer": {"type": "string", "maxLength": 120},
        "evidence_span": {"type": "string", "maxLength": 240},
    },
    "required": ["answer", "evidence_span"],
    "additionalProperties": False,
}

NULLABLE_ANSWER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"anyOf": [{"type": "string", "maxLength": 120}, {"type": "null"}]},
        "evidence_span": {"anyOf": [{"type": "string", "maxLength": 240}, {"type": "null"}]},
    },
    "required": ["answer", "evidence_span"],
    "additionalProperties": False,
}


def _import_xgrammar() -> Any:
    try:
        import xgrammar as xgr
    except Exception as exc:
        raise RuntimeError(
            "xgrammar is required for constrained JSON decoding and failed to import. "
            "No silent fallback is permitted."
        ) from exc
    return xgr


class XGrammarHFLogitsProcessor(LogitsProcessor):
    """Transformers-compatible LogitsProcessor backed by xgrammar.GrammarMatcher."""

    def __init__(self, constraint: "XGrammarJSONConstraint", batch_size: int = 1) -> None:
        self.constraint = constraint
        self.xgr = constraint.xgr
        self.vocab_size = constraint.vocab_size
        self.matchers = [constraint.new_matcher() for _ in range(batch_size)]
        self.bitmask = self.xgr.allocate_token_bitmask(batch_size, self.vocab_size)
        self._last_prompt_len: int | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if scores.shape[0] != len(self.matchers):
            raise RuntimeError(
                f"XGrammar batch size mismatch: scores={scores.shape[0]}, matchers={len(self.matchers)}"
            )

        # Advance matchers with newly generated token after the initial prompt step.
        if self._last_prompt_len is not None and input_ids.shape[1] > self._last_prompt_len:
            for i, matcher in enumerate(self.matchers):
                if not matcher.is_terminated():
                    tok = int(input_ids[i, -1].item())
                    if not matcher.accept_token(tok):
                        raise RuntimeError(
                            f"XGrammar rejected previously sampled token {tok} at batch index {i}."
                        )
        self._last_prompt_len = int(input_ids.shape[1])

        self.xgr.reset_token_bitmask(self.bitmask)
        for i, matcher in enumerate(self.matchers):
            if not matcher.is_terminated():
                matcher.fill_next_token_bitmask(self.bitmask, i)

        return self.constraint.apply_bitmask(scores, self.bitmask)


class XGrammarJSONConstraint:
    """Compiles strict JSON Schema CFG once and exposes direct masking + HF LogitsProcessor."""

    def __init__(
        self,
        tokenizer: Any,
        vocab_size: int,
        schema: dict[str, Any] | None = None,
        stop_token_ids: list[int] | None = None,
    ) -> None:
        self.xgr = _import_xgrammar()
        self.vocab_size = int(vocab_size)
        self.schema = schema if schema is not None else ANSWER_JSON_SCHEMA

        if stop_token_ids is None and getattr(tokenizer, "eos_token_id", None) is not None:
            stop_token_ids = [int(tokenizer.eos_token_id)]
        self.stop_token_ids = stop_token_ids

        try:
            self.tokenizer_info = self.xgr.TokenizerInfo.from_huggingface(
                tokenizer,
                vocab_size=self.vocab_size,
                stop_token_ids=self.stop_token_ids,
            )
            self.compiler = self.xgr.GrammarCompiler(self.tokenizer_info)
            self.compiled_grammar = self.compiler.compile_json_schema(
                self.schema,
                any_whitespace=False,
                strict_mode=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to compile XGrammar JSON schema (vocab_size={self.vocab_size}): {exc}. "
                "Hard failure enforced — no silent fallback."
            ) from exc

    def new_matcher(self) -> Any:
        try:
            return self.xgr.GrammarMatcher(
                self.compiled_grammar,
                override_stop_tokens=self.stop_token_ids,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to create XGrammar GrammarMatcher: {exc}") from exc

    def apply_bitmask(self, scores: torch.Tensor, bitmask: torch.Tensor) -> torch.Tensor:
        """Apply XGrammar bitmask safely across CPU, CUDA, and Apple Silicon MPS."""
        try:
            if scores.device.type == "cuda":
                out = scores.clone()
                bm = bitmask.to(device=out.device)
                self.xgr.apply_token_bitmask_inplace(
                    out, bm, vocab_size=self.vocab_size, backend="auto"
                )
                return out

            # xgrammar bitmask kernels support CPU/CUDA; run on CPU when tensor lives on MPS.
            out_cpu = scores.detach().to(device="cpu", dtype=torch.float32).clone()
            bm_cpu = bitmask.to(device="cpu")
            self.xgr.apply_token_bitmask_inplace(
                out_cpu, bm_cpu, vocab_size=self.vocab_size, backend="cpu"
            )
            return out_cpu.to(device=scores.device, dtype=scores.dtype)
        except Exception as exc:
            raise RuntimeError(f"Failed to apply XGrammar token bitmask: {exc}") from exc

    def allocate_reusable_bitmask(self, batch_size: int = 1) -> torch.Tensor:
        """Allocate a reusable token bitmask once per sequence to avoid per-step alloc overhead."""
        return self.xgr.allocate_token_bitmask(batch_size, self.vocab_size)

    def mask_logits_fast(
        self,
        matcher: Any,
        scores: torch.Tensor,
        bitmask: torch.Tensor,
    ) -> torch.Tensor:
        """Mask a single (1, V) or (V,) logits tensor reusing a caller-allocated bitmask."""
        squeeze = scores.dim() == 1
        s2d = scores.unsqueeze(0) if squeeze else scores
        self.xgr.reset_token_bitmask(bitmask)
        if not matcher.is_terminated():
            matcher.fill_next_token_bitmask(bitmask, 0)
        try:
            if s2d.device.type == "cuda":
                out = s2d.clone()
                bm = bitmask.to(device=out.device, non_blocking=True)
                self.xgr.apply_token_bitmask_inplace(
                    out, bm, vocab_size=self.vocab_size, backend="auto"
                )
                return out.squeeze(0) if squeeze else out
            masked = self.apply_bitmask(s2d, bitmask)
            return masked.squeeze(0) if squeeze else masked
        except Exception as exc:
            raise RuntimeError(f"Failed to apply XGrammar token bitmask (fast path): {exc}") from exc

    def mask_logits(self, matcher: Any, scores: torch.Tensor) -> torch.Tensor:
        """Mask a single (1, V) or (V,) logits tensor for one step of manual decoding."""
        bitmask = self.allocate_reusable_bitmask(1)
        return self.mask_logits_fast(matcher, scores, bitmask)

    def make_logits_processor(self, batch_size: int = 1) -> XGrammarHFLogitsProcessor:
        return XGrammarHFLogitsProcessor(self, batch_size=batch_size)
