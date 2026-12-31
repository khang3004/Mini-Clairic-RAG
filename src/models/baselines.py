"""Comparative baselines: A1 (DeBERTa-v3), A2 (Unconstrained Qwen), A3 (Naive XGrammar), A5 (Optional Clairic)."""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForQuestionAnswering, AutoTokenizer

from src.models.mini_clairic import detect_device, ground_evidence_span, resolve_dtype
from src.models.xgrammar_wrapper import XGrammarJSONConstraint

JSON_OBJ_RE = re.compile(r"\{.*?\}", re.DOTALL)


def _format_rag_prompt(chunks: list[str], question: str) -> str:
    return (
        "Answer the question strictly using the provided chunks. "
        'Respond ONLY with a valid JSON object matching {"answer": string, "evidence_span": string}. '
        "Keep answer concise and evidence_span to one sentence.\n"
        f"[Chunk 1]: {chunks[0]}\n"
        f"[Chunk 2]: {chunks[1]}\n"
        f"[Chunk 3]: {chunks[2]}\n"
        f"Question: {question}\n"
        "JSON:"
    )


def _parse_json_answer(text: str) -> tuple[str | None, str | None, bool]:
    candidates = [text.strip()]
    m = JSON_OBJ_RE.search(text)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if (
                isinstance(obj, dict)
                and set(obj.keys()) == {"answer", "evidence_span"}
                and isinstance(obj["answer"], str)
                and isinstance(obj["evidence_span"], str)
            ):
                return obj["answer"], obj["evidence_span"], True
        except json.JSONDecodeError:
            continue
    return None, None, False


class A1DebertaBaseline:
    """Fine-tuned DeBERTa-v3 extractive QA scoring all 3 chunks + [CLS] null score."""

    def __init__(self, ckpt_dir: Path, max_length: int = 384, device: torch.device | None = None) -> None:
        self.device = device if device is not None else detect_device()
        self.tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(ckpt_dir).to(self.device)
        self.model.eval()
        self.max_length = max_length

    @torch.no_grad()
    def predict(self, chunks: list[str], question: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        best_span_score = -1e9
        best_null_score = -1e9
        best_answer = ""
        best_chunk_idx = 0

        for k, chunk in enumerate(chunks):
            enc = self.tokenizer(
                question,
                chunk,
                truncation="only_second",
                max_length=self.max_length,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping")[0].tolist()
            seq_ids = enc.sequence_ids(0)
            inputs = {key: val.to(self.device) for key, val in enc.items()}
            out = self.model(**inputs)

            s_logits = out.start_logits[0].float().cpu()
            e_logits = out.end_logits[0].float().cpu()
            null_score = float((s_logits[0] + e_logits[0]).item())
            if null_score > best_null_score:
                best_null_score = null_score

            # Restrict span search to context tokens (seq_ids == 1).
            ctx_idxs = [i for i, sid in enumerate(seq_ids) if sid == 1]
            if not ctx_idxs:
                continue
            max_s = max(ctx_idxs, key=lambda i: float(s_logits[i].item()))
            valid_e = [i for i in ctx_idxs if max_s <= i <= min(max_s + 30, ctx_idxs[-1])]
            if not valid_e:
                continue
            max_e = max(valid_e, key=lambda i: float(e_logits[i].item()))
            span_score = float((s_logits[max_s] + e_logits[max_e]).item())
            if span_score > best_span_score:
                best_span_score = span_score
                c_start = offsets[max_s][0]
                c_end = offsets[max_e][1]
                best_answer = chunk[c_start:c_end].strip()
                best_chunk_idx = k

        diff = best_null_score - best_span_score
        p_null = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, diff))))
        is_null_pred = p_null > 0.5 or not best_answer
        answer = None if is_null_pred else best_answer
        evidence = None if is_null_pred else best_answer
        span = ground_evidence_span(chunks, evidence) if evidence else None

        return {
            "answer": answer,
            "evidence_span": evidence,
            "span": span,
            "p_null": p_null,
            "syntax_valid": True,
            "early_exited": is_null_pred,
            "tokens_generated": 0,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "gold_pred_chunk": best_chunk_idx,
        }


class QwenBaselineBase:
    """Shared base for A2 (unconstrained) and A3 (naive XGrammar without abstention gate)."""

    def __init__(
        self,
        backbone_name: str,
        use_xgrammar: bool,
        precision: str = "bf16",
        max_new_tokens: int = 128,
        max_prompt_tokens: int = 640,
        device: torch.device | None = None,
    ) -> None:
        self.device = device if device is not None else detect_device()
        self.dtype = resolve_dtype(precision, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(backbone_name, trust_remote_code=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        load_kwargs: dict[str, Any] = {
            "torch_dtype": self.dtype,
            "trust_remote_code": False,
        }
        if self.device.type == "mps":
            load_kwargs["attn_implementation"] = "eager"
        self.model = AutoModelForCausalLM.from_pretrained(backbone_name, **load_kwargs).to(self.device)
        self.model.eval()
        self.use_xgrammar = use_xgrammar
        self.max_new_tokens = max_new_tokens
        self.max_prompt_tokens = max_prompt_tokens
        out_emb = self.model.get_output_embeddings()
        self.vocab_size = int(out_emb.weight.shape[0]) if out_emb is not None else len(self.tokenizer)
        self._xgr: XGrammarJSONConstraint | None = (
            XGrammarJSONConstraint(self.tokenizer, vocab_size=self.vocab_size)
            if use_xgrammar
            else None
        )

    @torch.no_grad()
    def predict(self, chunks: list[str], question: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        prompt = _format_rag_prompt(chunks, question)
        enc = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_prompt_tokens,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attn_mask = enc["attention_mask"].to(self.device)

        if not self.use_xgrammar:
            gen = self.model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            new_ids = gen[0, input_ids.shape[1] :].tolist()
        else:
            assert self._xgr is not None
            matcher = self._xgr.new_matcher()
            out = self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
            past_kv = out.past_key_values
            next_logits = out.logits[:, -1, :]
            cur_len = int(input_ids.shape[1])
            eos_id = self.tokenizer.eos_token_id
            new_ids = []

            for _ in range(self.max_new_tokens):
                if matcher.is_terminated():
                    break
                masked = self._xgr.mask_logits(matcher, next_logits.float())
                next_tok = int(torch.argmax(F.log_softmax(masked, dim=-1), dim=-1).item())
                if not matcher.accept_token(next_tok):
                    raise RuntimeError(f"A3 XGrammar rejected argmax token {next_tok}.")
                new_ids.append(next_tok)
                if eos_id is not None and next_tok == int(eos_id):
                    break
                if matcher.is_terminated():
                    break
                cur_len += 1
                step_out = self.model(
                    input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=self.device),
                    attention_mask=torch.ones((1, cur_len), dtype=torch.long, device=self.device),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = step_out.past_key_values
                next_logits = step_out.logits[:, -1, :]

        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        answer, evidence_span, syntax_valid = _parse_json_answer(raw_text)
        span = ground_evidence_span(chunks, evidence_span) if syntax_valid else None
        return {
            "answer": answer,
            "evidence_span": evidence_span,
            "span": span,
            "p_null": None,
            "syntax_valid": syntax_valid,
            "early_exited": False,
            "tokens_generated": len(new_ids),
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "raw_output": raw_text,
        }


class A2QwenUnconstrained(QwenBaselineBase):
    def __init__(self, backbone_name: str, **kwargs: Any) -> None:
        super().__init__(backbone_name, use_xgrammar=False, **kwargs)


class A3QwenXGrammarNaive(QwenBaselineBase):
    def __init__(self, backbone_name: str, **kwargs: Any) -> None:
        super().__init__(backbone_name, use_xgrammar=True, **kwargs)


class A5ClairicReference:
    """Optional Cloudflare Clairic reference adapter (skipped gracefully when unconfigured)."""

    @staticmethod
    def is_available() -> bool:
        return bool(os.environ.get("CLOUDFLARE_API_TOKEN") or os.environ.get("CLAIRIC_LOCAL_PATH"))

    def predict(self, chunks: list[str], question: str) -> dict[str, Any]:
        raise NotImplementedError(
            "Configure CLOUDFLARE_API_TOKEN + endpoint or CLAIRIC_LOCAL_PATH to enable A5 reference."
        )
