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
from src.models.xgrammar_wrapper import (
    ANSWER_JSON_SCHEMA,
    NULLABLE_ANSWER_JSON_SCHEMA,
    XGrammarJSONConstraint,
)

JSON_OBJ_RE = re.compile(r"\{.*?\}", re.DOTALL)


def _format_rag_prompt(
    chunks: list[str],
    question: str,
    tokenizer: Any | None = None,
    allow_null: bool = True,
) -> str:
    if allow_null:
        instruction = (
            "Answer the question strictly using the provided chunks. "
            'Respond ONLY with a valid JSON object matching {"answer": string|null, "evidence_span": string|null}. '
            "Keep answer concise and evidence_span to one verbatim sentence. "
            'If the provided chunks do not contain enough information to answer the question, respond with {"answer": null, "evidence_span": null}.'
        )
    else:
        instruction = (
            "Answer the question strictly using the provided chunks. "
            'Respond ONLY with a valid JSON object matching {"answer": string, "evidence_span": string}. '
            "Keep answer concise and evidence_span to one sentence."
        )
    user_msg = (
        f"{instruction}\n"
        f"Question: {question}\n"
        f"[Chunk 1]: {chunks[0]}\n"
        f"[Chunk 2]: {chunks[1]}\n"
        f"[Chunk 3]: {chunks[2]}"
    )
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
    return f"{user_msg}\nJSON:"


def _parse_json_answer(text: str, allow_null: bool = True) -> tuple[str | None, str | None, bool]:
    candidates = [text.strip()]
    m = JSON_OBJ_RE.search(text)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if not isinstance(obj, dict) or set(obj.keys()) != {"answer", "evidence_span"}:
                continue
            ans, ev = obj["answer"], obj["evidence_span"]
            if allow_null and ans is None and ev is None:
                return None, None, True
            if isinstance(ans, str) and isinstance(ev, str):
                return ans, ev, True
            if allow_null and (ans is None or isinstance(ans, str)) and (ev is None or isinstance(ev, str)):
                return ans, ev, True
        except json.JSONDecodeError:
            continue
    return None, None, False


class A1DebertaBaseline:
    """Fine-tuned DeBERTa-v3 extractive QA scoring all 3 chunks + min-margin [CLS] null score."""

    def __init__(self, ckpt_dir: Path, max_length: int = 384, device: torch.device | None = None) -> None:
        self.device = device if device is not None else detect_device()
        self.tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(ckpt_dir).to(self.device)
        self.model.eval()
        self.max_length = max_length

    @torch.no_grad()
    def _score_chunks(self, chunks: list[str], question: str) -> tuple[float, str, int]:
        """Return (min_null_logit, best_answer, best_chunk_idx) across all chunks."""
        best_span_score = -1e9
        min_null_diff = 1e9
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

            ctx_idxs = [i for i, sid in enumerate(seq_ids) if sid == 1]
            if not ctx_idxs:
                continue
            max_s = max(ctx_idxs, key=lambda i: float(s_logits[i].item()))
            valid_e = [i for i in ctx_idxs if max_s <= i <= min(max_s + 30, ctx_idxs[-1])]
            if not valid_e:
                continue
            max_e = max(valid_e, key=lambda i: float(e_logits[i].item()))
            span_score = float((s_logits[max_s] + e_logits[max_e]).item())

            # A query is unanswerable only when EVERY chunk's [CLS] score beats its best span.
            chunk_null_diff = null_score - span_score
            if chunk_null_diff < min_null_diff:
                min_null_diff = chunk_null_diff

            if span_score > best_span_score:
                best_span_score = span_score
                c_start = offsets[max_s][0]
                c_end = offsets[max_e][1]
                best_answer = chunk[c_start:c_end].strip()
                best_chunk_idx = k

        if min_null_diff == 1e9:
            min_null_diff = 30.0
        return float(min_null_diff), best_answer, best_chunk_idx

    @torch.no_grad()
    def score_null_logit(self, chunks: list[str], question: str) -> float:
        z_null, _, _ = self._score_chunks(chunks, question)
        return z_null

    @torch.no_grad()
    def score_null_logits_batch(self, rows: list[dict[str, Any]], batch_size: int = 16) -> list[float]:
        """Batched scoring of 3 chunks per query returning min-margin [CLS] null logits."""
        if not rows:
            return []
        z_out: list[float] = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            questions = [r["question"] for r in batch for _ in range(3)]
            chunks = [c for r in batch for c in r["chunks"]]
            enc = self.tokenizer(
                questions,
                chunks,
                truncation="only_second",
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in enc.items()}
            out = self.model(**inputs)
            s_all = out.start_logits.float().cpu()
            e_all = out.end_logits.float().cpu()
            for bi in range(len(batch)):
                min_diff = 1e9
                for k in range(3):
                    idx = bi * 3 + k
                    seq_ids = enc.sequence_ids(idx)
                    ctx_idxs = [i for i, sid in enumerate(seq_ids) if sid == 1]
                    if not ctx_idxs:
                        continue
                    s_l, e_l = s_all[idx], e_all[idx]
                    null_score = float((s_l[0] + e_l[0]).item())
                    max_s = max(ctx_idxs, key=lambda i: float(s_l[i].item()))
                    valid_e = [i for i in ctx_idxs if max_s <= i <= min(max_s + 30, ctx_idxs[-1])]
                    if not valid_e:
                        continue
                    max_e = max(valid_e, key=lambda i: float(e_l[i].item()))
                    diff = null_score - float((s_l[max_s] + e_l[max_e]).item())
                    if diff < min_diff:
                        min_diff = diff
                z_out.append(30.0 if min_diff == 1e9 else float(min_diff))
        return z_out

    @torch.no_grad()
    def predict(
        self,
        chunks: list[str],
        question: str,
        tau: float = 0.5,
        temperature: float = 1.0,
        bias: float = 0.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        z_null, best_answer, best_chunk_idx = self._score_chunks(chunks, question)
        raw_p_null = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z_null))))
        p_null = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (z_null + bias) / max(temperature, 1e-4)))))
        is_null_pred = p_null > tau or not best_answer
        answer = None if is_null_pred else best_answer
        evidence = None if is_null_pred else best_answer
        span = ground_evidence_span(chunks, evidence) if evidence else None

        return {
            "answer": answer,
            "evidence_span": evidence,
            "span": span,
            "raw_z_null": z_null,
            "raw_p_null": raw_p_null,
            "p_null": p_null,
            "syntax_valid": True,
            "early_exited": is_null_pred,
            "tokens_generated": 0,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "gold_pred_chunk": best_chunk_idx,
        }

    @torch.no_grad()
    def predict_batch(
        self,
        rows: list[dict[str, Any]],
        tau: float = 0.5,
        temperature: float = 1.0,
        bias: float = 0.0,
        batch_size: int = 16,
    ) -> list[dict[str, Any]]:
        """Batched extractive QA inference over all rows (latency_ms left None for bs=1 profiler)."""
        results: list[dict[str, Any]] = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            questions = [r["question"] for r in batch for _ in range(3)]
            chunks = [c for r in batch for c in r["chunks"]]
            enc = self.tokenizer(
                questions,
                chunks,
                truncation="only_second",
                max_length=self.max_length,
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets_all = enc.pop("offset_mapping").tolist()
            inputs = {k: v.to(self.device) for k, v in enc.items()}
            out = self.model(**inputs)
            s_all = out.start_logits.float().cpu()
            e_all = out.end_logits.float().cpu()

            for bi, row in enumerate(batch):
                best_span_score = -1e9
                min_diff = 1e9
                best_answer = ""
                best_chunk_idx = 0
                for k in range(3):
                    idx = bi * 3 + k
                    seq_ids = enc.sequence_ids(idx)
                    ctx_idxs = [i for i, sid in enumerate(seq_ids) if sid == 1]
                    if not ctx_idxs:
                        continue
                    s_l, e_l = s_all[idx], e_all[idx]
                    null_score = float((s_l[0] + e_l[0]).item())
                    max_s = max(ctx_idxs, key=lambda i: float(s_l[i].item()))
                    valid_e = [i for i in ctx_idxs if max_s <= i <= min(max_s + 30, ctx_idxs[-1])]
                    if not valid_e:
                        continue
                    max_e = max(valid_e, key=lambda i: float(e_l[i].item()))
                    span_score = float((s_l[max_s] + e_l[max_e]).item())
                    diff = null_score - span_score
                    if diff < min_diff:
                        min_diff = diff
                    if span_score > best_span_score:
                        best_span_score = span_score
                        cs, ce = offsets_all[idx][max_s][0], offsets_all[idx][max_e][1]
                        best_answer = row["chunks"][k][cs:ce].strip()
                        best_chunk_idx = k

                z_null = 30.0 if min_diff == 1e9 else float(min_diff)
                raw_p_null = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z_null))))
                p_null = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (z_null + bias) / max(temperature, 1e-4)))))
                is_null_pred = p_null > tau or not best_answer
                ans = None if is_null_pred else best_answer
                ev = None if is_null_pred else best_answer
                results.append(
                    {
                        "answer": ans,
                        "evidence_span": ev,
                        "span": ground_evidence_span(row["chunks"], ev) if ev else None,
                        "raw_z_null": z_null,
                        "raw_p_null": raw_p_null,
                        "p_null": p_null,
                        "syntax_valid": True,
                        "early_exited": is_null_pred,
                        "tokens_generated": 0,
                        "latency_ms": None,
                        "gold_pred_chunk": best_chunk_idx,
                    }
                )
        return results


class QwenBaselineBase:
    """Shared base for A2 (unconstrained), A3 (naive/strict XGrammar), and A3-SFT (nullable LoRA)."""

    def __init__(
        self,
        backbone_name: str,
        use_xgrammar: bool,
        allow_null: bool = True,
        adapter_dir: Path | None = None,
        precision: str = "bf16",
        max_new_tokens: int = 128,
        max_prompt_tokens: int = 640,
        device: torch.device | None = None,
    ) -> None:
        self.device = device if device is not None else detect_device()
        self.dtype = resolve_dtype(precision, self.device)
        tok_src = adapter_dir if (adapter_dir is not None and (adapter_dir / "tokenizer_config.json").exists()) else backbone_name
        self.tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        load_kwargs: dict[str, Any] = {
            "torch_dtype": self.dtype,
            "trust_remote_code": False,
        }
        if self.device.type == "mps":
            load_kwargs["attn_implementation"] = "eager"
        model = AutoModelForCausalLM.from_pretrained(backbone_name, **load_kwargs)
        if adapter_dir is not None:
            from peft import PeftModel

            lora_path = adapter_dir / "lora_adapter" if (adapter_dir / "lora_adapter").exists() else adapter_dir
            model = PeftModel.from_pretrained(model, lora_path, is_trainable=False)
            model = model.merge_and_unload()
        self.model = model.to(self.device)
        self.model.eval()
        self.use_xgrammar = use_xgrammar
        self.allow_null = allow_null
        self.max_new_tokens = max_new_tokens
        self.max_prompt_tokens = max_prompt_tokens
        out_emb = self.model.get_output_embeddings()
        self.vocab_size = int(out_emb.weight.shape[0]) if out_emb is not None else len(self.tokenizer)
        schema = NULLABLE_ANSWER_JSON_SCHEMA if allow_null else ANSWER_JSON_SCHEMA
        self._xgr: XGrammarJSONConstraint | None = (
            XGrammarJSONConstraint(self.tokenizer, vocab_size=self.vocab_size, schema=schema)
            if use_xgrammar
            else None
        )

    @torch.no_grad()
    def predict(self, chunks: list[str], question: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        prompt = _format_rag_prompt(chunks, question, tokenizer=self.tokenizer, allow_null=self.allow_null)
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
            bitmask = self._xgr.allocate_reusable_bitmask(1)
            out = self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
            past_kv = out.past_key_values
            next_logits = out.logits[:, -1, :]
            cur_len = int(input_ids.shape[1])
            eos_id = self.tokenizer.eos_token_id
            step_ids = torch.empty((1, 1), dtype=torch.long, device=self.device)
            new_ids = []

            for _ in range(self.max_new_tokens):
                if matcher.is_terminated():
                    break
                masked = self._xgr.mask_logits_fast(matcher, next_logits.float(), bitmask)
                next_tok = int(torch.argmax(masked, dim=-1).item())
                if not matcher.accept_token(next_tok):
                    raise RuntimeError(f"XGrammar rejected argmax token {next_tok}.")
                new_ids.append(next_tok)
                if eos_id is not None and next_tok == int(eos_id):
                    break
                if matcher.is_terminated():
                    break
                cur_len += 1
                step_ids[0, 0] = next_tok
                step_out = self.model(
                    input_ids=step_ids,
                    attention_mask=torch.ones((1, cur_len), dtype=torch.long, device=self.device),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = step_out.past_key_values
                next_logits = step_out.logits[:, -1, :]

        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        answer, evidence_span, syntax_valid = _parse_json_answer(raw_text, allow_null=self.allow_null)
        span = ground_evidence_span(chunks, evidence_span) if (syntax_valid and evidence_span) else None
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

    @torch.no_grad()
    def predict_batch(
        self,
        rows: list[dict[str, Any]],
        batch_size: int = 16,
        max_new_tokens: int | None = None,
    ) -> list[dict[str, Any]]:
        """Batched left-padded inference for A2, A3, and A3-SFT (latency_ms=None; profiled separately at bs=1)."""
        n = len(rows)
        if n == 0:
            return []
        cap = int(max_new_tokens if max_new_tokens is not None else self.max_new_tokens)
        pad_id = int(self.tokenizer.pad_token_id)
        eos_id = self.tokenizer.eos_token_id
        tokenized = [
            self.tokenizer.encode(
                _format_rag_prompt(r["chunks"], r["question"], tokenizer=self.tokenizer, allow_null=self.allow_null),
                add_special_tokens=False,
            )[: self.max_prompt_tokens]
            for r in rows
        ]
        order = sorted(range(n), key=lambda i: len(tokenized[i]), reverse=True)
        out_recs: list[dict[str, Any] | None] = [None] * n

        for start in range(0, n, batch_size):
            idxs = order[start : start + batch_size]
            bsz = len(idxs)
            max_len = max(len(tokenized[i]) for i in idxs)
            input_ids, attn_mask = [], []
            for i in idxs:
                ids = tokenized[i]
                pad_len = max_len - len(ids)
                input_ids.append([pad_id] * pad_len + ids)
                attn_mask.append([0] * pad_len + [1] * len(ids))
            in_t = torch.tensor(input_ids, dtype=torch.long, device=self.device)
            mask_t = torch.tensor(attn_mask, dtype=torch.long, device=self.device)

            if not self.use_xgrammar:
                gen = self.model.generate(
                    input_ids=in_t,
                    attention_mask=mask_t,
                    max_new_tokens=cap,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
                gen_seqs = gen[:, in_t.shape[1] :].cpu().tolist()
                batch_ids: list[list[int]] = []
                for seq in gen_seqs:
                    trimmed = []
                    for tok in seq:
                        trimmed.append(int(tok))
                        if eos_id is not None and int(tok) == int(eos_id):
                            break
                    batch_ids.append(trimmed)
            else:
                assert self._xgr is not None
                pos_t = (mask_t.cumsum(dim=-1) - 1).clamp_min(0)
                prefill = self.model(input_ids=in_t, attention_mask=mask_t, position_ids=pos_t, use_cache=True)
                past_kv = prefill.past_key_values
                next_logits = prefill.logits[:, -1, :]
                matchers = [self._xgr.new_matcher() for _ in range(bsz)]
                bitmask = self._xgr.allocate_reusable_bitmask(bsz)
                active = [True] * bsz
                batch_ids = [[] for _ in range(bsz)]
                cur_mask = mask_t

                for _ in range(cap):
                    if not any(active):
                        break
                    self._xgr.xgr.reset_token_bitmask(bitmask)
                    for j in range(bsz):
                        if active[j] and not matchers[j].is_terminated():
                            matchers[j].fill_next_token_bitmask(bitmask, j)
                    masked = self._xgr.apply_bitmask(next_logits.float(), bitmask)
                    for j in range(bsz):
                        if not active[j]:
                            masked[j].fill_(-1e9)
                            masked[j, pad_id] = 0.0
                    next_tok_t = torch.argmax(masked, dim=-1)
                    tok_cpu = next_tok_t.cpu().tolist()
                    for j in range(bsz):
                        if not active[j]:
                            continue
                        tok = int(tok_cpu[j])
                        if not matchers[j].accept_token(tok):
                            raise RuntimeError(f"Batched XGrammar rejected token {tok} at batch index {j}.")
                        batch_ids[j].append(tok)
                        if (eos_id is not None and tok == int(eos_id)) or matchers[j].is_terminated():
                            active[j] = False
                    if not any(active):
                        break
                    cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=self.device)], dim=-1)
                    step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp_min(0)
                    step_out = self.model(
                        input_ids=next_tok_t.unsqueeze(1),
                        attention_mask=cur_mask,
                        position_ids=step_pos,
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                    past_kv = step_out.past_key_values
                    next_logits = step_out.logits[:, -1, :]

            for j, orig_idx in enumerate(idxs):
                raw_text = self.tokenizer.decode(batch_ids[j], skip_special_tokens=True).strip()
                ans, ev, valid = _parse_json_answer(raw_text, allow_null=self.allow_null)
                span = ground_evidence_span(rows[orig_idx]["chunks"], ev) if (valid and ev) else None
                out_recs[orig_idx] = {
                    "answer": ans,
                    "evidence_span": ev,
                    "span": span,
                    "p_null": None,
                    "syntax_valid": valid,
                    "early_exited": False,
                    "tokens_generated": len(batch_ids[j]),
                    "latency_ms": None,
                    "raw_output": raw_text,
                }
        return [x for x in out_recs if x is not None]


class A2QwenUnconstrained(QwenBaselineBase):
    def __init__(self, backbone_name: str, **kwargs: Any) -> None:
        super().__init__(backbone_name, use_xgrammar=False, allow_null=True, **kwargs)


class A3QwenXGrammarNaive(QwenBaselineBase):
    def __init__(self, backbone_name: str, **kwargs: Any) -> None:
        super().__init__(backbone_name, use_xgrammar=True, allow_null=True, **kwargs)


class A3QwenXGrammarStrict(QwenBaselineBase):
    """Diagnostic non-nullable CFG baseline demonstrating Forced Hallucination when null is disallowed."""

    def __init__(self, backbone_name: str, **kwargs: Any) -> None:
        super().__init__(backbone_name, use_xgrammar=True, allow_null=False, **kwargs)


class A3QwenSFTNullable(QwenBaselineBase):
    """Fair SFT baseline: identical LoRA trained on same dataset with nullable JSON targets + CFG."""

    def __init__(self, backbone_name: str, adapter_dir: Path, **kwargs: Any) -> None:
        super().__init__(backbone_name, use_xgrammar=True, allow_null=True, adapter_dir=adapter_dir, **kwargs)


class A5ClairicReference:
    """Optional Cloudflare Clairic reference adapter (skipped gracefully when unconfigured)."""

    @staticmethod
    def is_available() -> bool:
        return bool(os.environ.get("CLOUDFLARE_API_TOKEN") or os.environ.get("CLAIRIC_LOCAL_PATH"))

    def predict(self, chunks: list[str], question: str) -> dict[str, Any]:
        raise NotImplementedError(
            "Configure CLOUDFLARE_API_TOKEN + endpoint or CLAIRIC_LOCAL_PATH to enable A5 reference."
        )
