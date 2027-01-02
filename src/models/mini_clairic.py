"""Mini-Clairic: Null-Gated System-One Reader (Qwen2.5 LoRA + HL-Gauss + Early-Exit + XGrammar)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models.hl_gauss import HLGaussHead, MSERegressionHead
from src.models.xgrammar_wrapper import XGrammarJSONConstraint

SPECIAL_TOKENS = ["[CHUNK_1_END]", "[CHUNK_2_END]", "[CHUNK_3_END]", "<ABS_GATE>"]
SCHEMA_TEXT = '{"answer": "string", "evidence_span": "string"}'


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(precision: str, device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        if precision == "bf16" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if precision in ("bf16", "fp16"):
            return torch.float16
        return torch.float32
    # Apple Silicon MPS & CPU stay in fp32 for numerically stable multi-task LoRA gradients.
    return torch.float32


def truncate_text_by_tokens(tokenizer: Any, text: str, max_tokens: int) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)


def build_prompt_ids(
    tokenizer: Any,
    chunks: list[str],
    question: str,
    max_prompt_tokens: int = 896,
) -> tuple[list[int], list[int], int]:
    """Tokenize prompt guaranteeing all 3 [CHUNK_k_END] tokens and <ABS_GATE> are preserved."""
    assert len(chunks) == 3, f"Expected 3 chunks, got {len(chunks)}"
    q_ids = tokenizer.encode(question, add_special_tokens=False)[:96]
    q_text = tokenizer.decode(q_ids, skip_special_tokens=True)

    # Reserve budget for fixed template headers, question, schema, and special tokens.
    reserved = len(q_ids) + 80
    per_chunk_budget = max(32, (max_prompt_tokens - reserved) // 3)
    trunc_chunks = [truncate_text_by_tokens(tokenizer, c, per_chunk_budget) for c in chunks]

    prompt_text = (
        f"[QUESTION]: {q_text}\n"
        "[CONTEXT]\n"
        f"[Chunk 1]: {trunc_chunks[0]} [CHUNK_1_END]\n"
        f"[Chunk 2]: {trunc_chunks[1]} [CHUNK_2_END]\n"
        f"[Chunk 3]: {trunc_chunks[2]} [CHUNK_3_END]\n"
        f"[SCHEMA]: {SCHEMA_TEXT}\n"
        "<ABS_GATE>"
    )
    input_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    chunk_end_ids = [tokenizer.convert_tokens_to_ids(t) for t in SPECIAL_TOKENS[:3]]
    gate_id = tokenizer.convert_tokens_to_ids("<ABS_GATE>")

    chunk_positions = []
    for tid in chunk_end_ids:
        matches = [i for i, x in enumerate(input_ids) if x == tid]
        if not matches:
            raise RuntimeError(f"Special token id {tid} missing from tokenized prompt.")
        chunk_positions.append(matches[-1])

    gate_matches = [i for i, x in enumerate(input_ids) if x == gate_id]
    if not gate_matches:
        raise RuntimeError(f"<ABS_GATE> token id {gate_id} missing from tokenized prompt.")
    gate_pos = gate_matches[-1]
    return input_ids, chunk_positions, gate_pos


def build_target_text(answer: str, evidence_span: str, eos_token: str) -> str:
    return json.dumps({"answer": answer, "evidence_span": evidence_span}, ensure_ascii=False) + eos_token


def ground_evidence_span(chunks: list[str], evidence_span: str | None) -> dict[str, Any] | None:
    """Locate exact evidence_span in input chunks; return span dict if uniquely matched."""
    if not evidence_span:
        return None
    matches: list[dict[str, Any]] = []
    for k, chunk in enumerate(chunks):
        start = chunk.find(evidence_span)
        if start != -1:
            second = chunk.find(evidence_span, start + 1)
            if second != -1:
                return None  # Ambiguous duplicate inside same chunk.
            matches.append({"chunk_idx": k, "char_start": start, "char_end": start + len(evidence_span)})
    return matches[0] if len(matches) == 1 else None


def _get_last_hidden_state(outputs: Any) -> torch.Tensor:
    if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
        return outputs.hidden_states[-1]
    raise RuntimeError("Backbone forward output missing hidden_states (pass output_hidden_states=True).")


def _register_special_token_forward_hook(model: nn.Module, orig_vocab_size: int, delta: nn.Parameter) -> Any:
    """Add trainable 4-row delta to newly appended special tokens without tracking full embed table."""
    emb = model.get_input_embeddings()
    if emb is None or not hasattr(emb, "weight"):
        return None
    emb.weight.requires_grad_(False)

    def _fwd_hook(_module: nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        if not args:
            return output
        input_ids = args[0]
        if not isinstance(input_ids, torch.Tensor):
            return output
        mask = input_ids >= orig_vocab_size
        if not mask.any():
            return output
        idx = (input_ids[mask] - orig_vocab_size).clamp(0, delta.shape[0] - 1)
        out = output.clone()
        out[mask] = out[mask] + delta.to(device=output.device, dtype=output.dtype)[idx]
        return out

    return emb.register_forward_hook(_fwd_hook)


def _get_trunk_and_lm_head(backbone: nn.Module) -> tuple[nn.Module | None, nn.Module | None]:
    """Return underlying transformer trunk and lm_head (preserving in-place LoRA & delta hooks)."""
    base = backbone.get_base_model() if isinstance(backbone, PeftModel) else backbone
    trunk = getattr(base, "model", None)
    lm_head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
    return trunk, lm_head


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _parse_json_pair(raw_output: str) -> tuple[str | None, str | None, bool]:
    try:
        parsed = json.loads(raw_output)
        if (
            isinstance(parsed, dict)
            and set(parsed.keys()) == {"answer", "evidence_span"}
            and isinstance(parsed["answer"], str)
            and isinstance(parsed["evidence_span"], str)
        ):
            return parsed["answer"], parsed["evidence_span"], True
    except json.JSONDecodeError:
        pass
    return None, None, False


def _sync_tied_lm_head(model: nn.Module) -> None:
    """Keep tied lm_head consistent with resized input embeddings."""
    if hasattr(model, "tie_weights"):
        model.tie_weights()


class MiniClairic(nn.Module):
    """Qwen2.5 LoRA backbone + <ABS_GATE> Early-Exit head + HL-Gauss (or MSE) chunk head."""

    def __init__(
        self,
        backbone: nn.Module,
        tokenizer: Any,
        config: dict[str, Any],
        orig_vocab_size: int,
        use_mse_head: bool = False,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.config = config
        self.orig_vocab_size = int(orig_vocab_size)
        self.use_mse_head = bool(use_mse_head)
        self.device = device if device is not None else detect_device()

        hidden_size = int(backbone.config.hidden_size)
        mid = max(hidden_size // 4, 32)
        self.null_head = nn.Sequential(
            nn.Linear(hidden_size, mid),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(mid, 1),
        )
        if self.use_mse_head:
            self.chunk_head: nn.Module = MSERegressionHead(
                hidden_size=hidden_size,
                v_min=float(config.get("v_min", 0.0)),
                v_max=float(config.get("v_max", 5.0)),
            )
        else:
            self.chunk_head = HLGaussHead(
                hidden_size=hidden_size,
                num_bins=int(config.get("num_bins", 50)),
                v_min=float(config.get("v_min", 0.0)),
                v_max=float(config.get("v_max", 5.0)),
                sigma_ratio=float(config.get("sigma_ratio", 0.75)),
            )

        self.null_head.to(device=self.device, dtype=torch.float32)
        self.chunk_head.to(device=self.device, dtype=torch.float32)

        num_special = max(len(tokenizer) - self.orig_vocab_size, len(SPECIAL_TOKENS))
        self.special_token_delta = nn.Parameter(
            torch.zeros(num_special, hidden_size, device=self.device, dtype=torch.float32)
        )
        self._delta_hook_handle = _register_special_token_forward_hook(
            self.backbone, self.orig_vocab_size, self.special_token_delta
        )
        self._merged_for_inference = False

        out_emb = self.backbone.get_output_embeddings()
        self.vocab_size = int(out_emb.weight.shape[0]) if out_emb is not None else len(tokenizer)
        self._xgrammar: XGrammarJSONConstraint | None = None

    def count_trainable_parameters(self) -> dict[str, int]:
        lora = sum(p.numel() for n, p in self.backbone.named_parameters() if p.requires_grad)
        null_h = sum(p.numel() for p in self.null_head.parameters())
        chunk_h = sum(p.numel() for p in self.chunk_head.parameters())
        delta = self.special_token_delta.numel()
        return {
            "lora": lora,
            "null_head": null_h,
            "chunk_head": chunk_h,
            "special_token_delta": delta,
            "total": lora + null_h + chunk_h + delta,
        }

    @staticmethod
    def estimate_architecture_params(
        num_hidden_layers: int,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int | None = None,
        lora_r: int = 16,
        num_bins: int = 50,
        num_special: int = 4,
    ) -> dict[str, int]:
        """Exact closed-form trainable parameter count for 7-projection LoRA + heads + delta."""
        hd = head_dim if head_dim is not None else (hidden_size // num_attention_heads)
        q_out = num_attention_heads * hd
        kv_out = num_key_value_heads * hd
        lora_per_layer = lora_r * (
            (hidden_size + q_out)      # q_proj
            + (hidden_size + kv_out)   # k_proj
            + (hidden_size + kv_out)   # v_proj
            + (q_out + hidden_size)    # o_proj
            + (hidden_size + intermediate_size)  # gate_proj
            + (hidden_size + intermediate_size)  # up_proj
            + (intermediate_size + hidden_size)  # down_proj
        )
        lora_total = num_hidden_layers * lora_per_layer
        mid_null = max(hidden_size // 4, 32)
        null_h = (hidden_size * mid_null + mid_null) + (mid_null * 1 + 1)
        mid_chunk = max(hidden_size // 4, 32)
        # Linear(d, mid) + LayerNorm(mid) (weight + bias) + Linear(mid, num_bins)
        chunk_h = (hidden_size * mid_chunk + mid_chunk) + (2 * mid_chunk) + (mid_chunk * num_bins + num_bins)
        delta = num_special * hidden_size
        return {
            "lora": lora_total,
            "null_head": null_h,
            "chunk_head": chunk_h,
            "special_token_delta": delta,
            "total": lora_total + null_h + chunk_h + delta,
        }

    def prepare_for_inference(self) -> "MiniClairic":
        """Merge LoRA weights for fast inference while preserving tied lm_head & special-token delta hook."""
        if self._merged_for_inference:
            return self
        if isinstance(self.backbone, PeftModel):
            # Remove hook before merge_and_unload() strips PeftModel wrapper, then re-attach to base embed_tokens.
            if self._delta_hook_handle is not None:
                self._delta_hook_handle.remove()
                self._delta_hook_handle = None
            self.backbone = self.backbone.merge_and_unload()
            self._delta_hook_handle = _register_special_token_forward_hook(
                self.backbone, self.orig_vocab_size, self.special_token_delta
            )
        if hasattr(self.backbone.config, "use_cache"):
            self.backbone.config.use_cache = True
        self.eval()
        self._merged_for_inference = True
        return self

    @classmethod
    def from_pretrained(
        cls,
        backbone_name: str,
        model_cfg: dict[str, Any],
        precision: str = "bf16",
        use_mse_head: bool = False,
        gradient_checkpointing: bool = True,
        device: torch.device | None = None,
    ) -> "MiniClairic":
        dev = device if device is not None else detect_device()
        dtype = resolve_dtype(precision, dev)

        tokenizer = AutoTokenizer.from_pretrained(backbone_name, trust_remote_code=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        orig_vocab_size = len(tokenizer)

        tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "trust_remote_code": False,
        }
        # Avoid torch 2.6 MPS SDPA GQA Metal graph crash (14 query heads vs 2 kv heads).
        if dev.type == "mps":
            load_kwargs["attn_implementation"] = "eager"
        backbone = AutoModelForCausalLM.from_pretrained(backbone_name, **load_kwargs)
        backbone.resize_token_embeddings(len(tokenizer))
        _sync_tied_lm_head(backbone)

        if gradient_checkpointing and hasattr(backbone, "gradient_checkpointing_enable"):
            backbone.gradient_checkpointing_enable()
            if hasattr(backbone.config, "use_cache"):
                backbone.config.use_cache = False

        lora_cfg = LoraConfig(
            r=int(model_cfg.get("lora_r", 16)),
            lora_alpha=int(model_cfg.get("lora_alpha", 32)),
            lora_dropout=float(model_cfg.get("lora_dropout", 0.05)),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        backbone = get_peft_model(backbone, lora_cfg)
        if gradient_checkpointing and hasattr(backbone, "enable_input_require_grads"):
            backbone.enable_input_require_grads()
        backbone.to(dev)

        meta = {
            "backbone_name": backbone_name,
            "num_bins": int(model_cfg.get("num_bins", 50)),
            "v_min": float(model_cfg.get("v_min", 0.0)),
            "v_max": float(model_cfg.get("v_max", 5.0)),
            "sigma_ratio": float(model_cfg.get("sigma_ratio", 0.75)),
            "max_length": int(model_cfg.get("max_length", 768)),
            "max_new_tokens": int(model_cfg.get("max_new_tokens", 128)),
            "use_mse_head": use_mse_head,
            "orig_vocab_size": orig_vocab_size,
            "precision": precision,
        }
        return cls(backbone, tokenizer, meta, orig_vocab_size, use_mse_head=use_mse_head, device=dev)

    def get_xgrammar(self) -> XGrammarJSONConstraint:
        if self._xgrammar is None:
            self._xgrammar = XGrammarJSONConstraint(self.tokenizer, vocab_size=self.vocab_size)
        return self._xgrammar

    def _compute_heads(
        self,
        hidden_states: torch.Tensor,
        chunk_end_positions: torch.Tensor,
        gate_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
        h_gate = hidden_states[batch_idx, gate_positions].float()
        z_null = self.null_head(h_gate).squeeze(-1)  # (B,)

        h_chunks = hidden_states[batch_idx.unsqueeze(1), chunk_end_positions].float()  # (B, 3, d)
        chunk_out = self.chunk_head(h_chunks)  # (B, 3, num_bins) or (B, 3)
        return z_null, chunk_out

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        is_null: torch.Tensor,
        chunk_scores: torch.Tensor,
        chunk_end_positions: torch.Tensor,
        gate_positions: torch.Tensor,
        lambda_null: float = 1.0,
        lambda_hl: float = 0.5,
        use_sliced_lm_head: bool = True,
    ) -> dict[str, torch.Tensor]:
        # Enforce strict -100 LM loss masking for is_null == 1 samples inside forward as well.
        masked_labels = labels.clone()
        null_mask = is_null.bool()
        if null_mask.any():
            masked_labels[null_mask] = -100

        trunk, lm_head = _get_trunk_and_lm_head(self.backbone)
        if use_sliced_lm_head and trunk is not None and lm_head is not None:
            # Call trunk directly (avoids storing all layer hidden states) and project lm_head ONLY on supervised tokens.
            trunk_out = trunk(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            hidden_states = trunk_out.last_hidden_state
            shift_hidden = hidden_states[..., :-1, :]
            shift_labels = masked_labels[..., 1:]
            valid_mask = shift_labels != -100
            if valid_mask.any():
                valid_logits = lm_head(shift_hidden[valid_mask])
                loss_lm = F.cross_entropy(valid_logits.float(), shift_labels[valid_mask])
            else:
                loss_lm = 0.0 * hidden_states[:, :1, :1].float().sum()
        else:
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            logits = outputs.logits
            hidden_states = _get_last_hidden_state(outputs)
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = masked_labels[..., 1:].contiguous()
            valid_mask = shift_labels != -100
            if valid_mask.any():
                loss_lm = F.cross_entropy(shift_logits[valid_mask].float(), shift_labels[valid_mask])
            else:
                loss_lm = 0.0 * shift_logits[:, :1, :1].float().sum()

        z_null, chunk_out = self._compute_heads(hidden_states, chunk_end_positions, gate_positions)
        loss_null = F.binary_cross_entropy_with_logits(
            z_null, is_null.to(device=z_null.device, dtype=torch.float32)
        )
        loss_hl = self.chunk_head.compute_loss(chunk_out, chunk_scores)
        total = loss_lm + float(lambda_null) * loss_null + float(lambda_hl) * loss_hl

        return {
            "loss": total,
            "loss_lm": loss_lm,
            "loss_null": loss_null,
            "loss_hl": loss_hl,
            "z_null": z_null,
            "chunk_out": chunk_out,
        }

    def _prefill_once(
        self, chunks: list[str], question: str
    ) -> tuple[Any, float, float, list[dict[str, Any]], int, float]:
        max_prompt = max(256, int(self.config.get("max_length", 768)) - int(self.config.get("max_new_tokens", 128)))
        prompt_ids, chunk_pos, gate_pos = build_prompt_ids(self.tokenizer, chunks, question, max_prompt)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        attn_mask = torch.ones_like(input_ids)

        t0 = time.perf_counter()
        if hasattr(self.backbone.config, "use_cache"):
            self.backbone.config.use_cache = True
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attn_mask,
            use_cache=True,
            output_hidden_states=True,
        )
        hidden = _get_last_hidden_state(out)
        c_pos_t = torch.tensor([chunk_pos], dtype=torch.long, device=self.device)
        g_pos_t = torch.tensor([gate_pos], dtype=torch.long, device=self.device)
        z_null_t, chunk_out_t = self._compute_heads(hidden, c_pos_t, g_pos_t)

        stats = self.chunk_head.predict_distribution(chunk_out_t[0])
        grades: list[dict[str, Any]] = []
        for k in range(3):
            grades.append(
                {
                    "expected": float(stats["expected"][k].item()),
                    "q10": float(stats["q10"][k].item()),
                    "median": float(stats["median"][k].item()),
                    "q90": float(stats["q90"][k].item()),
                    "pmf": stats["pmf"][k].cpu().tolist() if stats["pmf"] is not None else None,
                }
            )
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        return out, float(z_null_t[0].item()), prefill_ms, grades, len(prompt_ids), prefill_ms

    @torch.no_grad()
    def score_null_logit(self, chunks: list[str], question: str) -> float:
        """Single-prefill helper returning raw z_null for validation calibration."""
        self.eval()
        _, z_null, _, _, _, _ = self._prefill_once(chunks, question)
        return z_null

    @torch.no_grad()
    def score_null_logits_batch(self, rows: list[dict[str, Any]], batch_size: int = 16) -> list[float]:
        """Batched left-padded trunk prefill returning raw z_null logits in original row order."""
        self.eval()
        if not rows:
            return []
        max_prompt = max(256, int(self.config.get("max_length", 768)) - int(self.config.get("max_new_tokens", 128)))
        pad_id = int(self.tokenizer.pad_token_id)
        tokenized = [
            build_prompt_ids(self.tokenizer, r["chunks"], r["question"], max_prompt)
            for r in rows
        ]
        order = sorted(range(len(rows)), key=lambda i: len(tokenized[i][0]), reverse=True)
        out_logits = [0.0] * len(rows)
        trunk, _ = _get_trunk_and_lm_head(self.backbone)

        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            max_len = max(len(tokenized[i][0]) for i in idxs)
            input_ids, attn_mask, g_pos = [], [], []
            for i in idxs:
                p_ids, _, gp = tokenized[i]
                pad_len = max_len - len(p_ids)
                input_ids.append([pad_id] * pad_len + p_ids)
                attn_mask.append([0] * pad_len + [1] * len(p_ids))
                g_pos.append(gp + pad_len)
            in_t = torch.tensor(input_ids, dtype=torch.long, device=self.device)
            mask_t = torch.tensor(attn_mask, dtype=torch.long, device=self.device)
            pos_t = (mask_t.cumsum(dim=-1) - 1).clamp_min(0)

            if trunk is not None:
                hidden = trunk(input_ids=in_t, attention_mask=mask_t, position_ids=pos_t, use_cache=False).last_hidden_state
            else:
                hidden = _get_last_hidden_state(
                    self.backbone(input_ids=in_t, attention_mask=mask_t, position_ids=pos_t, use_cache=False, output_hidden_states=True)
                )
            b_idx = torch.arange(len(idxs), device=self.device)
            g_pos_t = torch.tensor(g_pos, dtype=torch.long, device=self.device)
            z_null_t = self.null_head(hidden[b_idx, g_pos_t].float()).squeeze(-1)
            for i, z in zip(idxs, z_null_t.cpu().tolist()):
                out_logits[i] = float(z)
        return out_logits

    @torch.no_grad()
    def predict(
        self,
        chunks: list[str],
        question: str,
        tau: float = 0.5,
        temperature: float = 1.0,
        bias: float = 0.0,
        max_new_tokens: int | None = None,
        disable_early_exit: bool = False,
    ) -> dict[str, Any]:
        """Single-prefill System-One inference with Early-Exit & shared KV-cache XGrammar decode."""
        self.eval()
        t_start = time.perf_counter()
        if max_new_tokens is None:
            max_new_tokens = int(self.config.get("max_new_tokens", 128))

        prefill_out, z_null, prefill_ms, chunk_grades, prompt_len, _ = self._prefill_once(chunks, question)
        raw_p_null = _sigmoid(z_null)
        p_null = _sigmoid((z_null + bias) / max(temperature, 1e-4))

        if not disable_early_exit and p_null > tau:
            latency_ms = (time.perf_counter() - t_start) * 1000.0
            return {
                "answer": None,
                "evidence_span": None,
                "span": None,
                "raw_z_null": z_null,
                "raw_p_null": raw_p_null,
                "p_null": p_null,
                "confidence": None,
                "chunk_grades": chunk_grades,
                "early_exited": True,
                "syntax_valid": True,
                "tokens_generated": 0,
                "prefill_ms": prefill_ms,
                "latency_ms": latency_ms,
                "full_latency_ms": None,
                "raw_output": "",
            }

        # Reuse prefill past_key_values & final logits in manual XGrammar-masked greedy decode.
        xgr_constraint = self.get_xgrammar()
        matcher = xgr_constraint.new_matcher()
        bitmask = xgr_constraint.allocate_reusable_bitmask(1)
        past_kv = prefill_out.past_key_values
        next_logits = prefill_out.logits[:, -1, :]
        eos_id = self.tokenizer.eos_token_id
        generated_ids: list[int] = []
        log_prob_sum_t = torch.zeros((), dtype=torch.float32, device=self.device)
        step_ids = torch.empty((1, 1), dtype=torch.long, device=self.device)
        cur_len = prompt_len

        for _ in range(max_new_tokens):
            if matcher.is_terminated():
                break
            masked = xgr_constraint.mask_logits_fast(matcher, next_logits.float(), bitmask)
            next_tok_t = torch.argmax(masked, dim=-1)
            next_tok = int(next_tok_t.item())
            tok_logit = masked[0, next_tok_t[0]]
            lse = torch.logsumexp(masked[0], dim=-1)
            lp_t = tok_logit - lse
            log_prob_sum_t = log_prob_sum_t + torch.where(torch.isfinite(lp_t), lp_t, torch.zeros_like(lp_t))

            if not matcher.accept_token(next_tok):
                raise RuntimeError(f"XGrammar rejected argmax token {next_tok} during constrained decode.")
            generated_ids.append(next_tok)
            if eos_id is not None and next_tok == int(eos_id):
                break
            if matcher.is_terminated():
                break

            cur_len += 1
            step_ids[0, 0] = next_tok
            step_mask = torch.ones((1, cur_len), dtype=torch.long, device=self.device)
            step_out = self.backbone(
                input_ids=step_ids,
                attention_mask=step_mask,
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = step_out.past_key_values
            next_logits = step_out.logits[:, -1, :]

        log_prob_sum = float(log_prob_sum_t.item())

        raw_output = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        answer, evidence_span, syntax_valid = _parse_json_pair(raw_output)

        # For ablation A4b (no early-exit), decode runs unconditionally and gate post-filters here.
        if disable_early_exit and p_null > tau:
            answer = None
            evidence_span = None
            span = None
        else:
            span = ground_evidence_span(chunks, evidence_span)

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        conf = float(math.exp(max(log_prob_sum, -100.0))) if generated_ids else None
        return {
            "answer": answer,
            "evidence_span": evidence_span,
            "span": span,
            "raw_z_null": z_null,
            "raw_p_null": raw_p_null,
            "p_null": p_null,
            "confidence": conf,
            "chunk_grades": chunk_grades,
            "early_exited": False,
            "syntax_valid": syntax_valid,
            "tokens_generated": len(generated_ids),
            "prefill_ms": prefill_ms,
            "latency_ms": latency_ms,
            "full_latency_ms": latency_ms,
            "raw_output": raw_output,
        }

    @torch.no_grad()
    def predict_batch_all_variants(
        self,
        rows: list[dict[str, Any]],
        temperature: float = 1.0,
        tau: float = 0.5,
        bias: float = 0.0,
        max_new_tokens: int | None = None,
        batch_size: int = 16,
    ) -> dict[str, list[dict[str, Any]]]:
        """Run batched left-padded greedy XGrammar ONCE and derive A4, A4a, and A4b identically."""
        self.eval()
        n = len(rows)
        if n == 0:
            return {"A4_mini_clairic": [], "A4a_no_temp_scaling": [], "A4b_no_early_exit": []}
        if max_new_tokens is None:
            max_new_tokens = int(self.config.get("max_new_tokens", 128))
        max_prompt = max(256, int(self.config.get("max_length", 768)) - int(self.config.get("max_new_tokens", 128)))
        pad_id = int(self.tokenizer.pad_token_id)
        eos_id = self.tokenizer.eos_token_id
        xgr_constraint = self.get_xgrammar()
        if hasattr(self.backbone.config, "use_cache"):
            self.backbone.config.use_cache = True

        tokenized = [
            build_prompt_ids(self.tokenizer, r["chunks"], r["question"], max_prompt)
            for r in rows
        ]
        order = sorted(range(n), key=lambda i: len(tokenized[i][0]), reverse=True)

        a4_out: list[dict[str, Any] | None] = [None] * n
        a4a_out: list[dict[str, Any] | None] = [None] * n
        a4b_out: list[dict[str, Any] | None] = [None] * n

        for start in range(0, n, batch_size):
            idxs = order[start : start + batch_size]
            bsz = len(idxs)
            max_len = max(len(tokenized[i][0]) for i in idxs)
            input_ids, attn_mask, c_pos, g_pos = [], [], [], []
            for i in idxs:
                p_ids, cp, gp = tokenized[i]
                pad_len = max_len - len(p_ids)
                input_ids.append([pad_id] * pad_len + p_ids)
                attn_mask.append([0] * pad_len + [1] * len(p_ids))
                c_pos.append([p + pad_len for p in cp])
                g_pos.append(gp + pad_len)

            in_t = torch.tensor(input_ids, dtype=torch.long, device=self.device)
            mask_t = torch.tensor(attn_mask, dtype=torch.long, device=self.device)
            pos_t = (mask_t.cumsum(dim=-1) - 1).clamp_min(0)
            c_pos_t = torch.tensor(c_pos, dtype=torch.long, device=self.device)
            g_pos_t = torch.tensor(g_pos, dtype=torch.long, device=self.device)

            prefill_out = self.backbone(
                input_ids=in_t,
                attention_mask=mask_t,
                position_ids=pos_t,
                use_cache=True,
                output_hidden_states=True,
            )
            hidden = _get_last_hidden_state(prefill_out)
            z_null_t, chunk_out_t = self._compute_heads(hidden, c_pos_t, g_pos_t)
            z_null_list = z_null_t.cpu().tolist()
            stats = self.chunk_head.predict_distribution(chunk_out_t)
            exp_cpu = stats["expected"].cpu().tolist()
            q10_cpu = stats["q10"].cpu().tolist()
            med_cpu = stats["median"].cpu().tolist()
            q90_cpu = stats["q90"].cpu().tolist()
            pmf_cpu = stats["pmf"].cpu().tolist() if stats["pmf"] is not None else None

            matchers = [xgr_constraint.new_matcher() for _ in range(bsz)]
            bitmask = xgr_constraint.allocate_reusable_bitmask(bsz)
            active = [True] * bsz
            gen_ids: list[list[int]] = [[] for _ in range(bsz)]
            lp_sums = torch.zeros(bsz, dtype=torch.float32, device=self.device)
            past_kv = prefill_out.past_key_values
            next_logits = prefill_out.logits[:, -1, :]
            b_arange = torch.arange(bsz, device=self.device)
            cur_mask = mask_t

            for _ in range(max_new_tokens):
                if not any(active):
                    break
                xgr_constraint.xgr.reset_token_bitmask(bitmask)
                for j in range(bsz):
                    if active[j] and not matchers[j].is_terminated():
                        matchers[j].fill_next_token_bitmask(bitmask, j)
                masked = xgr_constraint.apply_bitmask(next_logits.float(), bitmask)
                for j in range(bsz):
                    if not active[j]:
                        masked[j].fill_(-1e9)
                        masked[j, pad_id] = 0.0
                next_tok_t = torch.argmax(masked, dim=-1)
                tok_logits = masked[b_arange, next_tok_t]
                lse = torch.logsumexp(masked, dim=-1)
                lp_t = tok_logits - lse
                lp_t = torch.where(torch.isfinite(lp_t), lp_t, torch.zeros_like(lp_t))
                tok_cpu = next_tok_t.cpu().tolist()

                for j in range(bsz):
                    if not active[j]:
                        continue
                    tok = int(tok_cpu[j])
                    lp_sums[j] = lp_sums[j] + lp_t[j]
                    if not matchers[j].accept_token(tok):
                        raise RuntimeError(f"Batched XGrammar rejected token {tok} at batch index {j}.")
                    gen_ids[j].append(tok)
                    if (eos_id is not None and tok == int(eos_id)) or matchers[j].is_terminated():
                        active[j] = False

                if not any(active):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=self.device)], dim=-1)
                step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp_min(0)
                step_out = self.backbone(
                    input_ids=next_tok_t.unsqueeze(1),
                    attention_mask=cur_mask,
                    position_ids=step_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = step_out.past_key_values
                next_logits = step_out.logits[:, -1, :]

            lp_sums_cpu = lp_sums.cpu().tolist()
            for j, orig_idx in enumerate(idxs):
                chunks = rows[orig_idx]["chunks"]
                z_null = float(z_null_list[j])
                raw_p = _sigmoid(z_null)
                cal_p = _sigmoid((z_null + bias) / max(temperature, 1e-4))
                grades = [
                    {
                        "expected": float(exp_cpu[j][k]),
                        "q10": float(q10_cpu[j][k]),
                        "median": float(med_cpu[j][k]),
                        "q90": float(q90_cpu[j][k]),
                        "pmf": pmf_cpu[j][k] if pmf_cpu is not None else None,
                    }
                    for k in range(3)
                ]
                raw_text = self.tokenizer.decode(gen_ids[j], skip_special_tokens=True).strip()
                ans, ev, valid = _parse_json_pair(raw_text)
                span_full = ground_evidence_span(chunks, ev) if valid else None
                conf_full = float(math.exp(max(float(lp_sums_cpu[j]), -100.0))) if gen_ids[j] else None
                n_tok = len(gen_ids[j])

                def _make_variant(p_val: float, exit_tau: float, early_exit: bool) -> dict[str, Any]:
                    is_null_pred = p_val > exit_tau
                    if early_exit and is_null_pred:
                        return {
                            "answer": None,
                            "evidence_span": None,
                            "span": None,
                            "raw_z_null": z_null,
                            "raw_p_null": raw_p,
                            "p_null": p_val,
                            "confidence": None,
                            "chunk_grades": grades,
                            "early_exited": True,
                            "syntax_valid": True,
                            "tokens_generated": 0,
                            "prefill_ms": None,
                            "latency_ms": None,
                            "full_latency_ms": None,
                            "raw_output": "",
                        }
                    return {
                        "answer": None if is_null_pred else ans,
                        "evidence_span": None if is_null_pred else ev,
                        "span": None if is_null_pred else span_full,
                        "raw_z_null": z_null,
                        "raw_p_null": raw_p,
                        "p_null": p_val,
                        "confidence": conf_full,
                        "chunk_grades": grades,
                        "early_exited": False,
                        "syntax_valid": valid,
                        "tokens_generated": n_tok,
                        "prefill_ms": None,
                        "latency_ms": None,
                        "full_latency_ms": None,
                        "raw_output": raw_text,
                    }

                a4_out[orig_idx] = _make_variant(cal_p, tau, early_exit=True)
                a4a_out[orig_idx] = _make_variant(raw_p, 0.5, early_exit=True)
                a4b_out[orig_idx] = _make_variant(cal_p, tau, early_exit=False)

        return {
            "A4_mini_clairic": [x for x in a4_out if x is not None],
            "A4a_no_temp_scaling": [x for x in a4a_out if x is not None],
            "A4b_no_early_exit": [x for x in a4b_out if x is not None],
        }

    def save_checkpoint(self, save_dir: Path) -> None:
        save_dir.mkdir(parents=True, exist_ok=True)
        lora_dir = save_dir / "lora_adapter"
        tok_dir = save_dir / "tokenizer"
        self.backbone.save_pretrained(lora_dir)
        self.tokenizer.save_pretrained(tok_dir)

        payload = {
            "config": self.config,
            "null_head": self.null_head.state_dict(),
            "chunk_head": self.chunk_head.state_dict(),
            "special_token_delta": self.special_token_delta.detach().cpu().clone(),
            "orig_vocab_size": self.orig_vocab_size,
            "vocab_size": self.vocab_size,
            "use_mse_head": self.use_mse_head,
        }
        torch.save(payload, save_dir / "heads.pt")

    @classmethod
    def load_checkpoint(
        cls,
        load_dir: Path,
        device: torch.device | None = None,
        is_trainable: bool = False,
        gradient_checkpointing: bool = False,
    ) -> "MiniClairic":
        dev = device if device is not None else detect_device()
        payload = torch.load(load_dir / "heads.pt", map_location="cpu", weights_only=False)
        meta = payload["config"]
        dtype = resolve_dtype(meta.get("precision", "bf16"), dev)

        tokenizer = AutoTokenizer.from_pretrained(load_dir / "tokenizer", trust_remote_code=False)
        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "trust_remote_code": False,
        }
        if dev.type == "mps":
            load_kwargs["attn_implementation"] = "eager"
        backbone = AutoModelForCausalLM.from_pretrained(meta["backbone_name"], **load_kwargs)
        backbone.resize_token_embeddings(len(tokenizer))
        orig_v = int(payload["orig_vocab_size"])
        _sync_tied_lm_head(backbone)
        if gradient_checkpointing and hasattr(backbone, "gradient_checkpointing_enable"):
            backbone.gradient_checkpointing_enable()
            if hasattr(backbone.config, "use_cache"):
                backbone.config.use_cache = False
        backbone = PeftModel.from_pretrained(
            backbone, load_dir / "lora_adapter", is_trainable=is_trainable
        )
        if is_trainable and gradient_checkpointing and hasattr(backbone, "enable_input_require_grads"):
            backbone.enable_input_require_grads()
        backbone.to(dev)

        model = cls(
            backbone=backbone,
            tokenizer=tokenizer,
            config=meta,
            orig_vocab_size=orig_v,
            use_mse_head=bool(payload["use_mse_head"]),
            device=dev,
        )
        model.null_head.load_state_dict(payload["null_head"])
        model.chunk_head.load_state_dict(payload["chunk_head"])
        model.null_head.to(device=dev, dtype=torch.float32)
        model.chunk_head.to(device=dev, dtype=torch.float32)
        with torch.no_grad():
            model.special_token_delta.copy_(
                payload["special_token_delta"].to(device=dev, dtype=torch.float32)
            )
        return model
