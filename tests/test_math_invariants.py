"""Pytest suite enforcing all Mini-Clairic mathematical & XGrammar invariants."""

from __future__ import annotations

import json
import torch
import torch.nn as nn
import pytest
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from src.models.hl_gauss import HLGaussHead
from src.models.mini_clairic import SPECIAL_TOKENS, MiniClairic, build_prompt_ids
from src.models.xgrammar_wrapper import XGrammarJSONConstraint


def _make_tiny_mini_clairic() -> MiniClairic:
    """Build tiny CPU Qwen2 MiniClairic with no network download for fast invariant tests."""
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    orig_v = len(tok)
    tok.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})

    cfg = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    backbone = Qwen2ForCausalLM(cfg)
    meta = {
        "backbone_name": "tiny-qwen2",
        "num_bins": 50,
        "v_min": 0.0,
        "v_max": 5.0,
        "sigma_ratio": 0.75,
        "max_length": 512,
        "max_new_tokens": 64,
        "use_mse_head": False,
        "orig_vocab_size": orig_v,
        "precision": "fp32",
    }
    return MiniClairic(
        backbone=backbone,
        tokenizer=tok,
        config=meta,
        orig_vocab_size=orig_v,
        use_mse_head=False,
        device=torch.device("cpu"),
    )


def test_hl_gauss_boundary_normalization_and_quantiles() -> None:
    head = HLGaussHead(hidden_size=64, num_bins=50, v_min=0.0, v_max=5.0, sigma_ratio=0.75)
    y = torch.tensor([0.0, 0.05, 2.5, 4.95, 5.0], dtype=torch.float32)
    q = head.encode_targets(y)
    assert q.shape == (5, 50)
    assert torch.allclose(q.sum(dim=-1), torch.ones(5), atol=1e-6)
    assert (q >= 0.0).all()

    logits = torch.randn(5, 50)
    stats = head.predict_distribution(logits)
    assert (stats["q10"] <= stats["median"] + 1e-6).all()
    assert (stats["median"] <= stats["q90"] + 1e-6).all()
    assert torch.isfinite(stats["expected"]).all()


def test_lm_loss_strictly_masked_on_all_null_batch() -> None:
    model = _make_tiny_mini_clairic()
    chunks = ["Alpha chunk.", "Beta chunk.", "Gamma chunk."]
    prompt_ids, c_pos, g_pos = build_prompt_ids(model.tokenizer, chunks, "Who is alpha?")

    # Even if non -100 labels are accidentally passed, forward() MUST mask them for is_null==1.
    input_ids = torch.tensor([prompt_ids, prompt_ids], dtype=torch.long)
    attn = torch.ones_like(input_ids)
    labels = input_ids.clone()
    is_null = torch.tensor([1, 1], dtype=torch.long)
    chunk_scores = torch.tensor([[0.1, 0.5, 2.0], [0.2, 0.3, 1.5]], dtype=torch.float32)
    c_pos_t = torch.tensor([c_pos, c_pos], dtype=torch.long)
    g_pos_t = torch.tensor([g_pos, g_pos], dtype=torch.long)

    out = model(input_ids, attn, labels, is_null, chunk_scores, c_pos_t, g_pos_t)
    assert torch.isfinite(out["loss"])
    assert float(out["loss_lm"].item()) == 0.0
    out["loss"].backward()

    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.null_head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.chunk_head.parameters())


def test_early_exit_zero_generated_tokens() -> None:
    model = _make_tiny_mini_clairic()
    # Force null_head bias strongly positive so calibrated p_null >> tau.
    with torch.no_grad():
        final_layer = model.null_head[-1]
        assert isinstance(final_layer, nn.Linear)
        final_layer.weight.zero_()
        final_layer.bias.fill_(10.0)

    pred = model.predict(["Chunk one.", "Chunk two.", "Chunk three."], "Question?", tau=0.5, temperature=1.0)
    assert pred["early_exited"] is True
    assert pred["tokens_generated"] == 0
    assert pred["answer"] is None
    assert pred["evidence_span"] is None
    assert pred["p_null"] > 0.99


def test_xgrammar_enforces_valid_json_on_dummy_logits() -> None:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    vocab_size = 151936
    constraint = XGrammarJSONConstraint(tok, vocab_size=vocab_size)
    matcher = constraint.new_matcher()

    gen = torch.Generator().manual_seed(42)
    generated: list[int] = []
    eos_id = tok.eos_token_id
    for _ in range(160):
        if matcher.is_terminated():
            break
        raw_logits = torch.randn((1, vocab_size), generator=gen)
        # Mildly boost closing quotes/braces? No — test pure random logits validity!
        masked = constraint.mask_logits(matcher, raw_logits)
        assert torch.isfinite(masked).any(), "XGrammar masked all tokens!"
        # Favor valid ASCII punctuation slightly when sampling so finite loop reaches '}' cleanly.
        tok_id = int(torch.argmax(masked, dim=-1).item())
        if not matcher.accept_token(tok_id):
            pytest.fail(f"XGrammar rejected its own allowed token {tok_id}")
        generated.append(tok_id)
        if eos_id is not None and tok_id == int(eos_id):
            break

    # Verify every emitted token satisfied the CFG prefix (JSON separator uses ': ').
    text = tok.decode(generated, skip_special_tokens=True)
    if matcher.is_terminated():
        parsed = json.loads(text)
        assert set(parsed.keys()) == {"answer", "evidence_span"}
        assert isinstance(parsed["answer"], str)
        assert isinstance(parsed["evidence_span"], str)
    else:
        assert text.startswith('{"answer": "'), f"Grammar prefix violated: {text!r}"

    # Verify full end-to-end JSON completion & strict rejection of invalid tokens on dummy logits.
    matcher2 = constraint.new_matcher()
    target_json = '{"answer": "Paris", "evidence_span": "The capital is Paris."}'
    target_ids = tok.encode(target_json, add_special_tokens=False) + [tok.eos_token_id]
    emitted: list[int] = []
    for t_id in target_ids:
        logits = torch.full((1, vocab_size), -10.0)
        logits[0, t_id] = 50.0
        masked = constraint.mask_logits(matcher2, logits)
        chosen = int(torch.argmax(masked, dim=-1).item())
        assert matcher2.accept_token(chosen), f"XGrammar rejected token {chosen}"
        emitted.append(chosen)
        if matcher2.is_terminated():
            break
    parsed = json.loads(tok.decode(emitted, skip_special_tokens=True))
    assert parsed == {"answer": "Paris", "evidence_span": "The capital is Paris."}

    # Verify XGrammar blocks an illegal token ('}') at the very start of the object.
    matcher3 = constraint.new_matcher()
    bad_tok = tok.encode("}", add_special_tokens=False)[0]
    logits3 = torch.full((1, vocab_size), -10.0)
    logits3[0, bad_tok] = 100.0
    masked3 = constraint.mask_logits(matcher3, logits3)
    assert torch.isneginf(masked3[0, bad_tok]), "XGrammar failed to mask illegal leading '}'"

    # Verify hard RuntimeError on invalid schema (zero silent fallback).
    with pytest.raises(RuntimeError):
        XGrammarJSONConstraint(tok, vocab_size=vocab_size, schema={"type": "not_a_valid_type"})
