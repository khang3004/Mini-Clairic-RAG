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


def test_query_precedes_chunk_end_tokens_and_receives_hl_grad() -> None:
    model = _make_tiny_mini_clairic()
    chunks = ["First context passage.", "Second context passage.", "Third context passage."]
    question = "What rare marker token ZEBRAQUERY appears?"
    prompt_ids, c_pos, g_pos = build_prompt_ids(model.tokenizer, chunks, question)
    q_ids = model.tokenizer.encode(" ZEBRAQUERY", add_special_tokens=False)
    q_first = next(i for i, tid in enumerate(prompt_ids) if tid == q_ids[0])
    assert q_first < c_pos[0] < c_pos[1] < c_pos[2] < g_pos, (
        f"Expected query ({q_first}) < chunks ({c_pos}) < gate ({g_pos})"
    )

    # Verify non-zero gradient from loss_hl reaches the question token embeddings via causal attention.
    emb = model.backbone.get_input_embeddings()
    emb.weight.requires_grad_(True)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    attn = torch.ones_like(input_ids)
    out = model.backbone(input_ids=input_ids, attention_mask=attn, output_hidden_states=True, use_cache=False)
    h_chunks = out.hidden_states[-1][0, c_pos].float().unsqueeze(0)
    chunk_out = model.chunk_head(h_chunks)
    loss_hl = model.chunk_head.compute_loss(chunk_out, torch.tensor([[5.0, 1.0, 0.2]]))
    loss_hl.backward()
    q_grad = emb.weight.grad[q_ids[0]].abs().sum().item()
    assert q_grad > 0.0, f"Question token received ZERO gradient from HL-Gauss loss ({q_grad})"


def test_prepare_for_inference_preserves_logits() -> None:
    from peft import LoraConfig, PeftModel, get_peft_model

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
    base = Qwen2ForCausalLM(cfg)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    peft_backbone = get_peft_model(base, lora_cfg)
    # Set non-zero LoRA B & special_token_delta weights so merging actually changes base weights.
    with torch.no_grad():
        for name, p in peft_backbone.named_parameters():
            if "lora_B" in name:
                p.fill_(0.02)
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
    model = MiniClairic(peft_backbone, tok, meta, orig_v, device=torch.device("cpu"))
    with torch.no_grad():
        model.special_token_delta.fill_(0.05)

    model.eval()
    chunks = ["Alpha chunk.", "Beta chunk.", "Gamma chunk."]
    with torch.no_grad():
        out_before, z_before, _, _, _, _ = model._prefill_once(chunks, "Who is alpha?")
        logits_before = out_before.logits[:, -1, :].clone()

    assert isinstance(model.backbone, PeftModel)
    model.prepare_for_inference()
    assert not isinstance(model.backbone, PeftModel)

    with torch.no_grad():
        out_after, z_after, _, _, _, _ = model._prefill_once(chunks, "Who is alpha?")
        logits_after = out_after.logits[:, -1, :].clone()

    assert abs(z_before - z_after) < 1e-3, f"z_null drifted after merge: {z_before} vs {z_after}"
    assert torch.allclose(logits_before, logits_after, atol=1e-3), (
        f"Max logit drift: {(logits_before - logits_after).abs().max().item()}"
    )


def test_nullable_xgrammar_accepts_null_and_string() -> None:
    from src.models.baselines import _parse_json_answer
    from src.models.xgrammar_wrapper import NULLABLE_ANSWER_JSON_SCHEMA

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    vocab_size = 151936
    constraint = XGrammarJSONConstraint(tok, vocab_size=vocab_size, schema=NULLABLE_ANSWER_JSON_SCHEMA)

    for target in [
        '{"answer": null, "evidence_span": null}',
        '{"answer": "Paris", "evidence_span": "The capital is Paris."}',
    ]:
        matcher = constraint.new_matcher()
        bitmask = constraint.allocate_reusable_bitmask(1)
        ids = tok.encode(target, add_special_tokens=False) + [tok.eos_token_id]
        emitted: list[int] = []
        for t_id in ids:
            logits = torch.full((1, vocab_size), -10.0)
            logits[0, t_id] = 50.0
            masked = constraint.mask_logits_fast(matcher, logits, bitmask)
            chosen = int(torch.argmax(masked, dim=-1).item())
            assert matcher.accept_token(chosen)
            emitted.append(chosen)
            if matcher.is_terminated():
                break
        decoded = tok.decode(emitted, skip_special_tokens=True)
        ans, ev, valid = _parse_json_answer(decoded, allow_null=True)
        assert valid is True, f"Failed nullable parse: {decoded!r}"
        parsed = json.loads(target)
        assert (ans, ev) == (parsed["answer"], parsed["evidence_span"])


def test_paired_bootstrap_significance() -> None:
    from src.evaluation.metrics import paired_bootstrap_test

    n = 100
    good = [
        {"id": str(i), "is_null": 0, "gold_answer": "paris", "pred_answer": "paris"}
        for i in range(n)
    ]
    bad = [
        {"id": str(i), "is_null": 0, "gold_answer": "paris", "pred_answer": "london"}
        for i in range(n)
    ]
    res_diff = paired_bootstrap_test(good, bad, metric="f1", n_bootstrap=500, seed=42)
    assert res_diff["delta"] == pytest.approx(1.0)
    assert res_diff["p_value"] < 0.01

    res_same = paired_bootstrap_test(good, good, metric="f1", n_bootstrap=500, seed=42)
    assert res_same["delta"] == pytest.approx(0.0)
    assert res_same["p_value"] > 0.5


def test_architecture_param_count_exact() -> None:
    from peft import LoraConfig, get_peft_model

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
    base = Qwen2ForCausalLM(cfg)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    peft_backbone = get_peft_model(base, lora_cfg)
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
    model = MiniClairic(peft_backbone, tok, meta, orig_v, device=torch.device("cpu"))
    actual = model.count_trainable_parameters()
    est = MiniClairic.estimate_architecture_params(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        lora_r=8,
        num_bins=50,
        num_special=len(SPECIAL_TOKENS),
    )
    assert actual == est, f"Param mismatch: actual={actual} vs est={est}"


def test_sliced_lm_head_gradient_parity() -> None:
    torch.manual_seed(7)
    model = _make_tiny_mini_clairic()
    model.eval()  # Disable random Dropout(0.1) inside null_head so both passes are deterministic.
    chunks = ["Alpha beta gamma.", "Delta epsilon zeta.", "Eta theta iota."]
    p1, c1, g1 = build_prompt_ids(model.tokenizer, chunks, "First question?")
    p2, c2, g2 = build_prompt_ids(model.tokenizer, chunks, "A noticeably longer second question about delta?")
    ans_ids = model.tokenizer.encode('{"answer": "Alpha", "evidence_span": "Alpha beta gamma."}', add_special_tokens=False)
    pad_id = int(model.tokenizer.pad_token_id)

    seq1 = p1 + ans_ids
    lbl1 = [-100] * len(p1) + ans_ids
    seq2 = p2
    lbl2 = [-100] * len(p2)
    max_len = max(len(seq1), len(seq2))

    in_ids = torch.tensor([seq1 + [pad_id] * (max_len - len(seq1)), seq2 + [pad_id] * (max_len - len(seq2))], dtype=torch.long)
    attn = torch.tensor([[1] * len(seq1) + [0] * (max_len - len(seq1)), [1] * len(seq2) + [0] * (max_len - len(seq2))], dtype=torch.long)
    labels = torch.tensor([lbl1 + [-100] * (max_len - len(lbl1)), lbl2 + [-100] * (max_len - len(lbl2))], dtype=torch.long)
    is_null = torch.tensor([0, 1], dtype=torch.long)
    c_scores = torch.tensor([[5.0, 1.2, 0.2], [0.1, 1.8, 0.3]], dtype=torch.float32)
    c_pos = torch.tensor([c1, c2], dtype=torch.long)
    g_pos = torch.tensor([g1, g2], dtype=torch.long)

    # Full-logits reference
    model.zero_grad()
    out_full = model(in_ids, attn, labels, is_null, c_scores, c_pos, g_pos, use_sliced_lm_head=False)
    out_full["loss"].backward()
    grads_full = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    # Sliced lm_head path
    model.zero_grad()
    out_sliced = model(in_ids, attn, labels, is_null, c_scores, c_pos, g_pos, use_sliced_lm_head=True)
    out_sliced["loss"].backward()
    grads_sliced = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    for k in ("loss", "loss_lm", "loss_null", "loss_hl"):
        assert torch.allclose(out_full[k], out_sliced[k], atol=1e-5), f"{k} mismatch: {out_full[k]} vs {out_sliced[k]}"
    assert set(grads_full.keys()) == set(grads_sliced.keys())
    for n in grads_full:
        assert torch.allclose(grads_full[n], grads_sliced[n], atol=1e-4), (
            f"Grad mismatch on {n}: max={(grads_full[n] - grads_sliced[n]).abs().max().item()}"
        )


def test_batched_xgrammar_matches_bs1_greedy() -> None:
    torch.manual_seed(11)
    model = _make_tiny_mini_clairic()
    model.eval()
    rows = [
        {"chunks": ["Short chunk one.", "Two.", "Three."], "question": "Q1?"},
        {"chunks": ["A substantially longer first chunk with extra tokens here.", "Middle chunk text.", "Final chunk."], "question": "What is the longer question?"},
        {"chunks": ["Tiny.", "Tiny two.", "Tiny three."], "question": "Who?"},
    ]
    singles = [
        model.predict(r["chunks"], r["question"], tau=0.5, temperature=1.0, max_new_tokens=20, disable_early_exit=True)
        for r in rows
    ]
    batched = model.predict_batch_all_variants(
        rows, temperature=1.0, tau=0.5, bias=0.0, max_new_tokens=20, batch_size=3
    )["A4b_no_early_exit"]

    for i, (s, b) in enumerate(zip(singles, batched)):
        assert abs(s["raw_z_null"] - b["raw_z_null"]) < 1e-3, f"row {i} z_null mismatch: {s['raw_z_null']} vs {b['raw_z_null']}"
        assert s["raw_output"] == b["raw_output"], f"row {i} raw_output mismatch: {s['raw_output']!r} vs {b['raw_output']!r}"
        assert s["tokens_generated"] == b["tokens_generated"], f"row {i} tok count mismatch"
        assert b["latency_ms"] is None


def test_platt_scaling_recovers_bias_shifted_calibration() -> None:
    import numpy as np
    from src.evaluation.metrics import compute_brier, compute_ece
    from src.training.calibrate import fit_platt_scaling, fit_temperature

    rng = np.random.default_rng(42)
    z_true = rng.normal(0.0, 2.0, size=1000)
    p_true = 1.0 / (1.0 + np.exp(-z_true))
    y = rng.binomial(1, p_true)
    # Apply systematic bias shift + overconfidence
    z_shifted = 1.8 * z_true + 1.5

    t_only = fit_temperature(z_shifted, y)
    p_t = 1.0 / (1.0 + np.exp(-np.clip(z_shifted / t_only, -30.0, 30.0)))

    t_platt, b_platt = fit_platt_scaling(z_shifted, y)
    p_platt = 1.0 / (1.0 + np.exp(-np.clip((z_shifted + b_platt) / t_platt, -30.0, 30.0)))

    assert compute_brier(p_platt, y) < compute_brier(p_t, y) - 0.01
    assert compute_ece(p_platt, y) < compute_ece(p_t, y) - 0.05
