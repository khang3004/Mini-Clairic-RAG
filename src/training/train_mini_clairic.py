"""Multi-task trainer for Mini-Clairic (A4 Full & A4c --ablation mse_head) with resume."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups similarly sized sequences inside shuffled windows to cut padding waste ~35%."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        pool_mult: int = 16,
        seed: int = 42,
    ) -> None:
        self.lengths = lengths
        self.batch_size = max(1, int(batch_size))
        self.pool_size = max(self.batch_size, self.batch_size * int(pool_mult))
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        idxs = list(range(len(self.lengths)))
        rng.shuffle(idxs)
        batches: list[list[int]] = []
        for start in range(0, len(idxs), self.pool_size):
            window = idxs[start : start + self.pool_size]
            window.sort(key=lambda i: self.lengths[i], reverse=True)
            for b in range(0, len(window), self.batch_size):
                batches.append(window[b : b + self.batch_size])
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.baselines import _format_rag_prompt
from src.models.mini_clairic import (
    MiniClairic,
    build_prompt_ids,
    build_target_text,
    detect_device,
    resolve_dtype,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MiniClairicDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 768,
        max_new_tokens: int = 128,
    ) -> None:
        self.items: list[dict[str, Any]] = []
        eos = tokenizer.eos_token or ""
        max_prompt = max(256, max_length - max_new_tokens)

        for row in rows:
            prompt_ids, chunk_pos, gate_pos = build_prompt_ids(
                tokenizer, row["chunks"], row["question"], max_prompt_tokens=max_prompt
            )
            is_null = int(row["is_null"])
            if is_null == 0:
                target_str = build_target_text(row["answer"], row["evidence_span"], eos)
                target_ids = tokenizer.encode(target_str, add_special_tokens=False)[:max_new_tokens]
                input_ids = prompt_ids + target_ids
                labels = [-100] * len(prompt_ids) + target_ids
            else:
                input_ids = prompt_ids
                labels = [-100] * len(prompt_ids)

            self.items.append(
                {
                    "input_ids": input_ids,
                    "labels": labels,
                    "is_null": is_null,
                    "chunk_scores": [float(s) for s in row["chunk_scores"]],
                    "chunk_end_positions": chunk_pos,
                    "gate_position": gate_pos,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def make_collate_fn(pad_token_id: int, pad_multiple: int = 16):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        raw_max_len = max(len(x["input_ids"]) for x in batch)
        # Pad to multiple of 64 on MPS (avoids Metal graph churn), 16 on CUDA/CPU (less wasted FLOPs).
        m = max(1, pad_multiple)
        max_len = ((raw_max_len + m - 1) // m) * m
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append([1] * len(x["input_ids"]) + [0] * pad_len)
            labels.append(x["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "is_null": torch.tensor([x["is_null"] for x in batch], dtype=torch.long),
            "chunk_scores": torch.tensor([x["chunk_scores"] for x in batch], dtype=torch.float32),
            "chunk_end_positions": torch.tensor([x["chunk_end_positions"] for x in batch], dtype=torch.long),
            "gate_positions": torch.tensor([x["gate_position"] for x in batch], dtype=torch.long),
        }

    return collate


class SFTNullableDataset(Dataset):
    """Fair SFT dataset for A3-SFT: identical data, nullable JSON target + chat prompt."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 768,
        max_new_tokens: int = 128,
    ) -> None:
        self.items: list[dict[str, Any]] = []
        eos = tokenizer.eos_token or ""
        max_prompt = max(256, max_length - max_new_tokens)

        for row in rows:
            prompt = _format_rag_prompt(
                row["chunks"], row["question"], tokenizer=tokenizer, allow_null=True
            )
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)[:max_prompt]
            if int(row["is_null"]) == 0:
                target_str = json.dumps(
                    {"answer": row["answer"], "evidence_span": row["evidence_span"]},
                    ensure_ascii=False,
                ) + eos
            else:
                target_str = json.dumps({"answer": None, "evidence_span": None}) + eos
            target_ids = tokenizer.encode(target_str, add_special_tokens=False)[:max_new_tokens]
            self.items.append(
                {
                    "input_ids": prompt_ids + target_ids,
                    "labels": [-100] * len(prompt_ids) + target_ids,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def make_sft_collate_fn(pad_token_id: int, pad_multiple: int = 16):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        raw_max_len = max(len(x["input_ids"]) for x in batch)
        m = max(1, pad_multiple)
        max_len = ((raw_max_len + m - 1) // m) * m
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append([1] * len(x["input_ids"]) + [0] * pad_len)
            labels.append(x["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def _train_sft_nullable(
    cfg: dict[str, Any],
    train_rows: list[dict[str, Any]],
    out_dir: Path,
    resume: bool,
    save_every_steps: int,
    drive_ckpt_dir: str | None,
    device: torch.device,
) -> None:
    import shutil
    import time

    t_cfg = cfg["training"]
    m_cfg = cfg["model"]
    state_path = out_dir / "trainer_state.json"
    dtype = resolve_dtype(t_cfg.get("precision", "bf16"), device)
    backbone_name = m_cfg["backbone_name"]

    tokenizer = AutoTokenizer.from_pretrained(backbone_name, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype, "trust_remote_code": False}
    if device.type == "mps":
        load_kwargs["attn_implementation"] = "eager"
    backbone = AutoModelForCausalLM.from_pretrained(backbone_name, **load_kwargs)
    gc_on = bool(t_cfg.get("gradient_checkpointing", True))
    if gc_on and hasattr(backbone, "gradient_checkpointing_enable"):
        backbone.gradient_checkpointing_enable()
        if hasattr(backbone.config, "use_cache"):
            backbone.config.use_cache = False

    if resume and (out_dir / "lora_adapter" / "adapter_config.json").exists():
        print(f"[TRAIN:sft_nullable] Resuming from {out_dir}...", flush=True)
        model = PeftModel.from_pretrained(backbone, out_dir / "lora_adapter", is_trainable=True)
        st = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        start_epoch = int(st["epoch"]) + 1 if st.get("completed_epoch") else int(st.get("epoch", 1))
        resume_step = 0 if st.get("completed_epoch") else int(st.get("step", 0))
    else:
        print(f"[TRAIN:sft_nullable] Initializing ({backbone_name}, device={device})...", flush=True)
        lora_cfg = LoraConfig(
            r=int(m_cfg.get("lora_r", 16)),
            lora_alpha=int(m_cfg.get("lora_alpha", 32)),
            lora_dropout=float(m_cfg.get("lora_dropout", 0.05)),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(backbone, lora_cfg)
        start_epoch = 1
        resume_step = 0
    if gc_on and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.to(device)

    epochs = int(t_cfg["epochs"])
    if start_epoch > epochs:
        print(f"[TRAIN:sft_nullable] Already completed {epochs} epochs in {out_dir}.")
        return

    dataset = SFTNullableDataset(
        train_rows,
        tokenizer,
        max_length=int(m_cfg.get("max_length", 768)),
        max_new_tokens=int(m_cfg.get("max_new_tokens", 128)),
    )
    bs = int(t_cfg["batch_size"])
    grad_accum = int(t_cfg.get("grad_accum", 4))
    pad_mult = 64 if device.type == "mps" else 16
    sampler = LengthBucketBatchSampler([len(x["input_ids"]) for x in dataset.items], bs, seed=int(cfg["seed"]))
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=2 if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
        collate_fn=make_sft_collate_fn(int(tokenizer.pad_token_id), pad_multiple=pad_mult),
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[TRAIN:sft_nullable] trainable_params={sum(p.numel() for p in trainable):,}", flush=True)
    optimizer = torch.optim.AdamW(
        trainable, lr=float(t_cfg["lr"]), weight_decay=float(t_cfg.get("weight_decay", 0.01))
    )
    total_opt_steps = max((len(loader) * epochs) // grad_accum, 1)
    warmup_steps = int(total_opt_steps * float(t_cfg.get("warmup_ratio", 0.1)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    def _save_and_sync(ep: int, step: int, completed: bool, mean_loss: float) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir / "lora_adapter")
        tokenizer.save_pretrained(out_dir)
        state_path.write_text(
            json.dumps({"epoch": ep, "step": step, "completed_epoch": completed, "mean_loss": mean_loss}, indent=2),
            encoding="utf-8",
        )
        if drive_ckpt_dir:
            dst = Path(drive_ckpt_dir) / out_dir.name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copytree(out_dir, dst, dirs_exist_ok=True)
            print(f"[TRAIN:sft_nullable] Synced checkpoint to Drive: {dst}", flush=True)

    model.train()
    base_model = model.get_base_model() if isinstance(model, PeftModel) else model
    sft_trunk = getattr(base_model, "model", None)
    sft_lm_head = base_model.get_output_embeddings() if hasattr(base_model, "get_output_embeddings") else None
    for ep in range(start_epoch, epochs + 1):
        sampler.set_epoch(ep)
        losses: list[float] = []
        optimizer.zero_grad()
        t_ep = time.perf_counter()
        for step, batch in enumerate(loader, start=1):
            if ep == start_epoch and step <= resume_step:
                if step % grad_accum == 0:
                    scheduler.step()
                continue
            batch = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in batch.items()}
            if sft_trunk is not None and sft_lm_head is not None:
                h = sft_trunk(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).last_hidden_state
                shift_h = h[..., :-1, :]
                shift_labels = batch["labels"][..., 1:]
                valid_mask = shift_labels != -100
                if valid_mask.any():
                    loss_raw = F.cross_entropy(sft_lm_head(shift_h[valid_mask]).float(), shift_labels[valid_mask])
                else:
                    loss_raw = 0.0 * h[:, :1, :1].float().sum()
            else:
                loss_raw = model(**batch).loss
            loss = loss_raw / grad_accum
            assert torch.isfinite(loss), f"Non-finite loss at epoch={ep}, step={step}"
            loss.backward()
            losses.append(float(loss_raw.item()))

            if step % grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if device.type == "mps" and step % 20 == 0:
                torch.mps.empty_cache()
            if step % 25 == 0 or step == len(loader):
                elapsed = max(time.perf_counter() - t_ep, 1e-3)
                done_now = step - (resume_step if ep == start_epoch else 0)
                sec_per_step = elapsed / max(done_now, 1)
                eta_min = sec_per_step * (len(loader) - step) / 60.0
                print(
                    f"[TRAIN:sft_nullable] ep {ep}/{epochs} step {step}/{len(loader)} "
                    f"loss={float(np.mean(losses[-25:])):.4f} ({sec_per_step:.2f}s/step, ETA={eta_min:.1f}m)",
                    flush=True,
                )
            if save_every_steps > 0 and step % save_every_steps == 0 and step < len(loader):
                _save_and_sync(ep, step, False, float(np.mean(losses)))

        _save_and_sync(ep, len(loader), True, float(np.mean(losses)))
        resume_step = 0
    print(f"[TRAIN:sft_nullable] Done. Saved checkpoint to {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ablation", choices=["none", "mse_head", "sft_nullable"], default="none")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save_every_steps", type=int, default=500)
    parser.add_argument("--drive_ckpt_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    set_seed(int(cfg["seed"]))
    device = detect_device()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_path = ROOT / cfg["data"]["processed_dir"] / "train.jsonl"
    train_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.ablation == "sft_nullable":
        out_dir = ROOT / cfg["training"]["output_dir"] / "qwen_a3_sft_nullable"
        _train_sft_nullable(cfg, train_rows, out_dir, args.resume, args.save_every_steps, args.drive_ckpt_dir, device)
        return

    use_mse = args.ablation == "mse_head"
    subdir = "mini_clairic_a4c_mse" if use_mse else "mini_clairic_a4"
    out_dir = ROOT / cfg["training"]["output_dir"] / subdir
    state_path = out_dir / "trainer_state.json"

    t_cfg = cfg["training"]
    m_cfg = cfg["model"]

    if args.resume and (out_dir / "heads.pt").exists():
        print(f"[TRAIN] Resuming {subdir} from {out_dir}...", flush=True)
        model = MiniClairic.load_checkpoint(
            out_dir,
            device=device,
            is_trainable=True,
            gradient_checkpointing=bool(t_cfg.get("gradient_checkpointing", True)),
        )
        st = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        if st.get("completed_epoch"):
            start_epoch = int(st["epoch"]) + 1
            resume_step = 0
        else:
            start_epoch = int(st.get("epoch", 1))
            resume_step = int(st.get("step", 0))
        print(f"[TRAIN] Resume state: start_epoch={start_epoch}, resume_step={resume_step}", flush=True)
    else:
        print(f"[TRAIN] Initializing {subdir} ({m_cfg['backbone_name']}, device={device}, mse={use_mse})...", flush=True)
        model = MiniClairic.from_pretrained(
            backbone_name=m_cfg["backbone_name"],
            model_cfg=m_cfg,
            precision=t_cfg.get("precision", "bf16"),
            use_mse_head=use_mse,
            gradient_checkpointing=bool(t_cfg.get("gradient_checkpointing", True)),
            device=device,
        )
        start_epoch = 1
        resume_step = 0

    epochs = int(t_cfg["epochs"])
    if start_epoch > epochs:
        print(f"[TRAIN] Already completed {epochs} epochs in {out_dir}.")
        return

    dataset = MiniClairicDataset(
        train_rows,
        model.tokenizer,
        max_length=int(m_cfg.get("max_length", 768)),
        max_new_tokens=int(m_cfg.get("max_new_tokens", 128)),
    )
    bs = int(t_cfg["batch_size"])
    grad_accum = int(t_cfg.get("grad_accum", 4))
    pad_mult = 64 if device.type == "mps" else 16
    sampler = LengthBucketBatchSampler([len(x["input_ids"]) for x in dataset.items], bs, seed=int(cfg["seed"]))
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=2 if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
        collate_fn=make_collate_fn(int(model.tokenizer.pad_token_id), pad_multiple=pad_mult),
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[TRAIN:{subdir}] trainable_params={n_trainable:,}", flush=True)
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(t_cfg["lr"]),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
    )
    total_opt_steps = max((len(loader) * epochs) // grad_accum, 1)
    warmup_steps = int(total_opt_steps * float(t_cfg.get("warmup_ratio", 0.1)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    lambda_null = float(t_cfg.get("lambda_null", 1.0))
    lambda_hl = float(t_cfg.get("lambda_hl", 0.5))

    import shutil
    import time

    def _sync_to_drive() -> None:
        if not args.drive_ckpt_dir:
            return
        dst = Path(args.drive_ckpt_dir) / subdir
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out_dir, dst, dirs_exist_ok=True)
        print(f"[TRAIN:{subdir}] Synced checkpoint to Drive: {dst}", flush=True)

    model.train()
    for ep in range(start_epoch, epochs + 1):
        sampler.set_epoch(ep)
        ep_total, ep_lm, ep_null, ep_hl = [], [], [], []
        optimizer.zero_grad()
        t_ep = time.perf_counter()

        for step, batch in enumerate(loader, start=1):
            if ep == start_epoch and step <= resume_step:
                if step % grad_accum == 0:
                    scheduler.step()
                continue
            batch = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in batch.items()}
            out = model(
                **batch,
                lambda_null=lambda_null,
                lambda_hl=lambda_hl,
            )
            loss = out["loss"] / grad_accum
            assert torch.isfinite(loss), f"Non-finite loss at epoch={ep}, step={step}: {out}"
            loss.backward()

            ep_total.append(float(out["loss"].item()))
            ep_lm.append(float(out["loss_lm"].item()))
            ep_null.append(float(out["loss_null"].item()))
            ep_hl.append(float(out["loss_hl"].item()))

            if step % grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if device.type == "mps" and step % 20 == 0:
                torch.mps.empty_cache()

            if step % 25 == 0 or step == len(loader):
                elapsed = max(time.perf_counter() - t_ep, 1e-3)
                done_now = step - (resume_step if ep == start_epoch else 0)
                sec_per_step = elapsed / max(done_now, 1)
                eta_min = sec_per_step * (len(loader) - step) / 60.0
                print(
                    f"[TRAIN:{subdir}] ep {ep}/{epochs} step {step}/{len(loader)} "
                    f"loss={float(np.mean(ep_total[-25:])):.4f} ({sec_per_step:.2f}s/step, ETA={eta_min:.1f}m)",
                    flush=True,
                )

            if args.save_every_steps > 0 and step % args.save_every_steps == 0 and step < len(loader):
                model.save_checkpoint(out_dir)
                state_path.write_text(
                    json.dumps({"epoch": ep, "step": step, "completed_epoch": False, "mean_loss": float(np.mean(ep_total))}, indent=2),
                    encoding="utf-8",
                )
                _sync_to_drive()

        print(
            f"[TRAIN:{subdir}] Epoch {ep}/{epochs} | "
            f"total={np.mean(ep_total):.4f} lm={np.mean(ep_lm):.4f} "
            f"null={np.mean(ep_null):.4f} hl={np.mean(ep_hl):.4f}",
            flush=True,
        )
        model.save_checkpoint(out_dir)
        state_path.write_text(
            json.dumps({"epoch": ep, "step": len(loader), "completed_epoch": True, "mean_loss": float(np.mean(ep_total))}, indent=2),
            encoding="utf-8",
        )
        _sync_to_drive()
        resume_step = 0

    print(f"[TRAIN:{subdir}] Done. Saved checkpoint to {out_dir}")


if __name__ == "__main__":
    main()
