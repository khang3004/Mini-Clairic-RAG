"""Fine-tune A1 DeBERTa-v3 extractive baseline with [CLS] No-Answer head."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SquadQADataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int = 384) -> None:
        self.items: list[dict[str, torch.Tensor]] = []
        for row in rows:
            if row["is_null"] == 0:
                chunk_idx = int(row["gold_chunk_idx"])
                context = row["chunks"][chunk_idx]
                c_start = int(row["char_start"])
                c_end = int(row["char_end"])
            else:
                # Use first chunk as hard/irrelevant negative mapped to [CLS] (0, 0).
                context = row["chunks"][0]
                c_start, c_end = None, None

            enc = tokenizer(
                row["question"],
                context,
                truncation="only_second",
                max_length=max_length,
                padding="max_length",
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping")[0].tolist()
            seq_ids = enc.sequence_ids(0)

            start_pos, end_pos = 0, 0
            if c_start is not None and c_end is not None:
                found_start = found_end = None
                for i, (s, e) in enumerate(offsets):
                    if seq_ids[i] != 1:
                        continue
                    if s <= c_start < e:
                        found_start = i
                    if s < c_end <= e:
                        found_end = i
                        break
                if found_start is not None and found_end is not None:
                    start_pos, end_pos = found_start, found_end

            self.items.append(
                {
                    "input_ids": enc["input_ids"][0],
                    "attention_mask": enc["attention_mask"][0],
                    "start_positions": torch.tensor(start_pos, dtype=torch.long),
                    "end_positions": torch.tensor(end_pos, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.items[idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    set_seed(int(cfg["seed"]))
    device = get_device()

    train_path = ROOT / cfg["data"]["processed_dir"] / "train.jsonl"
    out_dir = ROOT / cfg["training"]["output_dir"] / "deberta_a1"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    model_name = cfg["model"]["deberta_name"]
    max_len = int(cfg["model"].get("deberta_max_length", 384))
    epochs = int(cfg["training"].get("deberta_epochs", cfg["training"]["epochs"]))
    bs = int(cfg["training"].get("deberta_batch_size", cfg["training"]["batch_size"]))
    lr = float(cfg["training"].get("deberta_lr", 3e-5))

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[A1] Training {model_name} on {len(rows)} samples (device={device}, bf16={use_bf16}, epochs={epochs})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name).to(device)
    dataset = SquadQADataset(rows, tokenizer, max_length=max_len)
    loader = DataLoader(dataset, batch_size=bs, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg["training"].get("weight_decay", 0.01)))
    total_steps = max(len(loader) * epochs, 1)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    model.train()
    for ep in range(1, epochs + 1):
        losses = []
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(**batch)
                loss = out.loss
            assert torch.isfinite(loss), f"Non-finite DeBERTa loss: {loss}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.item()))
            if step % 100 == 0 or step == len(loader):
                print(f"[A1] ep {ep}/{epochs} step {step}/{len(loader)} loss={np.mean(losses[-100:]):.4f}", flush=True)
        print(f"[A1] Epoch {ep}/{epochs} — mean_loss={np.mean(losses):.4f}", flush=True)

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"[A1] Saved DeBERTa-v3 checkpoint to {out_dir}")


if __name__ == "__main__":
    main()
