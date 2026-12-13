#!/usr/bin/env python3
"""
Pretrain the LLM on the sharded token dataset produced by
scripts/download_data.py.

Architecture, training, and data settings are all read from the YAML configs
(configs/model.yaml, configs/training.yaml, configs/data.yaml). Token shards are
loaded from the manifest written by download_data.py (data/manifest.json) and
streamed memory-mapped so the full corpus never lands in RAM.

Usage:
    .venv/bin/python scripts/pretrain.py
    .venv/bin/python scripts/pretrain.py --resume-from checkpoints/checkpoint_latest.pth
    .venv/bin/python scripts/pretrain.py --config-dir configs
"""

from __future__ import annotations

import argparse
import json
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
USE_AMP = False  # set in main() from the training config


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_configs(config_dir: Path) -> dict:
    return {
        "model": load_yaml(config_dir / "model.yaml").get("model", {}),
        "training": load_yaml(config_dir / "training.yaml").get("training", {}),
        "data": load_yaml(config_dir / "data.yaml"),
    }

def get_split_token_count(manifest_path, split):
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    shards = manifest["splits"][split]["shards"]

    missing = [s for s in shards if "tokens" not in s]
    if missing:
        raise ValueError(
            f"{len(missing)} {split} shards are missing their token counts."
        )

    return sum(int(shard["tokens"]) for shard in shards)

class ShardedTokenLoader:
    """Memory-mapped streaming loader for the uint32 .npy shards.

    Reads the shard list from the manifest written by download_data.py, shuffles
    the shards, and cycles through them (shuffling again on wrap) so the data is
    well mixed. Supports saving/restoring the exact shard position and RNG state.
    """

    def __init__(self, manifest_path: Path, split: str, max_len: int,
                 batch_size: int, seed: int = 42):
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)

        split_data = manifest["splits"].get(split)
        if split_data is None:
            raise ValueError(f"Manifest has no '{split}' split")

        self.shards = []

        for shard in split_data["shards"]:
            path = Path(shard["path"])

            if not path.is_file():
                raise FileNotFoundError(f"Missing shard: {path}")

            actual_tokens = len(np.load(path, mmap_mode="r"))

            if "tokens" in shard and int(shard["tokens"]) != actual_tokens:
                raise ValueError(
                    f"Token count mismatch for {path}: "
                    f"manifest={shard['tokens']:,}, actual={actual_tokens:,}"
                )

            self.shards.append({"path": path})

        if not self.shards:
            raise ValueError(f"No {split} shards found")

        self.max_len = max_len
        self.batch_size = batch_size
        self.rng = random.Random(seed)

        self.shard_order = list(range(len(self.shards)))
        self.rng.shuffle(self.shard_order)
        self.shard_position = 0
        self.offset = 0
        self.tokens = None

        self._open_current_shard()

        total_tokens = 0
        for s in self.shards:
            arr = np.load(s["path"], mmap_mode="r")
            total_tokens += len(arr)
            arr._mmap.close()
        print(f"Loaded {len(self.shards)} {split} shards ({total_tokens / 1e9:.3f}B tokens)")

    def _open_current_shard(self):
        shard = self.shards[self.shard_order[self.shard_position]]
        self.tokens = np.load(shard["path"], mmap_mode="r")

    def _close_current_shard(self):
        if self.tokens is not None:
            self.tokens._mmap.close()
            self.tokens = None

    def _advance_shard(self):
        self._close_current_shard()
        self.shard_position += 1
        self.offset = 0
        if self.shard_position >= len(self.shard_order):
            self.rng.shuffle(self.shard_order)
            self.shard_position = 0
        self._open_current_shard()

    def state_dict(self):
        return {
            "shard_order": self.shard_order.copy(),
            "shard_position": self.shard_position,
            "offset": self.offset,
            "rng_state": self.rng.getstate(),
        }

    def load_state_dict(self, state):
        order = state["shard_order"]
        if sorted(order) != list(range(len(self.shards))):
            raise ValueError("Invalid shard order in checkpoint")
        position = state["shard_position"]
        if not 0 <= position < len(order):
            raise ValueError("Invalid shard position in checkpoint")
        self._close_current_shard()
        self.shard_order = order.copy()
        self.shard_position = position
        self.offset = state["offset"]
        self.rng.setstate(state["rng_state"])
        self._open_current_shard()

    def _read_tokens(self, count):
        batch = np.empty(count, dtype=np.int64)
        written = 0
        while written < count:
            available = len(self.tokens) - self.offset
            if available == 0:
                self._advance_shard()
                continue
            take = min(count - written, available)
            batch[written:written + take] = self.tokens[self.offset:self.offset + take]
            self.offset += take
            written += take
        return batch

    def __iter__(self):
        return self

    def __next__(self):
        token_count = self.batch_size * self.max_len
        batch = self._read_tokens(token_count)
        return torch.from_numpy(batch).view(self.batch_size, self.max_len)


def create_model(tokenizer, model_cfg):
    config = LlamaConfig(
        vocab_size=model_cfg["vocab_size"],
        hidden_size=model_cfg["hidden_size"],
        intermediate_size=model_cfg["intermediate_size"],
        num_hidden_layers=model_cfg["num_layers"],
        num_attention_heads=model_cfg["num_attention_heads"],
        num_key_value_heads=model_cfg["num_key_value_heads"],
        max_position_embeddings=model_cfg["max_position_embeddings"],
        hidden_act="silu",
        rms_norm_eps=model_cfg.get("rms_norm_eps", 1e-5),
        rope_theta=model_cfg.get("rope_theta", 10000.0),
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=model_cfg.get("tie_word_embeddings", True),
        use_cache=False,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return LlamaForCausalLM(config)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path, model, optimizer, scheduler, dataset, step, tokens_seen):
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    checkpoint = {
        "step": step,
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "dataset_state_dict": dataset.state_dict(),
        "tokens_seen": tokens_seen,
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(checkpoint, path)
    print(f"Checkpoint saved: {path}")


@torch.no_grad()
def evaluate(model, dataset, batches=50):
    was_training = model.training
    model.eval()
    total_loss = 0.0
    try:
        for _ in range(batches):
            x = next(dataset).to(DEVICE)
            if USE_AMP and USE_BF16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = model(input_ids=x, labels=x)
            else:
                outputs = model(input_ids=x, labels=x)
            total_loss += outputs.loss.item()
    finally:
        model.train(was_training)
    return total_loss / batches


@torch.no_grad()
def generation_test(model, tokenizer, gt):
    model.eval()
    input_ids = tokenizer.encode(
        gt["prompt"], return_tensors="pt"
    ).to(DEVICE)
    for _ in range(gt["tokens"]):
        idx = input_ids[:, -model.config.max_position_embeddings:]
        if USE_AMP and USE_BF16:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(input_ids=idx)
        else:
            outputs = model(input_ids=idx)
        logits = outputs.logits[:, -1, :] / gt["temperature"]
        top_k_values, _ = torch.topk(logits, gt["top_k"])
        logits[logits < top_k_values[:, -1, None]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, 1)
        input_ids = torch.cat((input_ids, next_token), dim=1)
    print("\n========== GENERATION TEST ==========")
    print(tokenizer.decode(input_ids[0], skip_special_tokens=True))
    print("=====================================\n")
    model.train()



def train(model, tokenizer, dataset, validation_dataset, t, train_steps):
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t["learning_rate"],
        weight_decay=t.get("weight_decay", 0.0),
        fused=(DEVICE == "cuda"),
    )

    warmup_steps = min(t["warmup_steps"], train_steps)

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=max(1, warmup_steps),
    )

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, train_steps - warmup_steps),
        eta_min=t.get("min_lr", 0.0),
    )

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_steps],
    )

    gt = t.get("generation_test", {})
    tokens_seen = 0
    start_step = 0

    resume_from = t.get("resume_from")
    if resume_from:
        print(f"\nResuming from {resume_from}...")
        checkpoint = torch.load(resume_from, map_location="cpu", weights_only=False)
        raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        raw_model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        dataset.load_state_dict(checkpoint["dataset_state_dict"])
        start_step = checkpoint["step"]
        tokens_seen = checkpoint["tokens_seen"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        random.setstate(checkpoint["python_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        if DEVICE == "cuda" and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng_state"]])
        print(f"Resumed at step {start_step}/{train_steps}")
        print(f"Tokens seen: {tokens_seen / 1e9:.3f}B")

    interrupted = False

    def handle_interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous_handler = signal.signal(signal.SIGINT, handle_interrupt)

    try:
        for step in range(start_step, train_steps):
            start_time = time.time()
            optimizer.zero_grad()
            total_loss = 0.0

            for _ in range(t["gradient_accumulation_steps"]):
                x = next(dataset).to(DEVICE)
                tokens_seen += x.numel()
                if USE_AMP and USE_BF16:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        outputs = model(input_ids=x, labels=x)
                        loss = outputs.loss
                else:
                    outputs = model(input_ids=x, labels=x)
                    loss = outputs.loss
                (loss / t["gradient_accumulation_steps"]).backward()
                total_loss += loss.item()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            elapsed = time.time() - start_time
            current_lr = optimizer.param_groups[0]["lr"]
            avg_loss = total_loss / t["gradient_accumulation_steps"]

            if (step + 1) % t.get("log_every", 10) == 0:
                print(
                    f"Step {step + 1}/{train_steps}, "
                    f"Loss: {avg_loss:.4f}, "
                    f"Tokens: {tokens_seen / 1e9:.3f}B, "
                    f"LR: {current_lr:.2e}, "
                    f"Time: {elapsed:.2f}s"
                )

            if (step + 1) % t["eval_steps"] == 0:
                val_loss = evaluate(model, validation_dataset)
                print(f"[Validation] Loss: {val_loss:.4f}")
                if gt:
                    generation_test(model, tokenizer, gt)

            if (step + 1) % t["save_steps"] == 0:
                save_checkpoint(
                    Path(t["checkpoint_dir"]) / f"checkpoint_{step + 1}.pth",
                    model, optimizer, scheduler, dataset, step + 1, tokens_seen,
                )
                save_checkpoint(
                    Path(t["checkpoint_dir"]) / "checkpoint_latest.pth",
                    model, optimizer, scheduler, dataset, step + 1, tokens_seen,
                )

            if interrupted:
                print("[EasyLLM] Saving interruption checkpoint...")
                save_checkpoint(
                    Path(t["checkpoint_dir"]) / "checkpoint_latest.pth",
                    model, optimizer, scheduler, dataset, step + 1, tokens_seen,
                )
                print("[EasyLLM] Training interrupted safely.")
                break

    finally:
        signal.signal(signal.SIGINT, previous_handler)

    if interrupted:
        print("[EasyLLM] Resume using checkpoint_latest.pth")
        return

    print("\nTraining complete!")

    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw_model.config.use_cache = True
    model_output_dir = Path(t["model_output_dir"])
    raw_model.save_pretrained(model_output_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_output_dir)
    with open(model_output_dir / "training_config.json", "w") as f:
        json.dump(
            {
                "learning_rate": t["learning_rate"],
                "batch_size": t["batch_size"],
                "gradient_accumulation_steps": t["gradient_accumulation_steps"],
                "train_steps": train_steps,
                "tokens_seen": tokens_seen,
            },
            f,
            indent=4,
        )
    save_checkpoint(
        Path(t["checkpoint_dir"]) / "checkpoint_latest.pth",
        model, optimizer, scheduler, dataset, train_steps, tokens_seen,
    )



def main():
    parser = argparse.ArgumentParser(
        description="Pretrain the EasyLLM from the sharded token dataset."
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs"),
                        help="Directory containing model.yaml, training.yaml, data.yaml.")
    parser.add_argument("--resume-from", type=Path, default=None,
                        help="Path to a checkpoint to resume from.")
    args = parser.parse_args()

    configs = load_configs(args.config_dir)
    model_cfg = configs["model"]
    t = configs["training"]
    data_cfg = configs["data"]

    if args.resume_from:
        t = dict(t)
        t["resume_from"] = str(args.resume_from)

    checkpoint_dir = Path(t.get("checkpoint_dir", "./checkpoints"))
    model_output_dir = Path(t.get("model_output_dir", "./models/EasyLLM-output"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model_output_dir.mkdir(parents=True, exist_ok=True)

    global USE_AMP
    USE_AMP = t.get("precision", "") == "bf16" and DEVICE == "cuda"
    if USE_AMP and not USE_BF16:
        raise RuntimeError("BF16 requested, but this GPU does not support BF16.")

    print(f"Device: {DEVICE}")
    print(f"BF16: {USE_BF16}")
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(data_cfg["tokenizer"]["path"])
    if len(tokenizer) != model_cfg["vocab_size"]:
        raise ValueError(
            f"Tokenizer has {len(tokenizer)} tokens, expected {model_cfg['vocab_size']}"
        )
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer is missing BOS or EOS token IDs")
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer is missing its PAD token")
    print(f"Tokenizer loaded: {len(tokenizer)} tokens")
    print(f"BOS: {tokenizer.bos_token_id}")
    print(f"EOS: {tokenizer.eos_token_id}")
    print(f"PAD: {tokenizer.pad_token_id}")

    manifest_path = Path(data_cfg["output"]["manifest"])
    max_len = model_cfg["max_position_embeddings"]
    batch_size = t["batch_size"]
    accumulation_steps = t["gradient_accumulation_steps"]

    tokens_per_step = batch_size * accumulation_steps * max_len

    total_train_tokens = get_split_token_count(
        manifest_path, "train"
    )

    dataset_steps = total_train_tokens // tokens_per_step

    configured_max_steps = int(t.get("max_steps", 0))

    if configured_max_steps > 0:
        train_steps = min(configured_max_steps, dataset_steps)
    else:
        train_steps = dataset_steps

    if train_steps <= 0:
        raise ValueError("Training dataset is too small for one complete optimizer step.")

    print(f"\nTraining configuration:")
    print(f"  Training tokens: {total_train_tokens:,}")
    print(f"  Tokens per step: {tokens_per_step:,}")
    print(f"  Maximum training steps: {train_steps:,}")
    print(f"  Tokens processed: {train_steps * tokens_per_step:,}")
    print(f"  Dataset coverage: {train_steps * tokens_per_step / total_train_tokens:.2%}\n")

    train_dataset = ShardedTokenLoader(
        manifest_path, "train", max_len, batch_size,
        seed=t.get("seed", 42)
    )

    validation_dataset = ShardedTokenLoader(
        manifest_path, "validation", max_len, batch_size,
        seed=t.get("seed", 42) + 1
    )

    model = create_model(tokenizer, model_cfg).to(DEVICE)
    print(f"\nModel parameters: {count_parameters(model) / 1e6:.2f}M")

    if t.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()

    if t.get("use_compile", False):
        model = torch.compile(model, mode="max-autotune-no-cudagraphs")

    train(model, tokenizer, train_dataset, validation_dataset, t, train_steps)


if __name__ == "__main__":
    main()

