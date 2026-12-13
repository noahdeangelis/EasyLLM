#!/usr/bin/env python3
"""
Stream, tokenize, and shard pretraining data from configs/data.yaml.

This script streams each configured dataset directly from Hugging Face, tokenizes
documents on the fly, and mixes them according to the mixture weights. The weights
are token proportions (NOT document proportions): each category contributes
`weight * target` tokens to the output.

It runs until the target token count is reached, then writes the token stream to
binary shards of the configured size. The train split gets
`training.target_tokens` tokens. The validation split gets an *extra*
`splitting.validation * target_tokens` tokens written to its own folder with its own
shards (the split allocates more tokens; it does not divide the training set).

Everything is driven by the YAML so the pipeline can be reconfigured by editing
data.yaml (datasets, mixture weights, processing, tokenization, splitting, sharding).

Usage:
    .venv/bin/python scripts/download_data.py
    .venv/bin/python scripts/download_data.py --config configs/data.yaml --force
    .venv/bin/python scripts/download_data.py --validate-only

Notes:
    - Streaming sources cannot seek, so an in-progress split restarts from the
      beginning on resume. Completed splits are skipped (skip_completed).
    - Deduplication is approximate for streaming data: it keeps a bounded set of
      document hashes (see processing.dedup_max).
    - Tokenization is single-process for correctness/simplicity;
      tokenization.workers is read but not currently parallelized.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import yaml
from datasets import load_dataset
from tokenizers import Tokenizer
from tqdm import tqdm


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

MEM_LOG_PATH = Path("logs/memory.log")  # CSV, one row every MEM_LOG_EVERY_SECONDS
MEM_LOG_EVERY_SECONDS = 30
RELEASE_MEMORY = True  # safety net: periodically hand freed native memory back to the OS

try:
    _libc = ctypes.CDLL("libc.so.6")
except OSError:
    _libc = None


def rss_mb() -> float:
    """Current resident set size (RSS) of this process in MB (Linux)."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def peak_rss_mb() -> float:
    """Highest RSS this process has reached so far, in MB (Linux reports KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def arrow_mb() -> float:
    """Memory currently allocated by Apache Arrow (used by Hugging Face streaming)."""
    try:
        import pyarrow as pa
        return pa.total_allocated_bytes() / (1024 * 1024)
    except Exception:
        return -1.0


def release_memory() -> None:
    """Ask glibc and Arrow to return freed memory to the OS."""
    if _libc is not None:
        try:
            _libc.malloc_trim(0)
        except AttributeError:
            pass
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:
        pass


class MemoryLogger:
    """Appends a CSV row to a log file every few seconds so memory can be reviewed later."""

    def __init__(self, path: Path, every_seconds: float, split: str, categories: List[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.every = every_seconds
        self.split = split
        self.categories = categories
        self.t0 = time.monotonic()
        self.next_at = self.t0  # log immediately on the first call
        if not self.path.exists() or self.path.stat().st_size == 0:
            cols = ["time_utc", "split", "elapsed_min", "tokens_written", "percent",
                    "rss_mb", "rss_after_release_mb", "peak_rss_mb", "arrow_mb"]
            cols += [f"{c}_tokens" for c in categories]
            self.path.write_text(",".join(cols) + "\n", encoding="utf-8")

    def maybe_log(self, tokens_written: int, total_tokens: int,
                  written: Dict[str, int]) -> Optional[float]:
        """Write a row if enough time has passed. Returns RSS in MB when it logged."""
        now = time.monotonic()
        if now < self.next_at:
            return None
        self.next_at = now + self.every
        rss_before = rss_mb()
        if RELEASE_MEMORY:
            release_memory()
        rss_after = rss_mb()
        row = [
            utc_now(), self.split, f"{(now - self.t0) / 60:.1f}", str(tokens_written),
            f"{100 * tokens_written / total_tokens:.3f}", f"{rss_before:.0f}",
            f"{rss_after:.0f}", f"{peak_rss_mb():.0f}", f"{arrow_mb():.0f}",
        ]
        row += [str(written[c]) for c in self.categories]
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(",".join(row) + "\n")
        return rss_after


def load_config(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("The YAML root must be a mapping/object.")
    return config


def resolve_mixture(config: Dict[str, Any]):
    """Resolve the active categories, their datasets, and normalized weights.

    Returns:
        categories: ordered list of active (enabled, non-empty) category names.
        datasets_by_category: category -> list of enabled dataset configs (yaml order).
        weights: category -> weight normalized so the sum is 1.0.
    """
    cat_cfg = config.get("mixture", {}).get("categories", {})
    if not isinstance(cat_cfg, dict):
        raise ValueError("'mixture.categories' must be a mapping.")
    datasets = [
        d for d in config.get("datasets", []) if isinstance(d, dict) and d.get("enabled", True)
    ]

    # Validate that every enabled dataset references a defined, enabled category.
    for d in datasets:
        cat = d.get("category")
        if not cat:
            raise ValueError(f"Dataset '{d.get('name')}' has no 'category'.")
        if cat not in cat_cfg:
            raise ValueError(f"Dataset '{d.get('name')}' references unknown category '{cat}'.")
        if not cat_cfg[cat].get("enabled", True):
            raise ValueError(f"Dataset '{d.get('name')}' uses disabled category '{cat}'.")

    datasets_by_category: Dict[str, list] = {c: [] for c in cat_cfg}
    for d in datasets:
        datasets_by_category[d["category"]].append(d)

    categories: List[str] = []
    weights: Dict[str, float] = {}
    for cat, cfg in cat_cfg.items():
        if not isinstance(cfg, dict) or not cfg.get("enabled", True):
            continue
        members = datasets_by_category[cat]
        if not members:
            raise ValueError(f"Category '{cat}' is enabled but has no enabled datasets.")
        categories.append(cat)
        weights[cat] = float(cfg.get("weight", 0.0))

    total_weight = sum(weights.values())
    if total_weight <= 0:
        raise ValueError("Sum of enabled category weights must be positive.")
    weights = {c: w / total_weight for c, w in weights.items()}

    return categories, datasets_by_category, weights


def compute_quotas(categories: List[str], weights: Dict[str, float], total: int) -> Dict[str, int]:
    """Allocate `total` tokens across categories by weight (largest remainder)."""
    raw = {c: weights[c] * total for c in categories}
    quotas = {c: int(math.floor(raw[c])) for c in categories}
    remainder = total - sum(quotas.values())
    ordered = sorted(categories, key=lambda c: raw[c] - quotas[c], reverse=True)
    for c in ordered:
        if remainder <= 0:
            break
        quotas[c] += 1
        remainder -= 1
    return quotas


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_hf_stream(dataset_cfg: Dict[str, Any], streaming: bool = True):
    """Build a (streaming) Hugging Face dataset from a dataset config entry."""
    source = dataset_cfg.get("source", {})
    if source.get("type", "huggingface") != "huggingface":
        raise ValueError(
            f"Dataset '{dataset_cfg.get('name')}' uses unsupported source type "
            f"{source.get('type')!r}. This script currently supports 'huggingface'."
        )
    repository = source.get("repository")
    if not repository:
        raise ValueError(
            f"Dataset '{dataset_cfg.get('name')}' is missing source.repository."
        )

    kwargs: Dict[str, Any] = {
        "split": source.get("split", "train"),
        "streaming": streaming,
    }
    if source.get("revision"):
        kwargs["revision"] = source["revision"]
    if source.get("data_dir"):
        kwargs["data_dir"] = source["data_dir"]

    token = os.environ.get("HF_TOKEN")
    if token:
        kwargs["token"] = token

    config_name = source.get("config")
    if config_name:
        return load_dataset(repository, config_name, **kwargs)
    return load_dataset(repository, **kwargs)


def dataset_documents(
    dataset_cfg: Dict[str, Any],
    tokenizer: Tokenizer,
    add_bos: bool,
    add_eos: bool,
    eos_id: int,
    bos_id: int,
    global_processing: Dict[str, Any],
    project_seed: int,
) -> Iterator[List[int]]:
    """Yield token-id lists (one per document, with optional BOS/EOS) for a dataset."""
    ds = build_hf_stream(dataset_cfg, streaming=True)

    shuffle_buffer = int(global_processing.get("shuffle_buffer") or 0)
    if shuffle_buffer > 1:
        ds = ds.shuffle(seed=project_seed, buffer_size=shuffle_buffer)

    processing = dataset_cfg.get("processing", {})
    download = dataset_cfg.get("download", {})
    text_column = processing.get("text_column", "text")
    min_characters = processing.get("min_characters")
    remove_empty = processing.get(
        "remove_empty", global_processing.get("remove_empty_documents", True)
    )
    dedup = processing.get(
        "deduplicate", global_processing.get("remove_duplicates", False)
    )
    dedup_max = int(global_processing.get("dedup_max", 1_000_000))
    normalize = bool(global_processing.get("normalize_whitespace", False))
    max_samples = download.get("max_samples")
    if max_samples is not None:
        max_samples = int(max_samples)

    dedup_set: Optional[set] = set() if dedup else None
    seen = 0
    for row in ds:
        text = row.get(text_column)
        if not isinstance(text, str):
            continue
        if normalize:
            text = normalize_whitespace(text)
        if remove_empty and not text:
            continue
        if min_characters is not None and len(text) < min_characters:
            continue
        if dedup:
            h = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)
            if h in dedup_set:
                continue
            if len(dedup_set) < dedup_max:
                dedup_set.add(h)

        enc = tokenizer.encode(text, add_special_tokens=False)
        tokens = list(enc.ids)
        if add_bos:
            tokens.insert(0, bos_id)
        if add_eos:
            tokens.append(eos_id)
        yield tokens

        seen += 1
        if max_samples is not None and seen >= max_samples:
            break


def category_documents(
    dataset_cfgs: List[Dict[str, Any]],
    tokenizer: Tokenizer,
    add_bos: bool,
    add_eos: bool,
    eos_id: int,
    bos_id: int,
    global_processing: Dict[str, Any],
    project_seed: int,
) -> Iterator[List[int]]:
    """Yield document token lists for a category (concatenating its datasets)."""
    for dataset_cfg in dataset_cfgs:
        yield from dataset_documents(
            dataset_cfg, tokenizer, add_bos, add_eos, eos_id, bos_id,
            global_processing, project_seed,
        )


class ShardWriter:
    """Writes token ids to .npy shards of a fixed size, appending as tokens arrive."""

    def __init__(self, out_dir: Path, tokens_per_shard: int):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tokens_per_shard = int(tokens_per_shard)
        self.shard_index = 0
        self.pos = 0
        self.arr = np.empty(self.tokens_per_shard, dtype=np.uint32)

    def _path(self) -> Path:
        return self.out_dir / f"shard_{self.shard_index:06d}.npy"

    def write_tokens(self, tokens: List[int]) -> None:
        """Append tokens, finalizing shards as they fill up (handles boundary splits)."""
        while tokens:
            need = self.tokens_per_shard - self.pos
            if len(tokens) <= need:
                self.arr[self.pos:self.pos + len(tokens)] = np.asarray(tokens, dtype=np.uint32)
                self.pos += len(tokens)
                tokens = []
            else:
                self.arr[self.pos:self.pos + need] = np.asarray(tokens[:need], dtype=np.uint32)
                self.pos = self.tokens_per_shard
                np.save(self._path(), self.arr)
                self.shard_index += 1
                self.pos = 0
                self.arr = np.empty(self.tokens_per_shard, dtype=np.uint32)
                tokens = tokens[need:]

    def finalize(self) -> int:
        """Write the trailing partial shard. Returns the total number of shards."""
        if self.pos > 0:
            np.save(self._path(), self.arr[: self.pos])
            self.shard_index += 1
            self.pos = 0
        return self.shard_index


def _progress_path(out_dir: Path) -> Path:
    return out_dir / ".progress.json"


def _write_progress(out_dir: Path, status: str, total_tokens: int, shard_index: int,
                    extra: Optional[Dict[str, Any]] = None) -> None:
    payload: Dict[str, Any] = {
        "status": status,
        "total_tokens": total_tokens,
        "shard_index": shard_index,
        "last_updated": utc_now(),
    }
    if extra:
        payload.update(extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = _progress_path(out_dir).with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    tmp.replace(_progress_path(out_dir))


def _clean_split(out_dir: Path) -> None:
    """Remove existing shards/progress for a split so it starts fresh."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in out_dir.glob("*.npy"):
        path.unlink(missing_ok=True)
    _progress_path(out_dir).unlink(missing_ok=True)


def fast_forward_streams(streams: Dict[str, Iterator[List[int]]], quotas: Dict[str, int]) -> None:
    """
    Used when train is not produced in this run (already completed, or --split
    validation) so validation starts after the train documents instead of replaying them.
    """
    for c, target in quotas.items():
        skipped = 0
        while skipped < target:
            try:
                skipped += len(next(streams[c]))
            except StopIteration:
                raise RuntimeError(
                    f"Cannot fast-forward '{c}': only {skipped:,}/{target:,} tokens available."
                )
        print(f"[STREAM] fast-forwarded {c}: {skipped:,} tokens skipped.", flush=True)


def process_split(
    split_name: str,
    total_tokens: int,
    categories: List[str],
    datasets_by_category: Dict[str, list],
    weights: Dict[str, float],
    tokenizer: Tokenizer,
    add_bos: bool,
    add_eos: bool,
    eos_id: int,
    bos_id: int,
    global_processing: Dict[str, Any],
    project_seed: int,
    tokens_per_shard: int,
    processed_dir: Path,
    force: bool,
    skip_completed: bool,
    streams: Optional[Dict[str, Iterator[List[int]]]] = None,
    skip_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Stream + tokenize one split until `total_tokens` tokens are written to shards."""
    out_dir = processed_dir / split_name

    if skip_completed and not force and _progress_path(out_dir).exists():
        try:
            prog = json.loads(_progress_path(out_dir).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prog = {}
        if prog.get("status") == "completed":
            print(f"\n[SKIP] {split_name}: already completed.")
            return {
                "total_tokens": total_tokens,
                "skipped": True,
                "shards": [
                    {"index": i, "path": str(p), "tokens": None}
                    for i, p in enumerate(sorted(out_dir.glob("shard_*.npy")))
                ],
            }

    # In-progress splits restart from the beginning (streaming sources cannot seek).
    _clean_split(out_dir)

    quotas = compute_quotas(categories, weights, total_tokens)
    print(f"\n[{split_name}] target tokens: {total_tokens:,}")
    for c in categories:
        print(f"  {c}: quota {quotas[c]:,}  (weight {weights[c]:.4f})")

    if streams is None:
        streams = {
            c: iter(
                category_documents(
                    datasets_by_category[c], tokenizer, add_bos, add_eos, eos_id, bos_id,
                    global_processing, project_seed,
                )
            )
            for c in categories
        }

    if skip_tokens:
        print(f"\n[STREAM] fast-forwarding past {skip_tokens:,} train tokens "
              f"(this takes about as long as tokenizing them)...", flush=True)
        fast_forward_streams(streams, compute_quotas(categories, weights, skip_tokens))

    written = {c: 0 for c in categories}
    exhausted = {c: False for c in categories}
    total_written = 0
    writer = ShardWriter(out_dir, tokens_per_shard)
    memlog = MemoryLogger(MEM_LOG_PATH, MEM_LOG_EVERY_SECONDS, split_name, categories)

    _write_progress(out_dir, "in_progress", total_tokens, 0)

    pbar = tqdm(total=total_tokens, desc=split_name, unit="tok", dynamic_ncols=True)
    try:
        while total_written < total_tokens:
            candidates = [c for c in categories if written[c] < quotas[c] and not exhausted[c]]
            if not candidates:
                raise RuntimeError(
                    f"{split_name}: all category streams exhausted before reaching "
                    f"{total_tokens:,} tokens."
                )
            frac = total_written / total_tokens
            # Pick the category most behind its proportional ideal (balanced mixing).
            best = max(candidates, key=lambda c: (quotas[c] * frac) - written[c])
            try:
                tokens = next(streams[best])
            except StopIteration:
                exhausted[best] = True
                continue
            if total_written + len(tokens) > total_tokens:
                tokens = tokens[: total_tokens - total_written]
            if not tokens:
                continue
            writer.write_tokens(tokens)
            total_written += len(tokens)
            written[best] += len(tokens)
            pbar.update(len(tokens))
            _write_progress(out_dir, "in_progress", total_tokens, writer.shard_index)

            current_rss = memlog.maybe_log(total_written, total_tokens, written)
            if current_rss is not None:
                pbar.set_postfix(rss=f"{current_rss:,.0f}MB")
        pbar.close()
    except KeyboardInterrupt:
        pbar.close()
        _write_progress(out_dir, "interrupted", total_tokens, writer.shard_index)
        print(f"\n[INTERRUPTED] {split_name}: kept {total_written:,}/{total_tokens:,} tokens.")
        raise
    except Exception as exc:
        pbar.close()
        _write_progress(out_dir, "failed", total_tokens, writer.shard_index, {"error": repr(exc)})
        raise

    shard_count = writer.finalize()
    _write_progress(out_dir, "completed", total_tokens, shard_count)

    shards = [
        {"index": i, "path": str(out_dir / f"shard_{i:06d}.npy"), "tokens": None}
        for i in range(shard_count)
    ]
    print(f"[DONE] {split_name}: {total_written:,} tokens in {shard_count} shards -> {out_dir}")
    return {
        "total_tokens": total_tokens,
        "skipped": False,
        "categories": {c: written[c] for c in categories},
        "shards": shards,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stream, tokenize, and shard pretraining data from configs/data.yaml."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"),
                        help="Path to the data YAML configuration.")
    parser.add_argument("--force", action="store_true",
                        help="Force re-run of all splits (delete existing shards).")
    parser.add_argument("--validate-only", action="store_true",
                        help="Validate configuration without running the pipeline.")
    parser.add_argument("--split", action="append",
                        help="Only process this split (train/validation). Can repeat.")
    args = parser.parse_args()

    try:
        config = load_config(args.config)

        #
        # Tokenizer
        #
        tokenizer_cfg = config.get("tokenizer", {})
        tokenizer_path = Path(tokenizer_cfg.get("path", "./tokenizer/easyllm-tokenizer/tokenizer.json")).expanduser()
        if tokenizer_path.is_dir():
            tokenizer_path = tokenizer_path / "tokenizer.json"
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

        add_bos = bool(tokenizer_cfg.get("add_bos", False))
        add_eos = bool(tokenizer_cfg.get("add_eos", True))
        eos_id = tokenizer.token_to_id("<|end_of_text|>")
        bos_id = tokenizer.token_to_id("<|begin_of_text|>")
        if eos_id is None:
            raise ValueError("Tokenizer is missing the '<|end_of_text|>' token.")
        if add_bos and bos_id is None:
            raise ValueError("Tokenizer is missing the '<|begin_of_text|>' token but add_bos is true.")

        #
        # Mixture / datasets / targets
        #
        categories, datasets_by_category, weights = resolve_mixture(config)

        target_tokens = int(config.get("training", {}).get("target_tokens", 0))
        if target_tokens <= 0:
            raise ValueError("training.target_tokens must be a positive integer.")

        splitting = config.get("splitting", {})
        val_fraction = float(splitting.get("validation", 0.0))
        splits = [
            ("train", target_tokens),
            ("validation", int(val_fraction * target_tokens)),
        ]
        if args.split:
            wanted = set(args.split)
            splits = [(name, total) for name, total in splits if name in wanted]

        sharding = config.get("sharding", {})
        tokens_per_shard = int(sharding.get("tokens_per_shard", 1_000_000))
        if tokens_per_shard < 1:
            raise ValueError("sharding.tokens_per_shard must be a positive integer.")

        processed_dir = Path(config.get("output", {}).get("processed_dir", "./data/processed")).expanduser()
        manifest_path = Path(config.get("output", {}).get("manifest", "./data/manifest.json")).expanduser()
        global_processing = config.get("processing", {})
        project_seed = int(config.get("project", {}).get("seed", 42))

        pipeline = config.get("pipeline", {})
        skip_completed = bool(pipeline.get("skip_completed", True))

        #
        # Validate / print plan
        #
        print("EasyLLM DATA DOWNLOADER (stream + tokenize + shard)")
        print(f"Config: {args.config}")
        print(f"Tokenizer: {tokenizer_path} (vocab {tokenizer.get_vocab_size():,})")
        print(f"Train target: {target_tokens:,} tokens")
        print(f"Validation extra: {int(val_fraction * target_tokens):,} tokens (splitting.validation={val_fraction})")
        print(f"Shards: {tokens_per_shard:,} tokens each -> {processed_dir}")
        print("Mixture (token proportions):")
        for c in categories:
            print(f"  {c}: weight={weights[c]:.4f}  datasets={', '.join(d['name'] for d in datasets_by_category[c])}")
        print(f"Memory log: {MEM_LOG_PATH} (every {MEM_LOG_EVERY_SECONDS}s)")

        if args.validate_only:
            print("\nConfiguration validation passed.")
            return 0

        disabled = [k for k in ("download", "process", "tokenize", "shard") if not pipeline.get(k, True)]
        if disabled:
            print(f"\nPipeline stages disabled in config ({', '.join(disabled)}); nothing to do.")
            return 0

        #
        # Run
        #
        shared_streams = {
            c: iter(
                category_documents(
                    datasets_by_category[c], tokenizer, add_bos, add_eos, eos_id, bos_id,
                    global_processing, project_seed,
                )
            )
            for c in categories
        }
        train_consumed = False  # True once train has pulled its documents in THIS run

        results: Dict[str, Any] = {}
        for split_name, total_tokens in splits:
            if total_tokens <= 0:
                print(f"\n[SKIP] {split_name}: 0 tokens configured.")
                continue
            results[split_name] = process_split(
                split_name=split_name,
                total_tokens=total_tokens,
                categories=categories,
                datasets_by_category=datasets_by_category,
                weights=weights,
                tokenizer=tokenizer,
                add_bos=add_bos,
                add_eos=add_eos,
                eos_id=eos_id,
                bos_id=bos_id,
                global_processing=global_processing,
                project_seed=project_seed,
                tokens_per_shard=tokens_per_shard,
                processed_dir=processed_dir,
                force=args.force,
                skip_completed=skip_completed,
                streams=shared_streams,
                # Validation must start after the train documents. If train did not run
                # in this process, skip past them first.
                skip_tokens=(target_tokens if split_name != "train" and not train_consumed else None),
            )
            if split_name == "train" and not results[split_name].get("skipped"):
                train_consumed = True

        #
        # Verify + manifest
        #
        verify = bool(pipeline.get("verify_downloads", True))
        if verify:
            for split_name, result in results.items():
                if result.get("skipped"):
                    continue
                for shard in result["shards"]:
                    path = Path(shard["path"])
                    if not path.is_file():
                        raise RuntimeError(f"Missing shard: {path}")
                    shard["tokens"] = int(np.load(path).shape[0])

        manifest = {
            "created_at": utc_now(),
            "config": str(args.config),
            "target_tokens": target_tokens,
            "validation_fraction": val_fraction,
            "tokens_per_shard": tokens_per_shard,
            "splits": results,
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)

        print(f"\nManifest written to {manifest_path}")
        print("All done.")
        return 0

    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"[FATAL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())