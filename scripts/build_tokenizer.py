#!/usr/bin/env python3

import argparse
import json
import os
import random
import shutil
from pathlib import Path
from datetime import datetime, timezone

import yaml
from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from tqdm import tqdm


SPECIAL_TOKENS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|pad|>",
    "<|unk|>",
    "<|im_start|>",
    "<|im_sep|>",
    "<|im_end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool|>",
]


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_stream(dataset, seed, buffer_size):
    source = dataset["source"]

    kwargs = {
        "split": source.get("split", "train"),
        "streaming": True,
    }

    if source.get("revision"):
        kwargs["revision"] = source["revision"]

    if source.get("data_dir"):
        kwargs["data_dir"] = source["data_dir"]

    if os.getenv("HF_TOKEN"):
        kwargs["token"] = os.environ["HF_TOKEN"]

    repo = source["repository"]
    config_name = source.get("config")

    if config_name:
        stream = load_dataset(repo, config_name, **kwargs)
    else:
        stream = load_dataset(repo, **kwargs)

    if buffer_size:
        stream = stream.shuffle(seed=seed, buffer_size=buffer_size)

    return stream


def allocate_budgets(datasets, categories, total_chars):
    active_categories = {dataset["category"] for dataset in datasets}

    total_weight = sum(categories[name]["weight"] for name in active_categories)

    if total_weight <= 0:
        raise ValueError("Invalid category weights.")

    category_budgets = {}

    for category in active_categories:
        weight = categories[category]["weight"]
        category_budgets[category] = int(total_chars * weight / total_weight)

    budgets = {}

    for category in active_categories:
        members = [d for d in datasets if d["category"] == category]

        each = category_budgets[category] // len(members)
        remainder = category_budgets[category] % len(members)

        for i, dataset in enumerate(members):
            budgets[dataset["name"]] = each + (i < remainder)

    return budgets


def sample_dataset(dataset, target_chars, output_dir, seed, shuffle_buffer, min_characters):
    name = dataset["name"]

    text_column = dataset.get("processing", {}).get("text_column", "text")

    output_path = output_dir / f"{name}.jsonl"

    print(f"\nSampling {name}")
    print(f"Target: {target_chars:,} characters")

    stream = load_stream(dataset, seed, shuffle_buffer)

    # Validate the configured text column.
    first = next(iter(stream), None)

    if first is None:
        raise ValueError(f"{name}: dataset is empty.")

    if text_column not in first:
        raise ValueError(f"{name}: column '{text_column}' not found. Available: {list(first.keys())}")

    # Recreate stream to avoid losing the first record.
    stream = load_stream(dataset, seed, shuffle_buffer)

    characters = 0
    documents = 0

    with open(output_path, "w", encoding="utf-8") as f:
        for row in tqdm(stream, desc=name, unit="docs"):
            text = row.get(text_column)

            if not isinstance(text, str):
                continue

            text = text.strip()

            if len(text) < min_characters:
                continue

            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

            characters += len(text)
            documents += 1

            if characters >= target_chars:
                break

    if documents == 0:
        raise ValueError(f"{name}: no usable documents found.")

    print(f"Collected {documents:,} documents")
    print(f"Collected {characters:,} characters")

    return output_path, documents, characters


def corpus_iterator(files):
    handles = [open(path, "r", encoding="utf-8") for path in files]

    try:
        active = list(range(len(handles)))

        while active:
            next_active = []

            for index in active:
                line = handles[index].readline()

                if not line:
                    continue

                try:
                    text = json.loads(line)["text"]
                except (json.JSONDecodeError, KeyError):
                    continue

                if text:
                    yield text
                    next_active.append(index)

            active = next_active

    finally:
        for handle in handles:
            handle.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    tokenizer_cfg = config["tokenizer"]
    build_cfg = tokenizer_cfg.get("build", {})
    output_dir = Path(tokenizer_cfg["path"])
    vocab_size = tokenizer_cfg.get("vocab_size", 32000)
    min_frequency = tokenizer_cfg.get("min_frequency", 2)
    total_chars = build_cfg.get("total_sample_chars", 20_000_000)
    seed = build_cfg.get("seed", 42)
    shuffle_buffer = build_cfg.get("shuffle_buffer", 10000)
    min_characters = config.get("processing", {}).get("min_characters", 1)
    datasets = [d for d in config["datasets"] if d.get("enabled", True)]
    
    categories = config["mixture"]["categories"]

    for dataset in datasets:
        category = dataset["category"]

        if category not in categories:
            raise ValueError(f"Missing category configuration: {category}")

        if not categories[category].get("enabled", True):
            raise ValueError(f"Dataset {dataset['name']} uses disabled category {category}")

    budgets = allocate_budgets(datasets, categories, total_chars)

    print("=" * 55)
    print("EasyLLM TOKENIZER BUILDER")
    print("=" * 55)

    print(f"Vocabulary: {vocab_size:,}")
    print(f"Sample budget: {total_chars:,} characters")
    print(f"Output: {output_dir}")

    for dataset in datasets:
        print(f"{dataset['name']}: {budgets[dataset['name']]:,} characters")

    if args.validate_only:
        print("\nConfiguration valid.")
        return

    if output_dir.exists():
        if not args.force:
            raise FileExistsError(f"{output_dir} already exists. Use --force to replace it.")

        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    sample_dir = output_dir / "_training_samples"

    sample_dir.mkdir(parents=True, exist_ok=True)

    sample_files = []
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "datasets": {},
    }

    #
    # SAMPLE DATASETS
    #

    for dataset in datasets:
        path, documents, characters = sample_dataset(
            dataset=dataset,
            target_chars=budgets[dataset["name"]],
            output_dir=sample_dir,
            seed=seed,
            shuffle_buffer=shuffle_buffer,
            min_characters=min_characters,
        )

        sample_files.append(path)

        manifest["datasets"][dataset["name"]] = {
            "category": dataset["category"],
            "documents": documents,
            "characters": characters,
        }

    with open(sample_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    #
    # BUILD TOKENIZER
    #

    print("\nTraining tokenizer...")

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)

    tokenizer.decoder = decoders.ByteLevel()

    special_tokens = tokenizer_cfg.get("special_tokens", SPECIAL_TOKENS)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train_from_iterator(corpus_iterator(sample_files), trainer=trainer)

    #
    # SAVE TOKENIZER
    #

    tokenizer.save(str(output_dir / "tokenizer.json"), pretty=True)

    bos = "<|begin_of_text|>"
    eos = "<|end_of_text|>"
    pad = "<|pad|>"
    unk = "<|unk|>"

    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 2048,
        "bos_token": bos,
        "eos_token": eos,
        "pad_token": pad,
        "unk_token": unk,
        "clean_up_tokenization_spaces": False,
        "add_bos_token": False,
        "add_eos_token": False,
    }

    special_tokens_map = {
        "bos_token": bos,
        "eos_token": eos,
        "pad_token": pad,
        "unk_token": unk,
        "additional_special_tokens": [t for t in special_tokens if t not in {bos, eos, pad, unk}],
    }

    for filename, data in [
        ("tokenizer_config.json", tokenizer_config),
        ("special_tokens_map.json", special_tokens_map),
    ]:
        with open(output_dir / filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    final_manifest = {
        **manifest,
        "tokenizer": {
            "algorithm": "byte_level_bpe",
            "requested_vocab_size": vocab_size,
            "actual_vocab_size": tokenizer.get_vocab_size(),
            "special_tokens": {
                token: tokenizer.token_to_id(token)
                for token in special_tokens
            },
        },
    }

    with open(output_dir / "tokenizer_manifest.json", "w", encoding="utf-8") as f:
        json.dump(final_manifest, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 55)
    print("TOKENIZER CREATED SUCCESSFULLY")
    print("=" * 55)

    print(f"Vocabulary: {tokenizer.get_vocab_size():,}")
    print(f"Location: {output_dir}")
    print(f"Samples: {sample_dir}")

    print("\nRemember:")
    print("- Verify tokenizer quality before full pretraining.")
    print("- Training samples can be deleted after verification.")
    print("- Chat tokens are reserved for future fine-tuning.")


if __name__ == "__main__":
    main()