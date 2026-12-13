# EasyLLM

## **Pretrain language models from scratch with simple YAML configuration.**

EasyLLM is a lightweight, yaml configured language model pretraining framework built with PyTorch and Hugging Face.

Configure your model architecture, training parameters, tokenizer and dataset mixture through just 3 YAML files. The training pipeline handles dataset streaming, processing, tokenization, sharding, checkpointing and model saving.

No complicated training scripts to write. Just configure and train.

The tokenizer is automatically built using your chosen data for your LLM, then for pretraining the datasets are streamed, automatically tokenized, then saved ready for use.

## Features

- **YAML Configuration** — Configure model architecture, training parameters and datasets without modifying the training scripts.
- **Custom Tokenizers** — Build your own BPE tokenizer using your selected training datasets.
- **Dataset Streaming** — Stream datasets directly from Hugging Face and tokenize without downloading entire datasets beforehand.
- **Dataset Mixtures** — Combine multiple datasets using configurable token-based proportions.
- **Token Sharding** — Process datasets into binary NumPy shards for efficient loading.
- **Memory-Mapped Loading** — Read token shards without loading the entire dataset into RAM.
- **Checkpointing** — Automatically save training checkpoints, optimizer states and RNG states.
- **Training Resumption** — Resume interrupted training from a saved checkpoint.
- **Flexible Architecture** — Configure model dimensions, attention heads, KV heads, vocabulary size and context length.
- **Mixed Precision** — Supports BF16 training on compatible NVIDIA GPUs.
- **Generation Testing** — Generate sample outputs during training to monitor model progress.

## Installation

Clone the repository:

```bash
git clone https://github.com/noahdeangelis/EasyLLM.git
cd EasyLLM
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

**Linux:**
```bash
source .venv/bin/activate
```

**Windows:**
```powershell .venv\Scripts\activate```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

EasyLLM uses three YAML configuration files.

### 1. Model Configuration

`configs/model.yaml`

Configure the model architecture and dimensions.

```yaml
model:
  name: my-model
  architecture: llama

  vocab_size: 32000
  hidden_size: 1024
  num_layers: 24
  num_attention_heads: 16
  num_key_value_heads: 4
  intermediate_size: 2816
  max_position_embeddings: 2048

  rope_theta: 10000
  rms_norm_eps: 0.00001
  tie_word_embeddings: true
```

These settings define the model's vocabulary, hidden dimensions, transformer layers, attention configuration and context length.

The current training implementation uses a Llama-style causal language model.

This example creates a ~300M model with a context of 2k

### 2. Training Configuration

`configs/training.yaml`

Configure the training process.

```yaml
training:
  seed: 42

  batch_size: 2
  gradient_accumulation_steps: 8

  learning_rate: 0.0003
  weight_decay: 0.1
  warmup_steps: 2000

  max_steps: 0
  save_steps: 10000
  eval_steps: 10000

  precision: bf16
  gradient_checkpointing: false

  min_lr: 0.00003

  log_every: 10
  use_compile: true

  checkpoint_dir: ./checkpoints
  model_output_dir: ./models/EasyLLM-output
  resume_from: null
```

The effective batch size is:

```text
batch_size × gradient_accumulation_steps
```

`max_steps` controls the maximum number of optimizer steps. Set it to `0` to use the entire available training dataset.

### 3. Dataset Configuration

`configs/data.yaml`

Configure your datasets, tokenizer, processing pipeline and dataset mixture.

Datasets are loaded directly from Hugging Face.

For example:

```yaml
datasets:
  - name: fineweb_edu

    enabled: true
    category: english

    source:
      type: huggingface
      repository: HuggingFaceFW/fineweb-edu
      config: sample-10BT
      split: train
      revision: main

    processing:
      text_column: text
      min_characters: 200
      remove_empty: true
      deduplicate: true

    download:
      streaming: true
      max_samples: null
```

You can define multiple datasets and group them into categories.

Category weights determine the proportion of training tokens allocated to each category.

For example:

```yaml
mixture:
  strategy: weighted
  shuffle: true
  seed: 42

  categories:
    english:
      weight: 0.75
      enabled: true

    mathematics:
      weight: 0.25
      enabled: true
```

This allocates approximately 75% of training tokens to English and 25% to mathematics.

## Training

The workflow consists of three main stages.

### 1. Build the Tokenizer

```bash
python scripts/build_tokenizer.py
```

The tokenizer builder samples text from your configured datasets and trains a BPE tokenizer.

The vocabulary size, sampling budget and minimum token frequency are configurable.

The tokenizer is saved to the location specified in `configs/data.yaml`.

### 2. Prepare the Dataset

```bash
python scripts/download_data.py
```

This pipeline:

1. Loads your configured Hugging Face datasets.
2. Streams and processes the documents.
3. Allocates tokens according to your dataset mixture.
4. Tokenizes the text.
5. Creates the training and validation datasets (Validation data is collected separately from the training data as a continuation of the datasets. The configured validation percentage determines the additional number of tokens collected relative to the training token target.). 
6. Writes tokenized data into binary NumPy shards.
7. Generates a dataset manifest.

The default configuration uses a 99% training and 1% validation split.

### 3. Start Pretraining

```bash
python scripts/pretrain.py
```

EasyLLM initializes the model using your configuration and begins pretraining.

Training automatically handles:

- Optimizer and learning rate scheduling.
- Gradient accumulation.
- Mixed precision.
- Periodic evaluation.
- Checkpoint saving.
- Generation testing.
- Final model export.

The trained model and tokenizer are saved to your configured output directory.

## Resuming Training

EasyLLM supports resuming training from saved checkpoints.

To resume from the latest checkpoint:

```bash
python scripts/pretrain.py --resume-from checkpoints/checkpoint_latest.pth
```

Checkpoints preserve model weights, optimizer state, scheduler state, dataset position and random number generator states.

This allows training to continue after interruptions without restarting from the beginning.

## Tokenizer Testing

EasyLLM includes a small browser-based tokenizer viewer.

Start it using:

```bash
python scripts/test_tokenizer.py
```

By default, it starts a local server on port `1234`.

Open `http://localhost:1234` in your browser to inspect tokenization and decode token sequences.

It shows colored boxes behind each token to visualise your tokenizer.

## Requirements

- Python
- PyTorch
- Transformers
- Hugging Face Datasets
- Hugging Face Hub
- NumPy
- PyYAML
- Tokenizers
- tqdm

A CUDA-compatible NVIDIA GPU is recommended for practical pretraining performance. BF16 requires compatible GPU hardware.

## License

MIT License.