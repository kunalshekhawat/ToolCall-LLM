# ToolCall-LLM

Fine-tuning **Qwen2.5-0.5B-Instruct** for **function (tool) calling** with **LoRA** and **QLoRA** (parameter-efficient fine-tuning), trained on Salesforce's **xLAM-60k** dataset and evaluated on the **Berkeley Function Calling Leaderboard (BFCL V4)**.

> **Headline result:** LoRA improves BFCL AST accuracy from **55.8% to 70.7%** over the prompt-only baseline (1,000 questions). QLoRA reaches **69.3%** at roughly half the inference memory (**0.6 vs 1.1 GiB**). The whole project was trained on a single 4 GB consumer GPU (GTX 1650).

---

## Table of contents

- [Results](#results)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Datasets and models](#datasets-and-models)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Hardware and runtime](#hardware-and-runtime)
- [Known limitations](#known-limitations)
- [References](#references)

---

## Results

**Evaluation scope:** four non-live, single-turn Python categories of BFCL V4, scored with BFCL's AST checker: `simple_python` (400), `multiple` (200), `parallel` (200), `parallel_multiple` (200), for **1,000 questions** in total. This is not the full BFCL leaderboard score: Java/JavaScript, live, irrelevance-detection and multi-turn categories are not covered.

### Overall

| Model | Precision | AST accuracy | Correct / 1000 | Valid output rate | Avg. latency | Peak VRAM |
|---|---|---|---|---|---|---|
| Baseline (prompt only) | bf16/fp16 | 55.8% | 558 | 98.5% | 4.17 s | 1.06 GiB |
| **LoRA** | bf16/fp16 | **70.7%** | 707 | 99.1% | 5.19 s | 1.10 GiB |
| Baseline-4bit (prompt only) | NF4 | 30.8% | 308 | 65.4% | 4.26 s | 0.57 GiB |
| **QLoRA** | NF4 | **69.3%** | 693 | 99.5% | 6.19 s | 0.60 GiB |

### Per category (AST accuracy)

| Category | Baseline | LoRA | Gain | Baseline-4bit | QLoRA | Gain |
|---|---|---|---|---|---|---|
| simple_python | 69.25% | 79.25% | +10.0 | 51.25% | 78.0% | +26.8 |
| multiple | 53.0% | 80.0% | +27.0 | 9.0% | 76.5% | +67.5 |
| parallel | 53.0% | 64.5% | +11.5 | 33.5% | 63.0% | +29.5 |
| parallel_multiple | 34.5% | 50.5% | +16.0 | 9.0% | 51.0% | +42.0 |
| **Overall** | 55.8% | 70.7% | **+14.9** | 30.8% | 69.3% | **+38.5** |

### Key takeaways

1. **Fine-tuning improves the calls themselves, not just the format.** The bf16 baseline already produces parseable output 98.5% of the time, so the +14.9-point gain from LoRA comes from choosing the right function and arguments. The largest jump is in `multiple` (+27 points), where the model must pick the correct function among several candidates.
2. **4-bit quantization badly hurts a 0.5B model, and QLoRA recovers it.** With the same prompt, 4-bit quantization drops valid output from 98.5% to 65.4% and accuracy from 55.8% to 30.8%. QLoRA fine-tuning restores valid output to 99.5% and accuracy to 69.3%.
3. **LoRA vs QLoRA is a trade-off, not a winner.** The 1.4-point gap (14 questions) is within the noise of a 1,000-question benchmark (about 1.5 points standard error). QLoRA uses about 45% less inference VRAM but is about 19% slower per request in this setup.

### Evaluation notes

- **Decoding:** greedy, `max_new_tokens=512`, batch size 1. Latency and VRAM are measured with the adapter loaded but not merged, so they include adapter overhead.
- **Prompting:** all models see the same system prompt and the BFCL function schemas, and must return a JSON array of `{"name": ..., "arguments": {...}}` objects (see `common.py`).
- **Parser:** the baselines are scored with a lenient parser that strips ```` ```json ```` fences, extracts a JSON array from surrounding text, and wraps a single object in a list (386 of the 1,000 baseline outputs were code-fenced). The LoRA and QLoRA numbers were produced with a strict parser, which can only score equal or lower, so the comparison errs against the fine-tuned models. The parser never repairs wrong function names or arguments.
- **Why Baseline-4bit scores so low:** in the `multiple` category, 149 of 200 outputs were unparsable. The ones inspected used the wrong schema (`["function_name", {...}]` instead of `[{"name": ..., "arguments": ...}]`) and often invented argument wrappers. This is a real instruction-following failure of the quantized model, so the strict output schema was kept.
- Raw model outputs for the baseline runs are in `logs/` (one `.jsonl` file per category) so every score can be audited.

---

## How it works

```
xLAM-60k  ->  normalize tool schemas  ->  prompt/completion pairs  ->  SFT (LoRA / QLoRA)  ->  adapter
                                                                                                  |
BFCL V4 questions  ->  same prompt template  ->  greedy generation  ->  parse JSON  ->  BFCL AST checker  ->  accuracy
```

**Training (`train.py`)**

- xLAM-60k is shuffled with a fixed seed, de-duplicated by query, filtered to examples that fit in 1,024 tokens, and split into train and validation sets.
- xLAM tool definitions are converted to BFCL-style schemas (`type: dict`, `properties`, `required`, with `str -> string`, `int -> integer`, and so on).
- Loss is computed on the assistant's answer only (`completion_only_loss=True`), and the chat template teaches the model to stop with the end-of-turn token.
- The same prompt builder (`common.py`) is used for training and evaluation, so there is no train/test prompt mismatch.

**Default training configuration** (see `train.py` for the source of truth)

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 (`--rank`, alpha = 2x rank) |
| Target modules | `all-linear` |
| QLoRA quantization | NF4, double quantization, bf16/fp16 compute |
| Learning rate / schedule | 2e-4, cosine |
| Batch size | 2 per device x 4 gradient accumulation steps |
| Epochs / samples | 2 / 5,000 train + 500 validation (`--epochs`, `--samples`) |
| Max sequence length | 1,024 |
| Optimizer | 8-bit AdamW (bitsandbytes) |
| Memory savers | gradient checkpointing, 4-bit base weights (QLoRA) |
| Seed | 42 |

**Evaluation (`evaluate.py`)** loads the base model (optionally 4-bit) plus an optional adapter, generates a response per BFCL question, parses it into BFCL's call format, and scores it with the official `ast_checker` from the `bfcl-eval` package.

---

## Tech stack

| Area | Tools |
|---|---|
| Language | Python |
| Deep learning | PyTorch |
| Model and tokenizer | Hugging Face Transformers |
| PEFT | Hugging Face PEFT (LoRA), bitsandbytes (4-bit NF4, 8-bit optimizer) |
| Training loop | TRL `SFTTrainer` |
| Data | Hugging Face Datasets |
| Evaluation | `bfcl-eval` (Berkeley Function Calling Leaderboard) |
| Tooling | uv (dependency and environment management), tqdm |

Exact versions are pinned in `pyproject.toml` and `uv.lock`.

---

## Datasets and models

| Resource | Use | Link |
|---|---|---|
| **Qwen2.5-0.5B-Instruct** | Base model | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct |
| **xLAM function-calling 60k** (Salesforce) | Fine-tuning data (pinned to a fixed revision in `train.py`) | https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k |
| **BFCL V4** (Berkeley) | Evaluation benchmark, shipped inside the `bfcl-eval` package | https://gorilla.cs.berkeley.edu/leaderboard.html |

xLAM-60k and BFCL are separate datasets, so the training data does not include the benchmark questions.

---

## Repository structure

```
ToolCall-LLM/
├── common.py                  # model/tokenizer loading, prompt template, generation
├── train.py                   # LoRA / QLoRA fine-tuning (TRL SFTTrainer)
├── evaluate.py                # BFCL V4 evaluation with the AST checker
├── check_data.py              # inspects the raw xLAM schema (data audit)
├── inspect_logs.py            # prints failed generations from logs/
├── logs/                      # raw model outputs per method and category
├── outputs/
│   ├── lora/                  # final LoRA adapter (adapter_config.json, adapter_model.safetensors)
│   └── qlora/                 # final QLoRA adapter
├── results_baseline_v2.txt    # evaluation summary, baseline
├── results_baseline4_v2.txt   # evaluation summary, 4-bit baseline
├── pyproject.toml             # dependencies
├── uv.lock                    # locked versions
└── .python-version
```

---

## Getting started

### 1. Prerequisites

- An NVIDIA GPU with CUDA and about 4 GB of VRAM or more (developed on a GTX 1650, 4 GB)
- Git and [uv](https://docs.astral.sh/uv/getting-started/installation/)
- A Hugging Face account. xLAM-60k may require you to accept its terms on the dataset page before it can be downloaded.

### 2. Clone and install

```bash
git clone https://github.com/kunalshekhawat/ToolCall-LLM.git
cd ToolCall-LLM
uv sync
```

Check that PyTorch can see your GPU:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

This should print `True`. If it prints `False`, you have a CPU-only PyTorch build. Install the CUDA build that matches your driver from [pytorch.org](https://pytorch.org/get-started/locally/).

### 3. Log in to Hugging Face (needed for training)

```bash
uv run hf auth login
```

On older `huggingface_hub` versions the command is `huggingface-cli login`.

### 4a. Reproduce the evaluation (no training needed)

The final adapters are included in `outputs/`, so you can score every model directly:

```bash
uv run python evaluate.py --method baseline    # base model, prompt only
uv run python evaluate.py --method baseline4   # base model, 4-bit NF4
uv run python evaluate.py --method lora        # LoRA adapter
uv run python evaluate.py --method qlora       # QLoRA adapter (4-bit base)
```

Each run prints per-category accuracy, AST accuracy, valid-output rate, average latency and peak VRAM, and writes raw responses to `logs/<method>_<category>.jsonl`. Expect roughly 70 to 105 minutes per model on a GTX 1650-class GPU.

To see why generations failed:

```bash
uv run python inspect_logs.py
```

(Edit the log file name inside the script to pick another method or category.)

### 4b. Train from scratch

```bash
uv run python train.py --method lora
uv run python train.py --method qlora
```

Options:

| Flag | Default | Meaning |
|---|---|---|
| `--method` | required | `lora` or `qlora` |
| `--samples` | 5000 | number of training examples (500 more are held out for validation) |
| `--rank` | 16 | LoRA rank (alpha is set to 2x rank) |
| `--epochs` | 2 | training epochs |
| `--resume` | off | resume from the latest checkpoint in `outputs/<method>` |

The adapter is saved to `outputs/<method>/`, which `evaluate.py` reads automatically. Running the evaluation again after training overwrites your own logs and results, not the reported numbers above.

**Training on a small GPU:** if you run out of memory, lower `--samples` and `--epochs` first. For faster runs, a free cloud GPU such as Kaggle or Google Colab works with the same commands.

### 5. Verify the data pipeline (optional)

```bash
uv run python check_data.py
```

Prints a raw xLAM example and the parameter keys and types found in the dataset.

---

## Hardware and runtime

- **Developed on:** NVIDIA GTX 1650 (4 GB VRAM), 16 GB RAM
- **Training time:** LoRA and QLoRA training took roughly 10 hours on this machine
- **Evaluation time:** about 70 to 105 minutes per model (1,000 questions, batch size 1)

---