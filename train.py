import argparse
import json
import time
import torch

from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from peft import prepare_model_for_kbit_training
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from common import (
    MAX_LENGTH,
    SEED,
    build_prompt,
    load_model,
    load_tokenizer
)


def normalize_tools(tools):
    type_map = {
        "int": "integer",
        "str": "string",
        "bool": "boolean",
        "float": "float",
        "list": "array",
        "dict": "dict"
    }

    normalized = []

    for tool in tools:
        properties = {}
        required = []

        for name, parameter in tool["parameters"].items():
            parameter = parameter.copy()

            if parameter.pop("required", False):
                required.append(name)

            kind = parameter.get("type", "any")

            if isinstance(kind, str):
                parameter["type"] = type_map.get(kind, kind)

            properties[name] = parameter

        normalized.append({
            "name": tool["name"],
            "description": tool["description"],
            "parameters": {
                "type": "dict",
                "properties": properties,
                "required": required
            }
        })

    return normalized


def format_example(example):
    tools = normalize_tools(json.loads(example["tools"]))
    answers = json.loads(example["answers"])

    return {
        "prompt": build_prompt(example["query"], tools),
        "completion": [
            {
                "role": "assistant",
                "content": json.dumps(answers)
            }
        ]
    }


def prepare_dataset(tokenizer, samples):
    dataset = load_dataset(
        "Salesforce/xlam-function-calling-60k",
        revision="26d14ebfe18b1f7b524bd39b404b50af5dc97866",
        split="train"
    )

    dataset = dataset.shuffle(seed=SEED)

    seen = set()
    indices = []

    for i, example in enumerate(dataset):
        query = example["query"].strip().lower()

        if query not in seen:
            seen.add(query)
            indices.append(i)

        if len(indices) >= (samples + 500) * 2:
            break

    dataset = dataset.select(indices)

    dataset = dataset.map(
        format_example,
        remove_columns=dataset.column_names
    )

    def fits_context(example):
        tokens = tokenizer.apply_chat_template(
            example["prompt"] + example["completion"],
            tokenize=True,
            add_generation_prompt=False
        )

        return len(tokens) <= MAX_LENGTH

    dataset = dataset.filter(fits_context)

    if len(dataset) < samples + 500:
        raise ValueError("Not enough samples after filtering")

    dataset = dataset.select(range(samples + 500))

    return dataset.train_test_split(
        test_size=500,
        seed=SEED
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--method",
        choices=["lora", "qlora"],
        required=True
    )

    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    set_seed(SEED)

    tokenizer = load_tokenizer()
    dataset = prepare_dataset(tokenizer, args.samples)

    print("Training samples:", len(dataset["train"]))
    print("Validation samples:", len(dataset["test"]))

    quantized = args.method == "qlora"
    output_dir = f"outputs/{args.method}"

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = load_model(quantized=quantized)

    model.config.use_cache = False

    if quantized:
        model = prepare_model_for_kbit_training(model)
    else:
        model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    bf16 = torch.cuda.is_bf16_supported()

    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        use_liger_kernel=False,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        max_length=MAX_LENGTH,
        completion_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },
        optim="adamw_bnb_8bit",
        fp16=not bf16,
        bf16=bf16,
        logging_steps=5,
        logging_first_step=True,
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=25,
        save_total_limit=2,
        save_only_model=False,
        report_to="none",
        seed=SEED
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        processing_class=tokenizer
    )

    start = time.perf_counter()

    trainer.train(resume_from_checkpoint=args.resume)

    training_time = time.perf_counter() - start
    peak_memory = torch.cuda.max_memory_allocated() / 1024**3

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("\nTraining completed")
    print("Method:", args.method)
    print("Training time:", round(training_time / 60, 2), "minutes")
    print("Peak allocated VRAM:", round(peak_memory, 2), "GiB")
    print("Adapter saved to:", output_dir)


if __name__ == "__main__":
    main()