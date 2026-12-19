import json
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import PeftModel


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_LENGTH = 1024
SEED = 42

SYSTEM_PROMPT = """
You are a function calling assistant.
Select the appropriate functions from the available tools.
Return only a JSON array of function calls.
Each call must contain a name and arguments.
Return an empty array if no tool is suitable.
Do not include explanations or markdown.
""".strip()


def build_prompt(query, tools):
    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": (
                f"Available tools:\n{json.dumps(tools)}"
                f"\n\nUser query:\n{query}"
            )
        }
    ]


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(quantized=False, adapter=None):
    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    config = None

    if quantized:
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype
        )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=dtype,
        quantization_config=config,
        device_map={"": 0},
        use_kernels=False
    )

    if adapter:
        model = PeftModel.from_pretrained(model, adapter)

    return model


@torch.inference_mode()
def generate(model, tokenizer, query, tools):
    messages = build_prompt(query, tools)

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id
    )

    generated = outputs[0][inputs["input_ids"].shape[1]:]

    return tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()