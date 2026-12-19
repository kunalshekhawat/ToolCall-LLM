import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
import re
import torch
import bfcl_eval

from tqdm import tqdm
from bfcl_eval.constants.enums import Language
from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

from common import load_model, load_tokenizer, generate


CATEGORIES = [
    "simple_python",
    "multiple",
    "parallel",
    "parallel_multiple"
]

DATA_DIR = Path(bfcl_eval.__file__).parent / "data"

MODEL_CONFIG_MAPPING["ToolCall-LLM"] = SimpleNamespace(
    underscore_to_dot=False
)


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def parse_response(response):
    response = response.strip()
    # remove ```json ... ``` fences
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", response, re.DOTALL)
    if fence:
        response = fence.group(1)
    # fall back to the first [...] block if there is text around it
    if not response.startswith(("[", "{")):
        start, end = response.find("["), response.rfind("]")
        if start != -1 and end > start:
            response = response[start:end + 1]
    try:
        calls = json.loads(response)
        
        if isinstance(calls, dict):
            calls = [calls]

        if not isinstance(calls, list):
            return None

        parsed = []

        for call in calls:
            if not isinstance(call["name"], str):
                return None

            if not isinstance(call["arguments"], dict):
                return None

            parsed.append({
                call["name"]: call["arguments"]
            })

        return parsed

    except (ValueError, KeyError, TypeError):
        return None


def evaluate_category(model, tokenizer, category, method):
    filename = f"BFCL_v4_{category}.json"

    questions = read_jsonl(DATA_DIR / filename)

    answers = read_jsonl(
        DATA_DIR / "possible_answer" / filename
    )

    if len(questions) != len(answers):
        raise ValueError("Benchmark dataset size mismatch")

    correct = 0
    valid_json = 0
    fenced = 0
    log = []
    total = len(questions)
    total_latency = 0

    for question, answer in tqdm(
        zip(questions, answers),
        total=total,
        desc=category
    ):
        query = question["question"][0][0]["content"]
        tools = question["function"]

        start = time.perf_counter()

        response = generate(
            model,
            tokenizer,
            query,
            tools
        )

        total_latency += time.perf_counter() - start
        
        fenced += response.lstrip().startswith("```")
        calls = parse_response(response)

        if calls is None:
            log.append({"id": question["id"], "status": "unparsable", "response": response})
            continue

        valid_json += 1

        result = ast_checker(
            func_description=tools,
            model_output=calls,
            possible_answer=answer["ground_truth"],
            language=Language.PYTHON,
            test_category=category,
            model_name="ToolCall-LLM"
        )

        if result["valid"]:
            correct += 1
            
        log.append({
            "id": question["id"],
            "status": "correct" if result["valid"] else "wrong",
            "error": result.get("error"),
            "response": response
        })
        
    with open(f"logs/{method}_{category}.jsonl", "w", encoding="utf-8") as file:
        for row in log:
            file.write(json.dumps(row) + "\n")

    return {
        "correct": correct,
        "total": total,
        "valid_json": valid_json,
        "fenced": fenced,
        "accuracy": round(correct / total * 100, 2),
        "latency": total_latency
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--method",
        choices=["baseline", "baseline4", "lora", "qlora"],
        required=True
    )

    args = parser.parse_args()

    quantized = args.method in ["baseline4", "qlora"]

    adapter = (
        f"outputs/{args.method}"
        if args.method in ["lora", "qlora"]
        else None
    )

    tokenizer = load_tokenizer()
    
    Path("logs").mkdir(exist_ok=True)

    torch.cuda.reset_peak_memory_stats()

    model = load_model(
        quantized=quantized,
        adapter=adapter
    )

    model.eval()

    results = {}

    for category in CATEGORIES:
        results[category] = evaluate_category(
            model,
            tokenizer,
            category,
            args.method
        )

    total = sum(r["total"] for r in results.values())
    correct = sum(r["correct"] for r in results.values())
    valid_json = sum(r["valid_json"] for r in results.values())
    latency = sum(r["latency"] for r in results.values())
    fenced = sum(r["fenced"] for r in results.values())

    print("\n--- BFCL V4 Evaluation ---")
    print("Model:", args.method)

    for category, result in results.items():
        print(f"{category}: {result['accuracy']}%")

    print("Total questions:", total)
    print("Correct answers:", correct)
    print("AST Accuracy:", round(correct / total * 100, 2), "%")
    print("Valid output rate:", round(valid_json / total * 100, 2), "%")
    print("Code-fenced outputs:", fenced)
    print("Average latency:", round(latency / total, 2), "seconds")
    print(
        "Peak allocated VRAM:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "GiB"
    )


if __name__ == "__main__":
    main()