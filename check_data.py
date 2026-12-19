import json
from datasets import load_dataset

dataset = load_dataset(
    "Salesforce/xlam-function-calling-60k",
    revision="26d14ebfe18b1f7b524bd39b404b50af5dc97866",
    split="train"
)

tools = json.loads(dataset[0]["tools"])
print(json.dumps(tools, indent=2))

# check every tool in the first 1000 examples
keys = set()
types = set()

for example in dataset.select(range(1000)):
    for tool in json.loads(example["tools"]):
        for parameter in tool["parameters"].values():
            keys.update(parameter.keys())
            types.add(str(parameter.get("type")))

print("\nParameter keys seen:", keys)
print("Parameter types seen:", sorted(types))