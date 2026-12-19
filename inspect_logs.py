import json

rows = [json.loads(l) for l in open("logs/baseline4_multiple.jsonl", encoding="utf-8")]
bad = [r for r in rows if r["status"] == "unparsable"]
print(len(bad), "unparsable of", len(rows))

for r in bad[:5]:
    print("-----")
    print(r["response"][:400])