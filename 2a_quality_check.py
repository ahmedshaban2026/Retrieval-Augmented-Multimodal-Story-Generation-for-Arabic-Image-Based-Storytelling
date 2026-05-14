import json
from pathlib import Path
from collections import Counter

IN_PATH = Path("data/outputs/elements.jsonl")

total = 0
errors = 0

loc_c = Counter()
wea_c = Counter()
act_c = Counter()

with IN_PATH.open("r", encoding="utf-8") as f:
    for line in f:
        total += 1
        row = json.loads(line)
        if "error" in row:
            errors += 1
            continue
        e = row["elements"]
        loc_c[e.get("location","")] += 1
        wea_c[e.get("weather","")] += 1
        act_c[e.get("action","")] += 1

print("Total:", total)
print("Errors:", errors, f"({errors/total*100:.2f}%)")

print("\nTop locations:")
for k,v in loc_c.most_common(10):
    print(v, "-", k)

print("\nTop weather:")
for k,v in wea_c.most_common(10):
    print(v, "-", k)

print("\nTop actions:")
for k,v in act_c.most_common(10):
    print(v, "-", k)