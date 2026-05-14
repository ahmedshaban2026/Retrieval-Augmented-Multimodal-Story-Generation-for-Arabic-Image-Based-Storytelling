import json
from pathlib import Path

path = Path("data/outputs/dataset_clean_v2.jsonl")

with path.open("r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        row = json.loads(line)
        print(f"\n===== STORY {i+1} =====")
        print("ELEMENTS:", row["elements_text_ar"])
        print("STORY:", row["story_ar"])
        if i == 9:
            break