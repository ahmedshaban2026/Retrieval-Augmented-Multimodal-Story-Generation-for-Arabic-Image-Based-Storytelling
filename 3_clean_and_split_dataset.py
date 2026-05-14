import json
import random
from pathlib import Path

INPUT_PATH = Path("data/outputs/dataset_clean_v2.jsonl")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = OUTPUT_DIR / "train.jsonl"
VAL_PATH = OUTPUT_DIR / "val.jsonl"
TEST_PATH = OUTPUT_DIR / "test.jsonl"

random.seed(42)

def build_elements_text(elements):
    characters = elements.get("characters", [])
    objects = elements.get("objects", [])
    location = elements.get("location", "مكان عام")
    time = elements.get("time", "غير واضح")
    weather = elements.get("weather", "غير واضح")
    action = elements.get("action", "يتحرك")
    emotion = elements.get("emotion", "غير واضح")

    return (
        f"الشخصيات: {', '.join(characters) if characters else 'لا يوجد'} | "
        f"المكان: {location} | "
        f"الوقت: {time} | "
        f"الجو: {weather} | "
        f"الفعل: {action} | "
        f"الأشياء: {', '.join(objects) if objects else 'لا يوجد'} | "
        f"العاطفة: {emotion}"
    )

def clean_story_text(story):
    story = story.strip()

    # إزالة prompt residues إذا وجدت
    junk_prefixes = [
        "[SYSTEM]", "[USER]", "[ASSISTANT]",
        "<|system|>", "<|user|>", "<|assistant|>"
    ]
    for jp in junk_prefixes:
        story = story.replace(jp, "")

    story = " ".join(story.split())
    return story

def is_valid_record(row):
    if not isinstance(row, dict):
        return False

    story = row.get("story_ar", "").strip()
    if not story:
        return False

    story = clean_story_text(story)
    if len(story) < 30:
        return False

    elements = row.get("elements", {})
    if not isinstance(elements, dict) or not elements:
        return False

    return True

def main():
    records = []
    seen = set()

    total = 0
    kept = 0
    removed_invalid = 0
    removed_duplicates = 0

    with INPUT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            total += 1
            try:
                row = json.loads(line)
            except Exception:
                removed_invalid += 1
                continue

            if not is_valid_record(row):
                removed_invalid += 1
                continue

            row["story_ar"] = clean_story_text(row["story_ar"])

            if not row.get("elements_text_ar"):
                row["elements_text_ar"] = build_elements_text(row["elements"])

            key = (
                row.get("image_path", "").strip(),
                row.get("elements_text_ar", "").strip(),
                row["story_ar"]
            )

            if key in seen:
                removed_duplicates += 1
                continue

            seen.add(key)
            records.append(row)
            kept += 1

    print(f"Total records: {total}")
    print(f"Kept records: {kept}")
    print(f"Removed invalid: {removed_invalid}")
    print(f"Removed duplicates: {removed_duplicates}")

    random.shuffle(records)

    n = len(records)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    train_records = records[:train_end]
    val_records = records[train_end:val_end]
    test_records = records[val_end:]

    def write_jsonl(path, items):
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    write_jsonl(TRAIN_PATH, train_records)
    write_jsonl(VAL_PATH, val_records)
    write_jsonl(TEST_PATH, test_records)

    print("\n✅ Split complete")
    print(f"Train: {len(train_records)} -> {TRAIN_PATH}")
    print(f"Val:   {len(val_records)} -> {VAL_PATH}")
    print(f"Test:  {len(test_records)} -> {TEST_PATH}")

if __name__ == "__main__":
    main()