import json
import re
from pathlib import Path

INPUT_PATH = Path("data/outputs/dataset.jsonl")
OUTPUT_PATH = Path("data/outputs/dataset_cleaned.jsonl")

BAD_PREFIXES = [
    "اكتب قصة عربية قصيرة",
    "اكتب قصة تصف الصورة",
    "العناصر:",
    "[SYSTEM]",
    "[USER]",
    "[ASSISTANT]",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
]

BAD_PHRASES = [
    "هذه القصة مبنية",
    "تم إعداد هذا القصة",
    "دون اضافة تفاصيل",
    "لا تضف تفاصيل غير موجودة",
    "بناءً على العناصر التالية",
    "الشخصية:",
    "المكان:",
    "الجو:",
    "الفعل:",
    "العاطفة:",
    "timeframe",
]

def normalize_text(text: str) -> str:
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

def remove_prompt_artifacts(text: str) -> str:
    text = normalize_text(text)

    # حذف أجزاء البرومبت الواضحة
    for phrase in BAD_PREFIXES + BAD_PHRASES:
        text = text.replace(phrase, "")

    # حذف كل شيء قبل أول جملة قصصية محتملة
    patterns = [
        r"^.*?أنا",
        r"^.*?في ",
        r"^.*?كان ",
        r"^.*?كنت ",
        r"^.*?رأيت ",
        r"^.*?شاهدت ",
    ]

    candidates = []
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            candidates.append((m.start(), text[m.start():]))

    if candidates:
        candidates.sort(key=lambda x: x[0])
        text = candidates[0][1]

    # حذف الرموز الخاصة
    text = re.sub(r"<\|.*?\|>", " ", text)
    text = re.sub(r"\[/?[A-Z]+\]", " ", text)

    # حذف الإنجليزية الزائدة
    text = re.sub(r"[A-Za-z]{3,}", " ", text)

    # حذف تكرار الأحرف مثل ررجل / االمكان
    text = re.sub(r"(.)\1{2,}", r"\1", text)

    # تنظيف نهائي
    text = re.sub(r"\s+", " ", text).strip()

    return text

def is_good_story(text: str) -> bool:
    if not text:
        return False
    if len(text) < 40:
        return False
    # لازم يحتوي على عربي
    if not re.search(r"[\u0600-\u06FF]", text):
        return False
    return True

def main():
    kept = 0
    removed = 0

    with INPUT_PATH.open("r", encoding="utf-8") as fin, OUTPUT_PATH.open("w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            story = row.get("story_ar", "")
            cleaned = remove_prompt_artifacts(story)

            if not is_good_story(cleaned):
                removed += 1
                continue

            row["story_ar"] = cleaned
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1

    print("✅ Cleaning done")
    print("Kept:", kept)
    print("Removed:", removed)
    print("Saved to:", OUTPUT_PATH)

if __name__ == "__main__":
    main()