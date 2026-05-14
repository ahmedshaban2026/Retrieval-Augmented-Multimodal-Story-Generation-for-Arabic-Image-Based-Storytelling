import json
from pathlib import Path
from tqdm import tqdm
import cv2
from deepface import DeepFace

IN_PATH = Path("data/outputs/elements.jsonl")
OUT_PATH = Path("data/outputs/elements_with_emotion.jsonl")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ترجمة مشاعر DeepFace للعربي (واضحة ومحدودة)
EMO_MAP = {
    "happy": "سعيد",
    "sad": "حزين",
    "angry": "غاضب",
    "surprise": "مندهش",
    "fear": "خائف",
    "disgust": "مستاء",
    "neutral": "محايد"
}

def load_done_set():
    done = set()
    if OUT_PATH.exists():
        with OUT_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    done.add(row["image_path"])
                except Exception:
                    continue
    return done

def detect_emotion(image_path: str) -> str:
    try:
        img = cv2.imread(image_path)
        if img is None:
            return "غير واضح"

        res = DeepFace.analyze(
            img_path=image_path,
            actions=["emotion"],
            enforce_detection=False,     # لو ما في وجه لا يوقف
            detector_backend="opencv"    # الأسرع عادة
        )

        if isinstance(res, list) and len(res) > 0:
            dom = res[0].get("dominant_emotion", None)
        else:
            dom = res.get("dominant_emotion", None)

        if not dom:
            return "غير واضح"

        return EMO_MAP.get(dom, "غير واضح")

    except Exception:
        return "غير واضح"

def main():
    done = load_done_set()

    # اقرأ كل العناصر
    with IN_PATH.open("r", encoding="utf-8") as fin:
        rows = [json.loads(line) for line in fin]

    remaining = [r for r in rows if r.get("image_path") not in done]

    print("Total:", len(rows))
    print("Already processed:", len(done))
    print("Remaining:", len(remaining))

    mode = "a" if OUT_PATH.exists() else "w"
    with OUT_PATH.open(mode, encoding="utf-8") as fout:
        for row in tqdm(remaining, desc="Emotion"):
            img_path = row["image_path"]

            emo = detect_emotion(img_path)

            # أضف emotion داخل elements
            if "elements" not in row or not isinstance(row["elements"], dict):
                row["elements"] = {}

            row["elements"]["emotion"] = emo

            # حدّث النص
            if row.get("elements_text_ar"):
                row["elements_text_ar"] = row["elements_text_ar"] + f" | العاطفة: {emo}"
            else:
                row["elements_text_ar"] = f"العاطفة: {emo}"

            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("✅ DONE ->", OUT_PATH)

if __name__ == "__main__":
    main()