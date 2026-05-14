import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_DIR = Path("data/images")
OUT_PATH = Path("data/outputs/elements.jsonl")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# -------- BLIP caption model --------
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")


model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base",
    use_safetensors=True
).to(DEVICE)



model.eval()

# -------- vocab maps (قابلة للتوسعة لاحقاً) --------
CHAR_KEYWORDS = {

    # عام
    "person": "شخص", "people": "أشخاص",
    "man": "رجل", "woman": "امرأة",
    "boy": "طفل", "girl": "طفلة", "child": "طفل",
    "children": "أطفال",
    "baby": "رضيع",
    "teen": "مراهق", "teenager": "مراهق",
    "adult": "شخص بالغ",

    # مهن
    "teacher": "معلم",
    "student": "طالب",
    "doctor": "طبيب",
    "nurse": "ممرضة",
    "police": "شرطي",
    "chef": "طباخ",
    "worker": "عامل",

    # عائلة
    "mother": "أم",
    "father": "أب",
    "family": "عائلة",

    # حيوانات
    "dog": "كلب",
    "cat": "قطة",
    "bird": "طائر",
    "horse": "حصان",
    "rabbit": "أرنب",
    "cow": "بقرة",
    "sheep": "خروف",
    "duck": "بطة",
    "chicken": "دجاجة",
}

OBJ_KEYWORDS = {

    # ألعاب
    "ball": "كرة",
    "soccer ball": "كرة قدم",
    "basketball": "كرة سلة",
    "toy": "لعبة",
    "doll": "دمية",
    "kite": "طائرة ورقية",
    "skateboard": "لوح تزلج",

    # قراءة
    "book": "كتاب",
    "notebook": "دفتر",
    "pen": "قلم",
    "pencil": "قلم",
    "paper": "ورقة",

    # إلكترونيات
    "mobile phone": "هاتف",
    "phone": "هاتف",
    "laptop": "حاسوب محمول",
    "computer": "حاسوب",
    "camera": "كاميرا",
    "television": "تلفاز",

    # ملابس
    "hat": "قبعة",
    "helmet": "خوذة",
    "jacket": "معطف",
    "coat": "معطف",
    "bag": "حقيبة",
    "backpack": "حقيبة ظهر",
    "handbag": "حقيبة يد",
    "umbrella": "مظلة",

    # أثاث
    "chair": "كرسي",
    "table": "طاولة",
    "couch": "أريكة",
    "sofa": "أريكة",
    "bed": "سرير",

    # مركبات
    "car": "سيارة",
    "bus": "حافلة",
    "bicycle": "دراجة",
    "bike": "دراجة",
    "motorcycle": "دراجة نارية",
    "truck": "شاحنة",

    # طعام
    "bottle": "زجاجة",
    "cup": "كوب",
    "pizza": "بيتزا",
    "cake": "كعكة",
    "sandwich": "شطيرة",
    "apple": "تفاحة",
    "banana": "موزة",

    # طبيعة
    "tree": "شجرة",
    "flower": "زهرة",
    "river": "نهر",
    "mountain": "جبل",
    "sea": "بحر"
}

LOC_KEYWORDS = {

    "beach": "شاطئ",
    "park": "حديقة",
    "street": "شارع",
    "road": "طريق",
    "city": "مدينة",
    "village": "قرية",

    "room": "غرفة",
    "living room": "غرفة معيشة",
    "kitchen": "مطبخ",
    "bedroom": "غرفة نوم",
    "classroom": "صف",
    "school": "مدرسة",
    "hospital": "مستشفى",
    "market": "سوق",
    "store": "متجر",
    "restaurant": "مطعم",

    "forest": "غابة",
    "mountain": "جبل",
    "farm": "مزرعة",
    "playground": "ملعب"
}

WEATHER_KEYWORDS = {
    "snow": "ثلجي",
    "rain": "ممطر",
    "raining": "ممطر",
    "fog": "ضبابي",
    "cloudy": "غائم",
    "cloud": "غائم",
    "sunny": "مشمس",
    "storm": "عاصف",
    "wind": "عاصف"
}

ACTION_KEYWORDS = {

    "running": "يركض",
    "walking": "يمشي",
    "sitting": "يجلس",
    "standing": "يقف",
    "reading": "يقرأ",
    "writing": "يكتب",
    "playing": "يلعب",
    "holding": "يمسك شيئًا",
    "riding": "يركب",
    "jumping": "يقفز",
    "eating": "يأكل",
    "drinking": "يشرب",
    "talking": "يتحدث",
    "smiling": "يبتسم",
    "crying": "يبكي",
    "looking": "ينظر",
    "watching": "يشاهد",
    "sleeping": "ينام",
    "cooking": "يطبخ",
    "shopping": "يتسوق"
}

def unique_keep_order(items):
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def find_from_caption(caption: str, mapping: dict, limit: int):
    c = caption.lower()
    found = []
    # match longer keys first (مثلاً "mobile phone" قبل "phone")
    for k in sorted(mapping.keys(), key=len, reverse=True):
        if k in c:
            found.append(mapping[k])
    return unique_keep_order(found)[:limit]

def infer_time_simple(caption: str):
    c = caption.lower()
    if "night" in c:
        return "ليل"
    if "sunset" in c or "dusk" in c:
        return "غروب"
    return "نهار"

@torch.inference_mode()
def caption_image(img_path: Path) -> str:
    image = Image.open(img_path).convert("RGB")
    inputs = processor(image, return_tensors="pt").to(DEVICE)
    out = model.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0], skip_special_tokens=True).strip()

def build_elements(caption: str):
    chars = find_from_caption(caption, CHAR_KEYWORDS, limit=3)
    objs  = find_from_caption(caption, OBJ_KEYWORDS, limit=6)
    locs  = find_from_caption(caption, LOC_KEYWORDS, limit=1)
    weas  = find_from_caption(caption, WEATHER_KEYWORDS, limit=1)
    acts  = find_from_caption(caption, ACTION_KEYWORDS, limit=1)

    elements = {
        "characters": chars if chars else ["شخص"],
        "objects": objs,
        "location": locs[0] if locs else "مكان عام",
        "weather": weas[0] if weas else "غير واضح",
        "time": infer_time_simple(caption),
        "action": acts[0] if acts else "يتحرك"
    }

    elements_text_ar = (
        f"الشخصيات: {', '.join(elements['characters'])} | "
        f"المكان: {elements['location']} | "
        f"الوقت: {elements['time']} | "
        f"الجو: {elements['weather']} | "
        f"الفعل: {elements['action']} | "
        f"الأشياء: {', '.join(elements['objects']) if elements['objects'] else 'لا يوجد'}"
    )

    return elements, elements_text_ar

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

def main():
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted([p for p in IMG_DIR.iterdir() if p.suffix.lower() in exts])

    done = load_done_set()
    remaining = [p for p in files if str(p).replace("\\", "/") not in done]

    print(f"Total images: {len(files)}")
    print(f"Already processed: {len(done)}")
    print(f"Remaining: {len(remaining)}")

    mode = "a" if OUT_PATH.exists() else "w"
    with OUT_PATH.open(mode, encoding="utf-8") as out:
        for p in tqdm(remaining, desc="Extracting"):
            img_path = str(p).replace("\\", "/")
            try:
                cap = caption_image(p)
                elements, elements_text_ar = build_elements(cap)
                rec = {
                    "image_path": img_path,
                    "caption_en": cap,
                    "elements": elements,
                    "elements_text_ar": elements_text_ar
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception as e:
                # سجل فشل بسيط بدون ما يوقف السكربت
                rec = {
                    "image_path": img_path,
                    "caption_en": "",
                    "elements": {},
                    "elements_text_ar": "",
                    "error": str(e)
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("✅ DONE ->", OUT_PATH)

if __name__ == "__main__":
    main()