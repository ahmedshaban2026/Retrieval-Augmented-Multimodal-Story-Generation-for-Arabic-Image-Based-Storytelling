import json
import re
from pathlib import Path

import faiss
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BlipForConditionalGeneration,
    BlipProcessor,
)

# =========================
# Paths
# =========================
RETRIEVER_MODEL_PATH = "artifacts/retriever_model"
INDEX_PATH = "artifacts/story_index.faiss"
META_PATH = "artifacts/story_metadata.json"

# ضع هنا الصورة التي تريد تجربتها
TEST_IMAGE_PATH = "data/images/img_000305.jpg"

# موديل Qwen
#QWEN_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
# لو جهازك قوي بدّلها إلى:
QWEN_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# Load BLIP
# =========================
print("Loading BLIP model...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base",
    use_safetensors=True
).to(DEVICE)
blip_model.eval()

# =========================
# Load retriever + FAISS
# =========================
print("Loading retriever...")
retriever = SentenceTransformer(RETRIEVER_MODEL_PATH)

print("Loading FAISS index...")
index = faiss.read_index(INDEX_PATH)

print("Loading metadata...")
with open(META_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

stories = metadata["stories"]
elements_db = metadata["elements"]

# =========================
# Keyword dictionaries
# =========================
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
    "soccer ball": "كرة قدم",
    "basketball": "كرة سلة",
    "ball": "كرة",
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

    # طعام / أشياء
    "plastic bottles": " أدوات بلاستيكية ملونة معلقة",
    "plastic bottle": "زجاجة بلاستيكية",
    "bottles": "زجاجات",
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
    "living room": "غرفة معيشة",
    "bedroom": "غرفة نوم",
    "classroom": "صف",
    "beach": "شاطئ",
    "park": "حديقة",
    "street": "شارع",
    "road": "طريق",
    "city": "مدينة",
    "village": "قرية",
    "room": "غرفة",
    "kitchen": "مطبخ",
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
    "walk": "يمشي",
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

# =========================
# Helpers
# =========================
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

def infer_emotion_simple(caption: str, elements_text: str):
    c = f"{caption.lower()} {elements_text}"

    sad_words = ["cry", "crying", "alone", "dark", "garbage", "trash", "empty", "dirty"]
    happy_words = ["smile", "smiling", "play", "playing", "sunny", "laugh", "happy"]
    fear_words = ["night", "shadow", "storm", "scary"]
    angry_words = ["fight", "angry", "broken"]

    if any(w in c for w in sad_words):
        return "حزين"
    if any(w in c for w in happy_words):
        return "سعيد"
    if any(w in c for w in fear_words):
        return "خائف"
    if any(w in c for w in angry_words):
        return "غاضب"

    return "محايد"

@torch.inference_mode()
def caption_image(img_path: Path) -> str:
    image = Image.open(img_path).convert("RGB")
    inputs = processor(image, return_tensors="pt").to(DEVICE)
    out = blip_model.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0], skip_special_tokens=True).strip()

def build_elements(caption: str):
    chars = find_from_caption(caption, CHAR_KEYWORDS, limit=3)
    objs = find_from_caption(caption, OBJ_KEYWORDS, limit=6)
    locs = find_from_caption(caption, LOC_KEYWORDS, limit=1)
    weas = find_from_caption(caption, WEATHER_KEYWORDS, limit=1)
    acts = find_from_caption(caption, ACTION_KEYWORDS, limit=1)

    elements = {
        "characters": chars if chars else ["شخص"],
        "objects": objs,
        "location": locs[0] if locs else "مكان عام",
        "weather": weas[0] if weas else "غير واضح",
        "time": infer_time_simple(caption),
        "action": acts[0] if acts else "يتحرك"
    }

    objects_text = ", ".join(elements["objects"]) if elements["objects"] else "لا يوجد"

    elements_text_ar = (
        f"الشخصيات: {', '.join(elements['characters'])} | "
        f"المكان: {elements['location']} | "
        f"الوقت: {elements['time']} | "
        f"الجو: {elements['weather']} | "
        f"الفعل: {elements['action']} | "
        f"الأشياء: {objects_text}"
    )

    return elements, elements_text_ar

def search_top_k(query_text, k=5):
    q_emb = retriever.encode([query_text], normalize_embeddings=True)
    scores, ids = index.search(q_emb, k)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        results.append({
            "score": float(score),
            "story": stories[idx],
            "elements": elements_db[idx]
        })
    return results

# =========================
# RAG filtering
# =========================
def normalize_story_text(text: str) -> str:
    if not text:
        return ""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text

def is_story_good(story: str) -> bool:
    if not story:
        return False

    story = normalize_story_text(story)

    # قصيرة
    if len(story) < 80:
        return False

    # إنجليزي
    if re.search(r"[A-Za-z]{2,}", story):
        return False

    # قصص سيئة
    bad_patterns = [
        "هذه هي القصة",
        "لم يكن هناك شيء",
        "لا يوجد",
        "anyone",
        "البطاقة:",
        "story:",
        "caption:"
    ]

    for p in bad_patterns:
        if p in story:
            return False

    # لازم تحتوي أكثر من جملة
    if story.count("،") < 2:
        return False

    return True

def filter_retrieved_stories(retrieved_items, max_stories=5):
    clean = []
    seen = set()

    for item in retrieved_items:
        story = normalize_story_text(item.get("story", ""))
        if not is_story_good(story):
            continue
        if story in seen:
            continue
        seen.add(story)
        clean.append(story)
        if len(clean) >= max_stories:
            break

    return clean

# =========================
# Qwen
# =========================
def load_qwen_model(model_name=QWEN_MODEL_NAME):
    print(f"\nLoading Qwen model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()
    return tokenizer, model

def build_baseline_prompt(elements_text, emotion_text):
    prompt = f"""
أنت كاتب قصص عربي.

اكتب قصة عربية قصيرة اعتمادًا على وصف الصورة التالي:

العناصر المستخرجة من الصورة:
{elements_text}

العاطفة العامة:
{emotion_text}

التعليمات:
- اكتب قصة عربية فصحى واضحة وسلسة.
- اجعل القصة من 4 إلى 6 جمل.
- اربط القصة بالمشهد الظاهر في الصورة.
- حافظ على العاطفة العامة.
- لا تكتب عنوانًا.
- اكتب القصة فقط.

القصة النهائية:
"""
    return prompt.strip()

def build_child_prompt(elements_text, caption):
    prompt = f"""
أنت طفل صغير وتنظر إلى صورة.

الوصف:
{caption}

اكتب قصة بسيطة على شكل  تصف ما تراه دون الحاجة الى اضافة اي تفاصيل خارجية وفي حال كانت الصورة غير مفهومة اكتب من عندك واشمل جميع العناصر.

مثال:
كان هناك طفل يمشي في مكان عام. لم يكن يعرف ما يحدث حوله، لكنه كان يشعر بالحزن. لم يكن يعرف لماذا يشعر بالحزن، لكنه كان يشعر بذلك. كان يشعر بالحزن لأن الناس كانوا يتجولون بسرعة وهم يتحدثون عن شيء ما. 
في الليل، كان هناك شخصان يتحركان في مكان عام. الرجل كان يحمل شيئاً ما في يده. المرأة كانت تتجه نحو الرجل. الرجل كان ينظر إلى المرأة بعينين مشرقتين. المرأة كانت تبتسم لرجلها. الرجل كان يشعر بالخوف.
اكتب النص:
"""
    return prompt.strip()
@torch.inference_mode()
def generate_story_with_qwen(tokenizer, model, prompt, max_new_tokens=220):
    messages = [
        {
            "role": "system",
            "content": "أنت مساعد متخصص في كتابة قصص عربية قصيرة طبيعية ومترابطة اعتمادًا على الصور."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    outputs = model.generate(
        **inputs,
        max_new_tokens=60,
        do_sample=True,
        temperature=0.4,
        top_p=0.9,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

    input_len = inputs["input_ids"].shape[1]
    generated_ids = outputs[0][input_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    # تنظيف
    generated_text = re.sub(r"\s+", " ", generated_text)

    # إزالة رموز غريبة (مثل الصينية)
    generated_text = re.sub(r"[^\u0600-\u06FF\s.,!?،]", "", generated_text)

    return generated_text.strip()


def shorten_story(story):
    sentences = story.split("،")
    return "،".join(sentences[:2])


def clean_child_story(text):
    if not text:
        return text

    # تصحيح كلمات سيئة
    text = text.replace("أنبوبة", "ضوء")
    text = text.replace("حائط", "جسر")
    text = text.replace("الشوارع", "")
    text = text.replace("غانة", "شجرة")

    # إزالة الحروف الغلط مثل "ي "
    text = text.replace(" ي ", " ")

    # حذف كلمات فاضية
    text = text.replace("  ", " ")

    # تنظيف الجمل القصيرة جدًا
    sentences = text.split(".")
    clean_sentences = []
    for s in sentences:
        s = s.strip()
        if len(s) > 5:
            clean_sentences.append(s)

    text = ". ".join(clean_sentences)

    return text.strip()
# =========================
# Main
# =========================
def main():
    img_path = Path(TEST_IMAGE_PATH)

    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    print("\nGenerating caption...")
    caption = caption_image(img_path)
    print("Caption:", caption)

    elements, elements_text_ar = build_elements(caption)

    print("\nExtracted elements:")
    print(elements_text_ar)

    emotion_text = infer_emotion_simple(caption, elements_text_ar)
    print("\nInferred emotion:")
    print(emotion_text)

    print("\nTop 5 similar stories:\n")
    results = search_top_k(elements_text_ar, k=5)

    for i, r in enumerate(results, start=1):
        print("=" * 80)
        print(f"Rank #{i} | Score: {r['score']:.4f}")
        print("Matched elements:", r["elements"])
        print("Story:", r["story"])




    clean_stories = filter_retrieved_stories(results, max_stories=5)
    clean_stories = [shorten_story(s) for s in clean_stories]
    print("\n" + "=" * 80)
    print("Filtered stories for RAG:")
    if not clean_stories:
        print("No clean retrieved stories found. Will use baseline prompt.")
    else:
        for i, story in enumerate(clean_stories, start=1):
            print(f"\n[{i}] {story}")

    prompt = build_child_prompt(
    elements_text=elements_text_ar,
    caption=caption
)

    print("\n" + "=" * 80)
    print("Prompt preview:")
    print(prompt[:2000])
    print("=" * 80)

    tokenizer_qwen, model_qwen = load_qwen_model()

    final_story = generate_story_with_qwen(
        tokenizer=tokenizer_qwen,
        model=model_qwen,
        prompt=prompt
    )
    final_story = clean_child_story(final_story)
    print("\n" + "=" * 80)
    print("Final Generated Arabic Story:")
    print("=" * 80)
    print(final_story)
    print("=" * 80)

    # حفظ النتيجة
    output_record = {
        "image_path": str(img_path),
        "caption": caption,
        "elements": elements,
        "elements_text_ar": elements_text_ar,
        "emotion": emotion_text,
        "retrieved_results": results,
        "filtered_stories": clean_stories,
        "final_story": final_story
    }

    output_path = Path("rag_demo_output.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_record, f, ensure_ascii=False, indent=2)

    print(f"\nSaved output to: {output_path}")

if __name__ == "__main__":
    main()