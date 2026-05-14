import csv
import json
from pathlib import Path

# مهم: هذا السطر يفترض أن الملف الأساسي اسمه 6_image_to_story_demo.py
# وإذا كان الاسم مختلفًا عدّله
import importlib.util


# =========================
# إعدادات
# =========================
DEMO_FILE = "6_image_to_story_demo.py"
IMAGE_FOLDER = "data/images"          # عدّلها إذا لزم
OUTPUT_CSV = "eval_20_results.csv"
OUTPUT_JSONL = "eval_20_results.jsonl"
MAX_IMAGES = 20

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


# =========================
# تحميل ملف الديمو كـ module
# =========================
def load_demo_module(file_path):
    spec = importlib.util.spec_from_file_location("demo_module", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# =========================
# جلب الصور
# =========================
def get_image_paths(folder, max_images=20):
    folder = Path(folder)
    images = [p for p in folder.iterdir() if p.suffix.lower() in VALID_EXTS]
    images = sorted(images)[:max_images]
    return images


# =========================
# تشغيل صورة واحدة
# =========================
def run_one_image(demo, img_path):
    # 1) caption
    caption = demo.caption_image(img_path)

    # 2) elements
    elements, elements_text_ar = demo.build_elements(caption)

    # إذا عندك تحسينات يدوية للكلمات، ضيفها هنا
    elements_text_ar = elements_text_ar.replace("زجاجات بلاستيكية", "أدوات بلاستيكية ملونة")
    elements_text_ar = elements_text_ar.replace("زجاجة بلاستيكية", "أداة بلاستيكية")
    elements_text_ar = elements_text_ar.replace("زجاجات", "أشياء ملونة")
    elements_text_ar = elements_text_ar.replace("زجاجة", "أداة بلاستيكية")

    # 3) prompt
    prompt = demo.build_child_prompt(elements_text_ar, caption)

    # 4) حمّل Qwen مرة واحدة فقط لو مش محمّل
    if not hasattr(run_one_image, "_qwen_loaded"):
        tokenizer_qwen, model_qwen = demo.load_qwen_model()
        run_one_image._tokenizer = tokenizer_qwen
        run_one_image._model = model_qwen
        run_one_image._qwen_loaded = True

    # 5) generation
    story = demo.generate_story_with_qwen(
        tokenizer=run_one_image._tokenizer,
        model=run_one_image._model,
        prompt=prompt
    )

    # 6) تنظيف إن كانت الدالة موجودة
    if hasattr(demo, "clean_child_story"):
        story = demo.clean_child_story(story)

    return {
        "image_name": img_path.name,
        "image_path": str(img_path),
        "caption": caption,
        "elements_text_ar": elements_text_ar,
        "final_story": story
    }


# =========================
# حفظ CSV
# =========================
def save_csv(records, out_path):
    if not records:
        return

    fieldnames = [
        "image_name",
        "image_path",
        "caption",
        "elements_text_ar",
        "final_story"
    ]

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


# =========================
# حفظ JSONL
# =========================
def save_jsonl(records, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# =========================
# Main
# =========================
def main():
    print("Loading demo module...")
    demo = load_demo_module(DEMO_FILE)

    image_paths = get_image_paths(IMAGE_FOLDER, MAX_IMAGES)

    if not image_paths:
        raise FileNotFoundError(f"No images found in: {IMAGE_FOLDER}")

    print(f"Found {len(image_paths)} images")
    print("-" * 80)

    results = []

    for i, img_path in enumerate(image_paths, start=1):
        print(f"[{i}/{len(image_paths)}] Processing: {img_path.name}")
        try:
            record = run_one_image(demo, img_path)
            results.append(record)

            print("Caption:", record["caption"])
            print("Story:", record["final_story"])
            print("-" * 80)

        except Exception as e:
            print(f"ERROR on {img_path.name}: {e}")
            print("-" * 80)

    save_csv(results, OUTPUT_CSV)
    save_jsonl(results, OUTPUT_JSONL)

    print(f"Saved CSV   -> {OUTPUT_CSV}")
    print(f"Saved JSONL -> {OUTPUT_JSONL}")
    print("Done.")


if __name__ == "__main__":
    main()