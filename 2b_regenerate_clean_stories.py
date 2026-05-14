import json
from pathlib import Path
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IN_PATH = Path("data/outputs/elements_with_emotion.jsonl")
OUT_PATH = Path("data/outputs/dataset_clean_v2.jsonl")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    device_map="auto"
)
model.eval()

def build_prompt(elements_text_ar: str, emo: str) -> str:
    emo_line = ""
    if emo and emo != "غير واضح":
        emo_line = f"العاطفة الظاهرة: {emo}"

    return f"""
اكتب فقط قصة عربية قصيرة من 4 جمل.
ممنوع أن تكتب أي تعليمات أو شرح أو إعادة للعناصر.
ممنوع أن تبدأ بعبارات مثل: اكتب قصة، العناصر، هذه القصة.
ممنوع استخدام الإنجليزية.
اكتب كأن طفل يصف ما يراه أمامه بلغة عربية بسيطة جدًا.

العناصر:
{elements_text_ar}
{emo_line}

القصة:
""".strip()

@torch.inference_mode()
def generate_story(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    output = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=False,           # مهم جدًا لتقليل التخبيص
        repetition_penalty=1.15,
        eos_token_id=tokenizer.eos_token_id
    )

    text = tokenizer.decode(output[0], skip_special_tokens=True)

    # خذ فقط ما بعد كلمة "القصة:"
    if "القصة:" in text:
        text = text.split("القصة:", 1)[-1].strip()

    return text.strip()

def is_good_story(text: str) -> bool:
    bad_starts = [
        "اكتب", "العناصر", "هذه القصة", "بصوت طفل", "فقط", "الشخصيات:"
    ]
    if not text or len(text) < 30:
        return False
    for b in bad_starts:
        if text.startswith(b):
            return False
    if any(x in text for x in ["[SYSTEM]", "[USER]", "[ASSISTANT]", "<|"]):
        return False
    return True

def main():
    done = 0
    if OUT_PATH.exists():
        with OUT_PATH.open("r", encoding="utf-8") as f:
            done = sum(1 for _ in f)

    mode = "a" if OUT_PATH.exists() else "w"

    with IN_PATH.open("r", encoding="utf-8") as fin, OUT_PATH.open(mode, encoding="utf-8") as fout:
        for idx, line in enumerate(tqdm(fin, desc="Regenerating clean stories")):
            if idx < done:
                continue

            row = json.loads(line)
            if "error" in row:
                continue

            emo = row.get("elements", {}).get("emotion", "غير واضح")
            elements_text = row.get("elements_text_ar", "")

            prompt = build_prompt(elements_text, emo)
            story = generate_story(prompt)

            if not is_good_story(story):
                continue

            rec = {
                "image_path": row.get("image_path", ""),
                "elements": row.get("elements", {}),
                "elements_text_ar": elements_text,
                "story_ar": story
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("✅ DONE ->", OUT_PATH)

if __name__ == "__main__":
    main()