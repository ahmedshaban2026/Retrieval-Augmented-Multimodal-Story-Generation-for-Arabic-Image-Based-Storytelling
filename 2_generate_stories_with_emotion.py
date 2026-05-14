import json
from pathlib import Path
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IN_PATH = Path("data/outputs/elements_with_emotion.jsonl")
OUT_PATH = Path("data/outputs/dataset.jsonl")

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    device_map="auto"
)
model.eval()

SYSTEM = "اكتب قصة عربية قصيرة بصوت طفل فلسطيني ، لغة بسيطة كانو طفل اللي بكتب وبحس فيها ."

def build_prompt(elements_text_ar):
    return f"""<|system|>
{SYSTEM}
<|user|>
اكتب قصة تصف الصورة بناءً على العناصر التالية فقط.
لا تضف تفاصيل غير موجودة.

العناصر:
{elements_text_ar}

<|assistant|>
"""

@torch.inference_mode()
def generate_story(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=140,  # أقل = أسرع
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1
    )
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return text.strip()

def main():
    done = 0
    if OUT_PATH.exists():
        with OUT_PATH.open("r", encoding="utf-8") as f:
            for _ in f:
                done += 1

    mode = "a" if OUT_PATH.exists() else "w"

    with IN_PATH.open("r", encoding="utf-8") as fin, OUT_PATH.open(mode, encoding="utf-8") as fout:
        for idx, line in enumerate(tqdm(fin, desc="Generating stories")):
            if idx < done:
                continue

            row = json.loads(line)
            elements_text = row["elements_text_ar"]

            prompt = build_prompt(elements_text)
            story = generate_story(prompt)

            rec = {
                "image_path": row["image_path"],
                "elements": row["elements"],
                "story_ar": story
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("DONE")

if __name__ == "__main__":
    main()