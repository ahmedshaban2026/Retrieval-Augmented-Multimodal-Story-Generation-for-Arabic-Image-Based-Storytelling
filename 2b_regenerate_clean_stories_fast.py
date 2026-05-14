import json
from pathlib import Path
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IN_PATH = Path("data/outputs/elements_with_emotion.jsonl")
OUT_PATH = Path("data/outputs/dataset_clean_v2.jsonl")

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

BATCH_SIZE = 4

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    
).to(DEVICE)

model.eval()


def build_prompt(elements_text_ar, emo):
    emo_line = ""
    if emo and emo != "غير واضح":
        emo_line = f"العاطفة: {emo}"

    return f"""
اكتب قصة عربية قصيرة من 3 او 4 جمل فقط.
اكتب كأن طفل يصف ما يراه.
لا تكتب أي تعليمات.
لا تعيد ذكر العناصر.

العناصر:
{elements_text_ar}
{emo_line}

القصة:
""".strip()


def generate_batch(prompts):
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=70,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

    texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)

    cleaned = []
    for t in texts:
        if "القصة:" in t:
            t = t.split("القصة:")[-1]
        cleaned.append(t.strip())

    return cleaned

def main():

    rows = []

    with IN_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    prompts = []
    metas = []

    for r in rows:
        emo = r.get("elements", {}).get("emotion", "غير واضح")

        p = build_prompt(r["elements_text_ar"], emo)

        prompts.append(p)
        metas.append(r)

    with OUT_PATH.open("w", encoding="utf-8") as fout:

        for i in tqdm(range(0, len(prompts), BATCH_SIZE)):

            batch_prompts = prompts[i:i+BATCH_SIZE]
            batch_rows = metas[i:i+BATCH_SIZE]

            stories = generate_batch(batch_prompts)

            for story, row in zip(stories, batch_rows):

                rec = {
                    "image_path": row.get("image_path"),
                    "elements": row.get("elements"),
                    "elements_text_ar": row.get("elements_text_ar"),
                    "story_ar": story
                }

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()