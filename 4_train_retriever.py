import json
from pathlib import Path
from datasets import Dataset
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

TRAIN_PATH = Path("data/processed/train.jsonl")
VAL_PATH = Path("data/processed/val.jsonl")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
OUTPUT_DIR = "artifacts/retriever_model"

def load_examples(path):
    examples = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            query = row["elements_text_ar"].strip()
            story = row["story_ar"].strip()

            if query and story:
                examples.append(InputExample(texts=[query, story]))
    return examples

print("Loading train examples...")
train_examples = load_examples(TRAIN_PATH)

print("Loading val examples...")
val_examples = load_examples(VAL_PATH)

print("Train examples:", len(train_examples))
print("Val examples:", len(val_examples))

model = SentenceTransformer(MODEL_NAME)

train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
train_loss = losses.MultipleNegativesRankingLoss(model)

print("Training...")
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=1,
    warmup_steps=100,
    output_path=OUTPUT_DIR,
    show_progress_bar=True
)

print("✅ Retriever model saved to:", OUTPUT_DIR)