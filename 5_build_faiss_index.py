import json
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

MODEL_PATH = "artifacts/retriever_model"
DATA_PATH = "data/processed/train.jsonl"

INDEX_PATH = "artifacts/story_index.faiss"
META_PATH = "artifacts/story_metadata.json"

print("Loading retriever model...")
model = SentenceTransformer(MODEL_PATH)

stories = []
elements = []

print("Loading dataset...")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)

        stories.append(row["story_ar"])
        elements.append(row["elements_text_ar"])

print("Total stories:", len(stories))

print("Encoding stories...")

embeddings = model.encode(
    stories,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

dim = embeddings.shape[1]

print("Building FAISS index...")

index = faiss.IndexFlatIP(dim)
index.add(embeddings)

faiss.write_index(index, INDEX_PATH)

with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(
        {
            "stories": stories,
            "elements": elements
        },
        f,
        ensure_ascii=False
    )

print("✅ FAISS index saved")
print("Stories indexed:", len(stories))