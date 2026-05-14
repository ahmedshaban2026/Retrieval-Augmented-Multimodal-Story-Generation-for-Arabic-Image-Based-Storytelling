from pathlib import Path

IMG_DIR = Path("data/images")

exts = {".jpg", ".jpeg", ".png", ".webp"}

files = [p for p in IMG_DIR.iterdir() if p.suffix.lower() in exts]
files = sorted(files)

print(f"Found {len(files)} images")

for i, p in enumerate(files, start=1):
    new_name = f"img_{i:06d}{p.suffix.lower()}"
    new_path = IMG_DIR / new_name

    # تأكد ما نكتب فوق ملف موجود
    if new_path.exists():
        continue

    p.rename(new_path)

print("✅ Rename complete")