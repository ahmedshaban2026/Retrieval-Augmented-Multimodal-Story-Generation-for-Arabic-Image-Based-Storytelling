import fiftyone as fo

DATASET_NAME = "openimages_10k_story"
EXPORT_DIR = "data/images"

dataset = fo.load_dataset(DATASET_NAME)

# يصدّر الصور فقط (بدون labels) مع إعادة تسمية الملفات
dataset.export(
    export_dir=EXPORT_DIR,
    dataset_type=fo.types.ImageDirectory,
    rel_dir=None
)

print("✅ Exported images to:", EXPORT_DIR)
print("Total images:", len(dataset))