import fiftyone as fo

NAME = "openimages_10k_story"
dataset = fo.load_dataset(NAME)

dataset.persistent = True
dataset.save()

print("✅ Dataset is now persistent:", dataset.name)
print("Total samples:", len(dataset))