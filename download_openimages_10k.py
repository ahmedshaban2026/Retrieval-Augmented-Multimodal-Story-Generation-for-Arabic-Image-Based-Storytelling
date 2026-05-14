
import fiftyone as fo
import fiftyone.zoo as foz

CLASSES = [

    # أشخاص
    "Person", "Boy", "Girl", "Man", "Woman", "Child",

    # حيوانات
    "Dog", "Cat", "Horse", "Bird", "Rabbit",

    # أشياء يومية
    "Book", "Ball", "Bicycle", "Car", "Motorcycle",
    "Backpack", "Handbag", "Umbrella",
    "Chair", "Table", "Couch",
    "Bed", "Laptop", "Mobile phone",
    "Bottle", "Cup", "Toy", "Doll",

    # أماكن/بيئات
    "House", "Building", "School", "Hospital",
    "Park", "Beach", "Street", "Kitchen",
    "Living room", "Classroom",

    # طبيعة
    "Tree", "Mountain", "River", "Sea",
    "Snow", "Rain", "Sun",

    # أنشطة شائعة
    "Sports equipment",
    "Skateboard",
    "Soccer ball",
    "Baseball bat",
    "Guitar",

]

NAME = "openimages_10k_story"

dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="train",
    label_types=["detections"],
    classes=CLASSES,
    max_samples=10_000,
)

# rename/save explicitly (يضمن التخزين باسم ثابت)
dataset.name = NAME
dataset.persistent = True
dataset.save()

print("✅ Downloaded:", len(dataset))
print("✅ Saved dataset name:", dataset.name)





