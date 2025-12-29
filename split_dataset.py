import os
import shutil
from sklearn.model_selection import train_test_split

# Correct source path
SOURCE = "data/raw/classification/train"
DEST = "data/processed/classification"

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif")

# Detect classes inside train/
CLASSES = [
    d for d in os.listdir(SOURCE)
    if os.path.isdir(os.path.join(SOURCE, d))
]

print("Classes:", CLASSES)

# Create destination structure
for split in ["train", "val", "test"]:
    for cls in CLASSES:
        os.makedirs(os.path.join(DEST, split, cls), exist_ok=True)

# Process each class
for cls in CLASSES:
    class_dir = os.path.join(SOURCE, cls)

    files = [
        f for f in os.listdir(class_dir)
        if os.path.isfile(os.path.join(class_dir, f))
        and f.lower().endswith(IMAGE_EXTS)
    ]

    print(f"{cls}: {len(files)} images")

    if len(files) == 0:
        continue

    train_files, temp = train_test_split(files, test_size=0.30, random_state=42)
    val_files, test_files = train_test_split(temp, test_size=0.50, random_state=42)

    def copy_list(items, split):
        for f in items:
            src = os.path.join(class_dir, f)
            dst = os.path.join(DEST, split, cls, f)
            try:
                shutil.copy2(src, dst)
            except Exception as e:
                print(f"[ERROR SKIPPED] {src}: {e}")

    copy_list(train_files, "train")
    copy_list(val_files, "val")
    copy_list(test_files, "test")

print("\n✔ Dataset split completed successfully.")
