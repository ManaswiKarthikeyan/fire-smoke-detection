import os

folder = "data/raw/classification/train/smoke"

print("\n📂 Checking:", folder)
for f in os.listdir(folder):
    path = os.path.join(folder, f)
    if not os.path.isfile(path):
        print("❌ NOT A FILE:", f)
