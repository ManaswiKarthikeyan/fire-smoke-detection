from PIL import Image, ImageFile
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import os
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
import random
from PIL import Image

# Fog augmentation (optional)
class AddFog:
    def __call__(self, img):
        fog_strength = random.uniform(0.1, 0.5)
        fog = Image.new("RGB", img.size, (255, 255, 255))
        return Image.blend(img, fog, fog_strength)

# Training augmentation pipeline
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.4, contrast=0.4),
    transforms.GaussianBlur(3),
    AddFog(),                 # synthetic fog smoke
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Validation/Test Transform
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ---- SAFE LOADER (skips damaged, huge, unreadable images) ----
def safe_loader(path):
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail((4096, 4096))  # shrink huge images
        return img
    except:
        print(f"[SKIPPED IMAGE] {path}")
        return None

# ---- PATCHED DATASET CLASS ----
class SafeImageFolder(datasets.ImageFolder):
    def __getitem__(self, index):
        path, target = self.samples[index]
        img = safe_loader(path)
        if img is None:
            # Skip this image by returning an empty dummy image
            img = Image.new("RGB", (224, 224))
        img = self.transform(img)
        return img, target

# ---- TRANSFORMS ----
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_path = "data/raw/classification/train"
val_path = "data/raw/classification/val"

# ---- LOAD DATASETS SAFELY ----
train_data = SafeImageFolder(train_path, transform=transform)
val_data = SafeImageFolder(val_path, transform=transform)

train_loader = DataLoader(train_data, batch_size=8, shuffle=True)
val_loader = DataLoader(val_data, batch_size=8, shuffle=False)

# ---- MODEL ----
model = models.mobilenet_v2(weights='MobileNet_V2_Weights.DEFAULT')
model.classifier[1] = nn.Linear(1280, 3)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\n🔥 SAFE TRAINING STARTED — NO FREEZES, NO BAD IMAGES 🔥\n")

# ---- TRAIN LOOP ----
for epoch in range(5):
    model.train()
    running_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1} | Loss: {running_loss:.3f}")

torch.save(model.state_dict(), "cnn_fire_smoke.pth")

print("\n🎉 TRAINING DONE! Model saved as cnn_fire_smoke.pth\n")

