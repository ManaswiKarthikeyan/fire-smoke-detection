import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

SAMPLES_PER_CLASS = 150
data_dir = "data/processed/classification"

# ---------------------------------------------------------
# TRANSFORMS
# ---------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# ---------------------------------------------------------
# LIMIT TO 150 IMAGES/CLASS
# ---------------------------------------------------------
def limit_dataset(dataset, samples):
    indices = []
    targets = np.array(dataset.targets)

    for cls in np.unique(targets):
        cls_idx = np.where(targets == cls)[0]
        np.random.shuffle(cls_idx)
        take = min(samples, len(cls_idx))
        indices.extend(cls_idx[:take])

    return Subset(dataset, indices)

train_full = datasets.ImageFolder(os.path.join(data_dir, "train"), transform)
val_full   = datasets.ImageFolder(os.path.join(data_dir, "val"), transform)
test_full  = datasets.ImageFolder(os.path.join(data_dir, "test"), transform)

train_ds = limit_dataset(train_full, SAMPLES_PER_CLASS)
val_ds   = limit_dataset(val_full, SAMPLES_PER_CLASS//2)
test_ds  = limit_dataset(test_full, SAMPLES_PER_CLASS//2)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=32, shuffle=False)
test_loader  = DataLoader(test_ds, batch_size=32, shuffle=False)

class_names = train_full.classes
print("Classes:", class_names)

# ---------------------------------------------------------
# CNN MODEL (PURE CNN — NOT RESNET)
# ---------------------------------------------------------
class FireSmokeCNN(nn.Module):
    def __init__(self):
        super(FireSmokeCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),   # 64x64

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),   # 32x32

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),   # 16x16
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*16*16, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, len(class_names))
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = FireSmokeCNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ---------------------------------------------------------
# TRAINING LOOP
# ---------------------------------------------------------
EPOCHS = 5
print("\n--- Training CNN Model ---\n")

for epoch in range(EPOCHS):
    model.train()
    total, correct = 0, 0
    running_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss/len(train_loader):.4f} | "
          f"Train Acc: {correct/total:.4f}")

# ---------------------------------------------------------
# TEST EVALUATION
# ---------------------------------------------------------
model.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = outputs.max(1)

        y_pred.extend(preds.cpu().numpy())
        y_true.extend(labels.numpy())

print("\n--- Test Classification Report ---\n")
print(classification_report(y_true, y_pred, target_names=class_names))

# ---------------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
            xticklabels=class_names, yticklabels=class_names)
plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()
