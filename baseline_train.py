import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------
SAMPLES_PER_CLASS = 150    # << YOUR REQUEST: 150 per class
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# ---------------------------------------------------------
# TRANSFORMS
# ---------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

data_dir = "data/processed/classification"

# ---------------------------------------------------------
# LIMIT DATASET TO 150 IMAGES PER CLASS
# ---------------------------------------------------------
def limit_dataset(dataset, samples_per_class):
    indices = []
    targets = np.array(dataset.targets)

    for cls in np.unique(targets):   # fire, smoke
        cls_idx = np.where(targets == cls)[0]
        np.random.shuffle(cls_idx)

        take = min(samples_per_class, len(cls_idx))
        indices.extend(cls_idx[:take])

    return torch.utils.data.Subset(dataset, indices)

train_full = datasets.ImageFolder(os.path.join(data_dir, "train"), transform)
val_full   = datasets.ImageFolder(os.path.join(data_dir, "val"), transform)
test_full  = datasets.ImageFolder(os.path.join(data_dir, "test"), transform)

train_ds = limit_dataset(train_full, SAMPLES_PER_CLASS)
val_ds   = limit_dataset(val_full,   SAMPLES_PER_CLASS // 2)
test_ds  = limit_dataset(test_full,  SAMPLES_PER_CLASS // 2)

train_loader = torch.utils.data.DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_loader   = torch.utils.data.DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
test_loader  = torch.utils.data.DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

class_names = train_full.classes
print("Classes:", class_names)

# ---------------------------------------------------------
# MODEL: RESNET18
# ---------------------------------------------------------
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, len(class_names))

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ---------------------------------------------------------
# TRAINING LOOP
# ---------------------------------------------------------
EPOCHS = 3
print("\n--- Training (150 images/class) ---\n")

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0
    correct = 0
    total = 0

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

    print(f"Epoch {epoch+1}/{EPOCHS} | "
          f"Loss: {running_loss/len(train_loader):.4f} | "
          f"Acc: {correct/total:.4f}",
          flush=True)

# ---------------------------------------------------------
# TEST EVALUATION
# ---------------------------------------------------------
print("\n--- Evaluating Test Set ---\n")

model.eval()
y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = outputs.max(1)

        y_pred.extend(preds.cpu().numpy())
        y_true.extend(labels.numpy())

print(classification_report(y_true, y_pred, target_names=class_names))

# ---------------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()
