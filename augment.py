import os
import cv2
import random
import numpy as np
from albumentations import (
    HorizontalFlip, RandomRotate90, Rotate, RandomBrightnessContrast,
    Blur, GaussianBlur, RandomFog, RandomCrop, Resize, Compose
)
from albumentations.core.composition import OneOf

random.seed(42)
np.random.seed(42)

# Path where original processed dataset exists (after split)
INPUT_DIR = "data/processed/classification/train"
OUTPUT_DIR = "data/augmented/classification/train"

SMOKE_OVERLAY_DIR = "overlays/smoke"
FIRE_OVERLAY_DIR  = "overlays/fire"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_overlays(path):
    if not os.path.exists(path): return []
    return [cv2.imread(os.path.join(path, f), cv2.IMREAD_UNCHANGED)
            for f in os.listdir(path) if f.lower().endswith(("png"))]

smoke_overlays = load_overlays(SMOKE_OVERLAY_DIR)
fire_overlays  = load_overlays(FIRE_OVERLAY_DIR)

def blend_overlay(background, overlay):
    """Blend PNG overlay with alpha channel."""
    if overlay is None or overlay.shape[2] != 4:
        return background

    overlay_resized = cv2.resize(overlay, (background.shape[1], background.shape[0]))
    alpha = overlay_resized[:, :, 3] / 255.0
    for c in range(3):
        background[:, :, c] = (1 - alpha) * background[:, :, c] + alpha * overlay_resized[:, :, c]

    return background

augmentation = Compose([
    Resize(256, 256),  # Ensure minimum size
    RandomCrop(224, 224, p=1.0),  # Always valid now

    HorizontalFlip(p=0.5),
    RandomRotate90(p=0.3),
    Rotate(limit=12, p=0.5),
    RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.3, p=0.7),

    OneOf([
        Blur(blur_limit=3),
        GaussianBlur(blur_limit=3)
    ], p=0.3),

    RandomFog(p=0.2),
])


def augment_image(img, class_name):
    img_aug = augmentation(image=img)["image"]

    # synthetic overlay
    if class_name == "smoke" and smoke_overlays and random.random() < 0.4:
        overlay = random.choice(smoke_overlays)
        img_aug = blend_overlay(img_aug, overlay)

    if class_name == "fire" and fire_overlays and random.random() < 0.4:
        overlay = random.choice(fire_overlays)
        img_aug = blend_overlay(img_aug, overlay)

    return img_aug

def process_class(cls):
    in_path = os.path.join(INPUT_DIR, cls)
    out_path = os.path.join(OUTPUT_DIR, cls)
    os.makedirs(out_path, exist_ok=True)

    print(f"⚡ Processing {cls}...")

    for img_name in os.listdir(in_path):
        img_path = os.path.join(in_path, img_name)

        if not img_path.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img = cv2.imread(img_path)
        if img is None:
            print("❌ Failed to load:", img_path)
            continue

        for i in range(3):   # create 3 augmentations per image
            img_aug = augment_image(img.copy(), cls)
            save_path = os.path.join(out_path, f"{img_name[:-4]}_aug{i}.jpg")
            cv2.imwrite(save_path, img_aug)

for cls in os.listdir(INPUT_DIR):
    process_class(cls)

print("✨ Augmentation complete!")
