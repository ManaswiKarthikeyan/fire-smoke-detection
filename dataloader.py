import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import numpy as np
import random
import os

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Make CuDNN deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_loaders(
        data_dir="data/processed/classification",
        batch_size=32,
        img_size=224,
        seed=42
    ):

    set_seed(seed)

    # Basic transform (you can add augmentations here later)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    # Auto-discover classes from folder names
    train_path = os.path.join(data_dir, "train")
    val_path   = os.path.join(data_dir, "val")
    test_path  = os.path.join(data_dir, "test")

    train_ds = datasets.ImageFolder(train_path, transform=transform)
    val_ds   = datasets.ImageFolder(val_path,   transform=transform)
    test_ds  = datasets.ImageFolder(test_path,  transform=transform)

    # Seeded loaders
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)


    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=2
    )

    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=2
    )

    return train_loader, val_loader, test_loader
