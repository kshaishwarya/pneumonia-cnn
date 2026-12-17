from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms(img_size: int = 224):
    train_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


def make_loaders(data_dir, batch_size=32, img_size=224, val_frac=0.2,
                 seed=42, num_workers=2):
    """Build train/val/test loaders.

    The Kaggle 'val' folder is tiny (16 images), so we hold out `val_frac`
    of the training folder for validation instead.
    """
    data_dir = Path(data_dir)
    train_tf, eval_tf = get_transforms(img_size)

    # Two views of the same folder: augmented for training, clean for validation.
    full_train = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    full_val = datasets.ImageFolder(data_dir / "train", transform=eval_tf)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_tf)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(full_train), generator=g).tolist()
    n_val = int(len(perm) * val_frac)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_ds = Subset(full_train, train_idx)
    val_ds = Subset(full_val, val_idx)

    train_targets = torch.tensor([full_train.targets[i] for i in train_idx])
    class_counts = torch.bincount(train_targets, minlength=len(full_train.classes))

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers),
    }
    return loaders, full_train.classes, class_counts
