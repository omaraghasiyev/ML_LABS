
import random
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])


def get_loaders(batch_size=128):
    data_root = Path(__file__).resolve().parents[2] / "data"

    full_train = datasets.FashionMNIST(
        root=str(data_root),
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.FashionMNIST(
        root=str(data_root),
        train=False,
        download=True,
        transform=transform
    )

    train_dataset, val_dataset = random_split(
        full_train,
        [55000, 5000],
        generator=torch.Generator().manual_seed(SEED)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train, val, test = get_loaders()

    print("Training samples:", len(train.dataset))
    print("Validation samples:", len(val.dataset))
    print("Testing samples:", len(test.dataset))

    images, labels = next(iter(train))

    print("Batch shape:", images.shape)
    print("Label shape:", labels.shape)
    print("Dataset ready!")
