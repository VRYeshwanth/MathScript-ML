import random
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from src.data.dataloader import create_dataloaders
from src.models.cnn import CustomCNN
from src.training.trainer import fit


ROOT_DIR = Path().cwd() / ".." / "MathScript-ML"

DATASET_VERSION = "v001"

IMAGE_DIR = ROOT_DIR / "data" / "processed" / DATASET_VERSION
SPLITS_DIR = ROOT_DIR / "data" / "splits" / DATASET_VERSION

NUM_CLASSES = 40
BATCH_SIZE = 64
NUM_WORKERS = 0
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0
DROPOUT = 0.3
EPOCHS = 2
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_loader, val_loader, _ = create_dataloaders(
        image_dir=IMAGE_DIR,
        splits_dir=SPLITS_DIR,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS
    )

    model = CustomCNN(
        num_classes=NUM_CLASSES,
        dropout=DROPOUT
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    print(f"Device: {device}")
    print(f"Model: {model.__class__.__name__}")
    print(f"Dataset version: {DATASET_VERSION}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {EPOCHS}")

    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=EPOCHS
    )

    print("\nTraining completed.")

    return history


if __name__ == "__main__":
    main()