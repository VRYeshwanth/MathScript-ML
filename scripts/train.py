import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn, optim
from torchvision import transforms
from src.data.dataloader import create_dataloaders
from src.models.resnet18 import ResNet18
from src.training.trainer import fit
from src.evaluation.evaluator import evaluate_checkpoint

ROOT_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT_NAME = 'resnet18_augmented_scheduler'
DATASET_VERSION = 'v001'
NUM_CLASSES = 40
BATCH_SIZE = 64
NUM_WORKERS = 0
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0
DROPOUT = 0.3
EPOCHS = 30
SEEDS = [123, 2026]


def main(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset_dir = ROOT_DIR / 'data' / 'processed' / DATASET_VERSION
    splits_dir = ROOT_DIR / 'data' / 'splits' / DATASET_VERSION

    experiment_name = f"{EXPERIMENT_NAME}_seed{seed}"
    results_dir = ROOT_DIR / "results" / DATASET_VERSION / experiment_name

    train_transform = transforms.Compose([
        transforms.RandomAffine(
            degrees=10,
            translate=(0.1, 0.1),
            scale=(0.8, 1.1)
        ),
        transforms.ToTensor(),
    ])
    eval_transform = transforms.ToTensor()

    train_loader, val_loader, _ = create_dataloaders(dataset_dir, splits_dir,
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
        train_transform=train_transform, eval_transform=eval_transform)
    
    model = ResNet18(num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer=optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6
    )

    results_dir.mkdir(parents=True, exist_ok=False)

    config = dict(
        experiment_name=experiment_name,
        model=model.__class__.__name__,
        dataset_version=DATASET_VERSION,
        seed=seed,
        num_classes=NUM_CLASSES,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        dropout=DROPOUT,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        optimizer=optimizer.__class__.__name__,
        loss=criterion.__class__.__name__,
        scheduler=repr(scheduler) if scheduler is not None else None,
        train_transform=str(train_transform),
        eval_transform=str(eval_transform),
        checkpoint_criterion='val_loss',
        device=str(device),
        train_samples=len(train_loader.dataset),
        val_samples=len(val_loader.dataset),
        pytorch_version=str(torch.__version__))
    (results_dir / 'config.json').write_text(json.dumps(config, indent=4), 
    encoding='utf-8')

    print(f'Experiment: {EXPERIMENT_NAME} | Device: {device}')

    fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=EPOCHS,
        results_dir=results_dir,
        scheduler=scheduler
    )

    evaluate_checkpoint(model, val_loader, device, results_dir, dataset_dir, splits_dir)

    print(f'Results saved to: {results_dir}')


if __name__ == '__main__':
    for seed in SEEDS:
        print(f"\n{'=' * 50}")
        print(f"Running {EXPERIMENT_NAME} | Seed: {seed}")
        print(f"{'=' * 50}\n")

        main(seed)
