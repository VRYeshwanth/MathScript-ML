from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms
from src.data.dataset import MathScriptDataset

def create_dataloaders(
    image_dir,
    splits_dir,
    batch_size=64,
    num_workers=0,
    train_transform=None,
    eval_transform=None
):
    image_dir = Path(image_dir)
    splits_dir = Path(splits_dir)

    if train_transform is None:
        train_transform = transforms.ToTensor()

    if eval_transform is None:
        eval_transform = transforms.ToTensor()

    train_dataset = MathScriptDataset(
        csv_path=splits_dir / "train.csv",
        image_dir=image_dir,
        transform=train_transform
    )

    val_dataset = MathScriptDataset(
        csv_path=splits_dir / "val.csv",
        image_dir=image_dir,
        transform=eval_transform
    )

    test_dataset = MathScriptDataset(
        csv_path=splits_dir / "test.csv",
        image_dir=image_dir,
        transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False
    )

    return train_loader, val_loader, test_loader