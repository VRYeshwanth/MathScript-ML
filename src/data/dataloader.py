from torch.utils.data import DataLoader
from src.data.dataset import MathScriptDataset
from torchvision import transforms
from pathlib import Path

def create_dataloaders(
    image_dir,
    splits_dir,
    batch_size=64,
    num_workers=0
):
    image_dir = Path(image_dir)
    splits_dir = Path(splits_dir)
    
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    train_dataset = MathScriptDataset(
        csv_path=splits_dir / "train.csv",
        image_dir=image_dir,
        transform=transform
    )

    val_dataset = MathScriptDataset(
        csv_path=splits_dir / "val.csv",
        image_dir=image_dir,
        transform=transform
    )

    test_dataset = MathScriptDataset(
        csv_path=splits_dir / "test.csv",
        image_dir=image_dir,
        transform=transform
    )

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False
    )

    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False
    )

    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False
    )

    return train_dataloader, val_dataloader, test_dataloader


ROOT_DIR = Path().cwd() / ".." / "MathScript-ML"
IMAGE_DIR = ROOT_DIR / "data" / "processed" / "v001"
SPLITS_DIR = ROOT_DIR / "data" / "splits" / "v001"

train_loader, val_loader, test_loader = create_dataloaders(
    image_dir=IMAGE_DIR,
    splits_dir=SPLITS_DIR,
    batch_size=64,
    num_workers=0
)

images, labels = next(iter(train_loader))

print(images.shape)
print(labels.shape)
print(images.dtype)
print(labels.dtype)