import pandas as pd
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset

class MathScriptDataset(Dataset):

    def __init__(self, csv_path, image_dir, transform=None):
        self.csv_path = csv_path
        self.image_dir = Path(image_dir)
        self.transform = transform

        self.df = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        item = self.df.iloc[idx]
        image_path = item['path']
        class_id = int(item['class_id'])

        img_path = self.image_dir / image_path
        with Image.open(img_path) as image:
            img = image.convert("L")

        if self.transform is not None:
            img = self.transform(img)

        return img, class_id