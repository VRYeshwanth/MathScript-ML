import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

DATASET_VERSION = "v002"

DIR_PATH = (Path.cwd() / ".." / "MathScript-ML" / "data" / "processed" / DATASET_VERSION).resolve()
METADATA_PATH = DIR_PATH / "metadata.csv"

metadata = pd.read_csv(METADATA_PATH)

stratify_col = metadata['symbol'] if "symbol" in metadata.columns else None
train_df, temp_df = train_test_split(
    metadata,
    test_size=0.3,
    random_state=42,
    stratify=stratify_col
)

temp_stratify = temp_df['symbol'] if stratify_col is not None else None
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42,
    stratify=temp_stratify
)

SPLITS_DIR = (Path.cwd() / ".." / "MathScript-ML" / "data" / "splits" / DATASET_VERSION).resolve()
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(SPLITS_DIR / "train.csv", index=False)
val_df.to_csv(SPLITS_DIR / "val.csv", index=False)
test_df.to_csv(SPLITS_DIR / "test.csv", index=False)

print(f"Total: {len(metadata)} | Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")