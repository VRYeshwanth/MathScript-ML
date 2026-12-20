import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.data.dataset import MathScriptDataset
from src.models.residual_cnn import ResidualCNN


ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_VERSION = "v002"
EXPERIMENT_NAME = "residual_cnn_augmented_scheduler_seed42"

RESULTS_DIR = ROOT_DIR / "results" / DATASET_VERSION / EXPERIMENT_NAME
DATASET_DIR = ROOT_DIR / "data" / "processed" / DATASET_VERSION
SPLITS_DIR = ROOT_DIR / "data" / "splits" / DATASET_VERSION
OUTPUT_DIR = RESULTS_DIR / "test_evaluation"

CHECKPOINT_PATH = RESULTS_DIR / "best_model.pth"
TEST_CSV = SPLITS_DIR / "test.csv"

BATCH_SIZE = 64
NUM_WORKERS = 0


def load_class_mapping(path):
    mapping = json.loads(path.read_text(encoding="utf-8"))

    if all(str(k).isdigit() for k in mapping):
        return {
            int(k): str(v)
            for k, v in mapping.items()
        }

    return {
        int(v): str(k)
        for k, v in mapping.items()
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    config = json.loads((RESULTS_DIR / "config.json").read_text(encoding="utf-8"))

    if config["model"] != "ResidualCNN":
        raise ValueError("Checkpoint architecture mismatch.")

    for path in [CHECKPOINT_PATH, TEST_CSV,
                 DATASET_DIR / "class_mapping.json"]:

        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")


    test_transform = transforms.ToTensor()
    test_dataset = MathScriptDataset(
        csv_path=TEST_CSV,
        image_dir=DATASET_DIR,
        transform=test_transform
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        drop_last=False
    )

    metadata = pd.read_csv(
        TEST_CSV,
        dtype={"symbol": str},
        keep_default_na=False
    )
    print(f"Test samples: {len(test_dataset)}")


    model = ResidualCNN(
        num_classes=config["num_classes"],
        dropout=config["dropout"]
    ).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded checkpoint: {CHECKPOINT_PATH}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")

    criterion = nn.CrossEntropyLoss()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    total_loss = 0.0

    with torch.inference_mode():
        for images, targets in test_loader:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)

            loss = criterion(outputs, targets)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = probabilities.argmax(dim=1)
            total_loss += loss.item() * images.size(0)

            all_labels.extend(targets.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)
    y_probs = np.array(all_probabilities)

    test_loss = total_loss / len(test_dataset)

    mapping = load_class_mapping(DATASET_DIR / "class_mapping.json")
    class_ids = sorted(mapping)
    class_names = [mapping[i] for i in class_ids]

    if class_ids != list(range(y_probs.shape[1])):
        raise ValueError(
            "Class mapping does not match model outputs."
        )

    if len(metadata) != len(y_true):
        raise ValueError("Test metadata length mismatch.")

    if not np.array_equal(
        metadata["class_id"].to_numpy(dtype=int),
        y_true
    ):
        raise ValueError("Test predictions do not match test CSV order.")


    accuracy = accuracy_score(y_true, y_pred)
    macro_precision = precision_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )
    macro_recall = recall_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )
    macro_f1 = f1_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )
    weighted_f1 = f1_score(
        y_true, y_pred,
        average="weighted",
        zero_division=0
    )

    correct = (y_true == y_pred)
    confidence = y_probs.max(axis=1)

    metrics = {
        "split": "test",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "num_samples": len(y_true),
        "test_loss": float(test_loss),
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "correct_predictions": int(correct.sum()),
        "incorrect_predictions": int((~correct).sum()),
        "mean_correct_confidence": float(
            confidence[correct].mean()
        ) if correct.any() else None,
        "mean_incorrect_confidence": float(
            confidence[~correct].mean()
        ) if (~correct).any() else None
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "evaluation.json").write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        OUTPUT_DIR / "classification_report.csv",
        encoding="utf-8-sig"
    )
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=class_ids
    )

    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        OUTPUT_DIR / "confusion_matrix.csv",
        encoding="utf-8-sig"
    )

    predictions_df = pd.DataFrame({
        "index": np.arange(len(y_true)),
        "path": metadata["path"],
        "actual_class": y_true,
        "predicted_class": y_pred,
        "actual_symbol": [
            mapping[i] for i in y_true
        ],
        "predicted_symbol": [
            mapping[i] for i in y_pred
        ],
        "confidence": confidence,
        "correct": correct
    })

    predictions_df.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 50)
    print("FINAL TEST RESULTS")
    print("=" * 50)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=class_ids,
            target_names=class_names,
            zero_division=0
        )
    )
    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
