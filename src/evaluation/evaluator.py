import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def load_class_mapping(path):
    mapping = json.loads(Path(path).read_text(encoding='utf-8'))

    if all(str(k).isdigit() for k in mapping):
        return {int(k): str(v) for k, v in mapping.items()}
    
    return {int(v): str(k) for k, v in mapping.items()}


@torch.inference_mode()
def predict(model, dataloader, device):
    model.eval()
    labels, probabilities = [], []

    for images, targets in dataloader:
        probs = model(images.to(device)).softmax(dim=1)
        labels.append(targets.cpu())
        probabilities.append(probs.cpu())

    y_true = torch.cat(labels).numpy()
    y_probs = torch.cat(probabilities).numpy()

    return y_true, y_probs.argmax(axis=1), y_probs


def calculate_metrics(y_true, y_pred):

    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_precision': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_recall': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
    }


def evaluate_checkpoint(model, dataloader, device, results_dir, dataset_dir, splits_dir):
    
    results_dir = Path(results_dir)
    dataset_dir = Path(dataset_dir)

    checkpoint = torch.load(results_dir / 'best_model.pth', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])

    mapping = load_class_mapping(dataset_dir / 'class_mapping.json')
    ids = sorted(mapping)
    names = [mapping[i] for i in ids]

    y_true, y_pred, y_probs = predict(model, dataloader, device)

    metadata = pd.read_csv(Path(splits_dir) / 'val.csv', dtype={'symbol': str}, keep_default_na=False)

    if ids != list(range(y_probs.shape[1])):
        raise ValueError('Class mapping does not match model outputs.')
    
    if len(metadata) != len(y_true) or not np.array_equal(metadata['class_id'].to_numpy(), y_true):
        raise ValueError('Validation predictions do not match split order.')
    
    metrics = calculate_metrics(y_true, y_pred)

    if not np.isclose(metrics['accuracy'] * 100, checkpoint['val_accuracy'], atol=0.01):
        raise ValueError('Checkpoint accuracy mismatch. Check model and evaluation transforms.')
    
    correct = y_true == y_pred
    confidence = y_probs.max(axis=1)

    metrics.update({
        'split': 'validation', 'checkpoint_epoch': int(checkpoint['epoch']),
        'num_samples': len(y_true), 'correct_predictions': int(correct.sum()),
        'incorrect_predictions': int((~correct).sum()),
        'mean_correct_confidence': float(confidence[correct].mean()) if correct.any() else None,
        'mean_incorrect_confidence': float(confidence[~correct].mean()) if (~correct).any() else None,
    })

    report = pd.DataFrame(classification_report(y_true, y_pred, labels=ids,
        target_names=names, output_dict=True, zero_division=0)).T
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=ids), index=names, columns=names)
    predictions = pd.DataFrame(
        {
            'index': np.arange(len(y_true)), 'path': metadata['path'],
            'actual_class': y_true, 'predicted_class': y_pred,
            'actual_symbol': [mapping[i] for i in y_true],
            'predicted_symbol': [mapping[i] for i in y_pred],
            'confidence': confidence, 'correct': correct
        }
    )
    report.to_csv(results_dir / 'classification_report.csv', encoding='utf-8-sig')
    cm.to_csv(results_dir / 'confusion_matrix.csv', encoding='utf-8-sig')
    predictions.to_csv(results_dir / 'predictions.csv', index=False, encoding='utf-8-sig')
    (results_dir / 'evaluation.json').write_text(json.dumps(metrics, indent=4), encoding='utf-8')

    print(f"Validation accuracy: {metrics['accuracy']:.2%} | Macro F1: {metrics['macro_f1']:.4f}")
    
    return metrics
