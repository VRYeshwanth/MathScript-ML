import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image


def plot_curves(history, best_epoch):
    epochs = range(1, len(history['train_loss']) + 1)

    for metric in ('loss', 'accuracy'):
        plt.figure(figsize=(10, 4))

        for split in ('train', 'val'):
            plt.plot(epochs, history[f'{split}_{metric}'], label=split)
        
        plt.axvline(best_epoch, linestyle='--', label='Best checkpoint')
        plt.xlabel('Epoch')
        plt.ylabel(metric + (' (%)' if metric == 'accuracy' else ''))

        plt.legend()
        plt.grid(alpha=.3)
        plt.tight_layout()
        plt.show()
    
    if 'learning_rate' in history:
        plt.figure(figsize=(10, 3))
        plt.plot(epochs, history['learning_rate'])

        plt.xlabel('Epoch')
        plt.ylabel('Learning rate')
        plt.tight_layout()
        plt.show()


def plot_confusion_matrix(cm, errors_only=False):

    values = cm.to_numpy().copy()
    if errors_only:
        np.fill_diagonal(values, 0)
    
    plt.figure(figsize=(15, 13))
    sns.heatmap(values, mask=(values == 0), annot=True, fmt='d',
                cmap='Reds' if errors_only else 'Blues',
                xticklabels=cm.columns, yticklabels=cm.index, square=True)
    
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.show()


def plot_class_f1(report, class_names):
    scores = report.loc[class_names, 'f1-score'].sort_values()
    plt.figure(figsize=(9, 11))
    plt.barh(scores.index, scores * 100)
    plt.xlabel('F1 (%)')
    plt.xlim(0, 105)
    plt.tight_layout()
    plt.show()


def plot_misclassified_images(predictions, dataset_dir, limit=40):
    errors = predictions.loc[~predictions['correct']].sort_values('confidence', ascending=False).head(limit)
    if errors.empty:
        print('No incorrect predictions.')
        return
    
    cols = 4
    rows = math.ceil(len(errors) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 3), squeeze=False)

    for ax in axes.flat:
        ax.axis('off')
    
    for ax, row in zip(axes.flat, errors.itertuples(index=False)):
        with Image.open(Path(dataset_dir) / row.path) as image:
            ax.imshow(image.convert('L'), cmap='gray', vmin=0, vmax=255)
        ax.set_title(f'Actual: {row.actual_symbol}\nPredicted: {row.predicted_symbol}\nConfidence: {row.confidence:.1%}')
    
    fig.tight_layout()
    plt.show()


def plot_confidence_distribution(predictions):
    plt.figure(figsize=(9, 4))

    for correct in (True, False):
        values = predictions.loc[predictions['correct'] == correct, 'confidence']
        if len(values):
            plt.hist(values, bins=np.linspace(0, 1, 21), weights=np.ones(len(values))/len(values),
                     alpha=.6, label='Correct' if correct else 'Incorrect')
            
    plt.xlabel('Confidence')
    plt.ylabel('Fraction within group')
    plt.legend()
    plt.tight_layout()
    plt.show()
