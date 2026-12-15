# MathScript-ML — Handwritten Mathematical Symbol Recognition

MathScript-ML is a deep learning project focused on recognizing handwritten mathematical symbols using convolutional neural networks (CNNs). The models are trained on a custom dataset collected through the MathScript data collection platform.

The project explores different CNN architectures, training strategies, and the trade-off between classification accuracy and model efficiency.

## Dataset

- **Dataset version:** v001
- **Total images:** 3,500
- **Number of classes:** 40
- **Image dimensions:** 64 × 64 pixels
- **Image format:** Grayscale PNG
- **Classes:** Digits, mathematical operators, Greek letters, and other mathematical symbols.

All images are preprocessed through cropping, thresholding, resizing, and centering while preserving their aspect ratio.

The dataset is divided using stratified sampling:

| Split | Images | Percentage |
|---|---:|---:|
| Training | 2,450 | 70% |
| Validation | 525 | 15% |
| Testing | 525 | 15% |

## Features

- Custom CNN architectures implemented using PyTorch.
- Reusable data loading, training, and evaluation pipelines.
- Data augmentation and learning rate scheduling experiments.
- Lightweight architectures using adaptive average pooling.
- Automated model checkpointing and experiment result tracking.
- Performance analysis using learning curves, confusion matrices, classification reports, and misclassified samples.

## Experiment Results

All experiments use dataset version `v001` and are trained for 30 epochs.

| Experiment | Parameters | Val Accuracy | Macro F1 | Val Loss |
|---|---:|---:|---:|---:|
| CNN Baseline | 1,146,984 | 97.90% | 0.9791 | 0.0739 |
| CNN + Augmentation | 1,146,984 | **99.24%** | **0.9924** | **0.0249** |
| CNN + Scheduler | 1,146,984 | 97.90% | 0.9791 | 0.0719 |
| CNN + Augmentation + Scheduler | 1,146,984 | 99.05% | 0.9904 | 0.0267 |
| Lightweight CNN (1×1) | 114,792 | 76.38% | 0.7611 | 0.8257 |
| Compact CNN (2×2) | 163,944 | 98.29% | 0.9829 | 0.0804 |
| Compact CNN (4×4) | 360,552 | 98.29% | 0.9830 | 0.0417 |

Metrics correspond to the checkpoints selected based on minimum validation loss.

### Key Findings

- Data augmentation improved baseline validation accuracy from 97.90% to 99.24%.
- Learning rate scheduling did not provide a substantial improvement in the conducted experiments.
- Global average pooling significantly reduced model size but negatively affected classification performance.
- The 2×2 Compact CNN achieved 98.29% validation accuracy with approximately **85.71% fewer parameters** than the original CNN.
- The 4×4 Compact CNN achieved lower validation loss than the 2×2 variant at the cost of additional parameters.

## Project Structure

```text
Directory structure:
└── MathScript-ML/
    ├── notebooks/
    │   ├── 01_eda.ipynb
    │   ├── 02_experiment_analysis.ipynb
    │   └── 03_model_comparison.ipynb
    ├── README.md
    ├── requirements.txt
    ├── results/
    │   ├── cnn_augmented/
    │   │   ├── classification_report.csv
    │   │   ├── config.json
    │   │   ├── confusion_matrix.csv
    │   │   ├── evaluation.json
    │   │   ├── history.json
    │   │   ├── predictions.csv
    │   │   └── summary.json
    │   ├── cnn_augmented_scheduler/
    │   │   ├── classification_report.csv
    │   │   ├── config.json
    │   │   ├── confusion_matrix.csv
    │   │   ├── evaluation.json
    │   │   ├── history.json
    │   │   ├── predictions.csv
    │   │   └── summary.json
    │   ├── cnn_baseline/
    │   │   ├── classification_report.csv
    │   │   ├── config.json
    │   │   ├── confusion_matrix.csv
    │   │   ├── evaluation.json
    │   │   ├── history.json
    │   │   ├── predictions.csv
    │   │   └── summary.json
    │   ├── cnn_scheduler/
    │   │   ├── classification_report.csv
    │   │   ├── config.json
    │   │   ├── confusion_matrix.csv
    │   │   ├── evaluation.json
    │   │   ├── history.json
    │   │   ├── predictions.csv
    │   │   └── summary.json
    │   ├── compact_cnn_2x2_augmented/
    │   │   ├── classification_report.csv
    │   │   ├── config.json
    │   │   ├── confusion_matrix.csv
    │   │   ├── evaluation.json
    │   │   ├── history.json
    │   │   ├── predictions.csv
    │   │   └── summary.json
    │   ├── compact_cnn_4x4_augmented/
    │   │   ├── classification_report.csv
    │   │   ├── config.json
    │   │   ├── confusion_matrix.csv
    │   │   ├── evaluation.json
    │   │   ├── history.json
    │   │   ├── predictions.csv
    │   │   └── summary.json
    │   └── lightweight_cnn_augmented/
    │       ├── classification_report.csv
    │       ├── config.json
    │       ├── confusion_matrix.csv
    │       ├── evaluation.json
    │       ├── history.json
    │       ├── predictions.csv
    │       └── summary.json
    ├── scripts/
    │   ├── evaluate.py
    │   ├── preprocess.py
    │   ├── split.py
    │   └── train.py
    └── src/
        ├── data/
        │   ├── dataloader.py
        │   ├── dataset.py
        │   └── __init__.py
        ├── evaluation/
        │   ├── evaluator.py
        │   ├── visualization.py
        │   └── __init__.py
        ├── models/
        │   ├── cnn.py
        │   ├── compact_cnn.py
        │   ├── lightweight_cnn.py
        │   └── __init__.py
        ├── training/
        │   ├── trainer.py
        │   └── __init__.py
        └── __init__.py
```

Each experiment stores its configuration, training history, evaluation metrics, classification report, confusion matrix, and individual predictions in the `results/` directory.

## Getting Started

Install the required dependencies:

```bash
pip install -r requirements.txt
```

After placing the dataset in the appropriate local data directory, preprocess and split it:

```bash
python -m scripts.preprocess
python -m scripts.split
```

Configure the model and training parameters in `scripts/train.py` and start training:

```bash
python -m scripts.train
```

Use the notebooks to explore the dataset, analyze individual experiments, and compare model performance.

The dataset and model checkpoints are excluded from the repository.

## Technologies Used

Python · PyTorch · Torchvision · NumPy · Pandas · Scikit-learn · Pillow · Matplotlib · Seaborn · Jupyter Notebook

## Dataset Availability

The MathScript dataset is available through the GitHub Releases section of this repository.

Each dataset release includes raw images, preprocessed images, class mappings, metadata, and predefined training, validation, and test splits.

Download the desired dataset version and extract it into the project root directory before running the training scripts.

The dataset is versioned to maintain reproducibility across experiments.


## Future Work

- [ ] Implement a custom residual CNN.
- [ ] Experiment with ResNet18.
- [ ] Perform final test-set evaluation.
- [ ] Deploy the selected model through an interactive symbol recognition application.
