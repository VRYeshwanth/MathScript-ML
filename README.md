# MathScript-ML — Handwritten Mathematical Symbol Recognition

MathScript-ML is a deep learning project focused on recognizing individual handwritten mathematical symbols using convolutional neural networks (CNNs). The models are trained on a custom dataset collected through the MathScript data collection platform.

The project explores CNN architectures, data augmentation, learning rate scheduling, weight decay, dataset scaling, and the trade-off between classification accuracy and model efficiency.

## Dataset

| Property | v001 | v002 |
|---|---:|---:|
| Images collected | 3,500 | 10,425 |
| Number of classes | 40 | 40 |
| Image dimensions | 64 × 64 | 64 × 64 |
| Image format | Grayscale PNG | Grayscale PNG |

The classes include digits, mathematical operators, Greek letters, and other mathematical symbols. Images are preprocessed through cropping, thresholding, resizing, and centering while preserving their aspect ratio.

Each dataset version uses stratified sampling with a 70% training, 15% validation, and 15% test split. Version v001 contains 2,450 training, 525 validation, and 525 test images. Dataset snapshots and predefined splits are maintained separately for reproducibility.

## Features

- Custom CNN, lightweight CNN, compact CNN, and residual CNN architectures implemented in PyTorch.
- Adapted ResNet18 trained from scratch on grayscale symbol images.
- Reusable data loading, training, and evaluation pipelines.
- Data augmentation, learning rate scheduling, and weight decay experiments.
- Lightweight architectures using adaptive average pooling.
- Automated checkpointing and experiment result tracking.
- Multi-seed evaluation of shortlisted configurations.
- Analysis using learning curves, confusion matrices, classification reports, and misclassified samples.

## Experiment Results

A total of **33 training runs** were conducted: 19 on v001 and 14 on v002. All runs were trained for 30 epochs. The single-seed tables report seed 42 results, and metrics correspond to checkpoints selected by minimum validation loss rather than maximum validation accuracy.

### Dataset v001 — Architecture and training strategy exploration

| Experiment | Parameters | Val Accuracy | Macro F1 | Val Loss |
|---|---:|---:|---:|---:|
| CNN Baseline | 1,146,984 | 97.90% | 0.9791 | 0.0739 |
| CNN + Augmentation | 1,146,984 | 99.24% | 0.9924 | 0.0249 |
| CNN + Scheduler | 1,146,984 | 97.90% | 0.9791 | 0.0719 |
| CNN + Augmentation + Scheduler | 1,146,984 | 99.05% | 0.9904 | 0.0267 |
| Lightweight CNN (1×1) + Augmentation | 114,792 | 76.38% | 0.7611 | 0.8257 |
| Compact CNN (2×2) + Augmentation | 163,944 | 98.29% | 0.9829 | 0.0804 |
| Compact CNN (4×4) + Augmentation | 360,552 | 98.29% | 0.9830 | 0.0417 |
| Residual CNN + Augmentation | ~378K | 98.86% | 0.9885 | 0.0306 |
| Residual CNN + Augmentation + Scheduler | ~378K | 99.24% | 0.9923 | 0.0168 |
| ResNet18 + Augmentation | ~11.19M | 99.05% | 0.9903 | 0.0233 |
| ResNet18 + Augmentation + Scheduler | ~11.19M | **99.62%** | **0.9961** | **0.0121** |

### Dataset v002 — Model refinement

The strongest configurations from v001 were carried forward to v002. Additional experiments investigated weight decay and scheduling for selected architectures.

| Experiment | Val Accuracy | Macro F1 | Val Loss |
|---|---:|---:|---:|
| CNN + Augmentation | 98.15% | 0.9815 | 0.0608 |
| Compact CNN (2×2) + Augmentation | 98.40% | 0.9840 | 0.0701 |
| Residual CNN + Augmentation + Scheduler | 98.34% | 0.9833 | 0.0537 |
| ResNet18 + Augmentation + Scheduler | **98.98%** | **0.9898** | **0.0286** |
| Residual CNN + Augmentation + Scheduler + WD (1e-3) | 98.47% | 0.9846 | 0.0565 |
| Residual CNN + Augmentation + Scheduler + WD (1e-4) | 98.34% | 0.9834 | 0.0527 |
| Compact CNN (2×2) + Augmentation + Scheduler | 98.21% | 0.9821 | 0.0753 |
| Compact CNN (2×2) + Augmentation + Scheduler + WD (1e-4) | 98.08% | 0.9808 | 0.0806 |

WD denotes optimizer weight decay.

## Multi-Seed Analysis

Shortlisted configurations were evaluated using random seeds `42`, `123`, and `2026` with fixed dataset splits. Accuracy is reported as mean ± sample standard deviation in percentage points. Aggregates are calculated from rounded run metrics.

### v001

| Configuration | Mean Val Accuracy | Mean Macro F1 | Mean Val Loss |
|---|---:|---:|---:|
| CNN + Augmentation | 98.73% | 0.9873 | 0.0341 |
| Compact CNN (2×2) + Augmentation | 98.03% | 0.9804 | 0.0828 |
| Residual CNN + Augmentation + Scheduler | 99.43% | 0.9943 | 0.0202 |
| ResNet18 + Augmentation + Scheduler | **99.68%** | **0.9968** | **0.0116** |

### v002

| Configuration | Mean Val Accuracy | Mean Macro F1 | Mean Val Loss | Mean Training Time |
|---|---:|---:|---:|---:|
| Compact CNN (2×2) + Augmentation | 97.87% | 0.9786 | 0.0839 | 114.07 s |
| Residual CNN + Augmentation + Scheduler | 98.34% | 0.9833 | 0.0584 | 187.94 s |
| ResNet18 + Augmentation + Scheduler | **98.91%** | **0.9891** | **0.0318** | 510.76 s |

## Key Findings

- Data augmentation improved the original CNN's v001 seed 42 validation accuracy from 97.90% to 99.24%.
- The effect of learning rate scheduling varied by architecture and training configuration.
- Global average pooling (1×1) substantially reduced parameter count but degraded classification performance in the lightweight CNN experiment.
- The 2×2 Compact CNN retained strong accuracy with approximately 85.71% fewer parameters than the original CNN.
- The 4×4 Compact CNN achieved lower validation loss than its 2×2 counterpart on v001, at the cost of additional parameters.
- Weight decay did not demonstrate a consistent advantage in the v002 single-seed experiments. The small differences do not establish a reliable improvement across seeds.
- ResNet18 achieved the strongest mean validation accuracy and lowest mean validation loss on both dataset versions.
- Residual CNN offered a favorable accuracy–parameter trade-off, while Compact CNN provided the smallest shortlisted architecture.
- Validation accuracy was lower on v002 for the shared shortlisted configurations. Because the validation sets differ, this is not evidence by itself that recognition performance deteriorated.

## Model Selection

**Residual CNN + Augmentation + Scheduler** is the preferred candidate for balancing predictive performance and parameter efficiency on both dataset versions.

| Metric | v001 | v002 |
|---|---:|---:|
| Mean validation accuracy | 99.43% | 98.34% |
| Mean Macro F1 | 0.9943 | 0.9833 |
| Seed 42 checkpoint accuracy | 99.24% | 98.34% |
| Seed 42 checkpoint validation loss | 0.0168 | 0.0537 |

On v002, the residual model uses approximately 96.6% fewer parameters than ResNet18. ResNet18 remains the preferred configuration when maximizing validation accuracy is the sole objective.

The recommended v002 checkpoint is the seed 42 residual CNN checkpoint, selected by minimum validation loss across its three runs. Parameter counts are approximate for the residual and ResNet18 architectures. Parameter storage and training time do not establish inference latency.

## Project Structure

```text
MathScript-ML/
├── data/                         # Local dataset files (not tracked)
│   ├── raw/
│   ├── processed/
│   └── splits/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_experiment_analysis.ipynb
│   ├── 03_model_comparison.ipynb
│   └── 04_multiseed_analysis.ipynb
├── results/
│   ├── v001/
│   └── v002/
├── scripts/
│   ├── evaluate.py
│   ├── preprocess.py
│   ├── split.py
│   └── train.py
├── src/
│   ├── data/
│   │   ├── dataloader.py
│   │   └── dataset.py
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   └── visualization.py
│   ├── models/
│   │   ├── cnn.py
│   │   ├── lightweight_cnn.py
│   │   ├── compact_cnn.py
│   │   ├── residual_cnn.py
│   │   └── resnet18.py
│   └── training/
│       └── trainer.py
├── requirements.txt
└── README.md
```

Each experiment directory contains the following artifacts:

| File | Description |
|---|---|
| `config.json` | Model and training configuration |
| `history.json` | Per-epoch training and validation metrics |
| `summary.json` | Best checkpoint metrics and training summary |
| `evaluation.json` | Validation evaluation metrics |
| `classification_report.csv` | Per-class classification metrics |
| `confusion_matrix.csv` | Confusion matrix |
| `predictions.csv` | Individual predictions and confidence scores |
| `best_model.pth` | Best model checkpoint (stored locally) |

## Getting Started

Install the required dependencies from the project root:

```bash
pip install -r requirements.txt
```

Download the desired dataset version and place it in the appropriate local data directory. If starting from raw images, configure the dataset version and run preprocessing and splitting:

```bash
python -m scripts.preprocess
python -m scripts.split
```

If using an existing processed dataset release with predefined splits, reuse those splits rather than regenerating them.

Configure the dataset version, architecture, seed, and training parameters in `scripts/train.py`, then run:

```bash
python -m scripts.train
```

To evaluate an existing checkpoint, configure `scripts/evaluate.py` for the corresponding model and dataset version:

```bash
python -m scripts.evaluate
```

## Analysis Notebooks

| Notebook | Purpose |
|---|---|
| `01_eda.ipynb` | Dataset exploration and class distribution |
| `02_experiment_analysis.ipynb` | Individual experiment analysis, learning curves, and classification errors |
| `03_model_comparison.ipynb` | Comparison of model architectures and training strategies |

Select the appropriate dataset version and experiment directories before running the notebooks.

## Technologies Used

Python · PyTorch · Torchvision · NumPy · Pandas · Scikit-learn · Pillow · Matplotlib · Seaborn · Jupyter Notebook

## Dataset Availability

The MathScript dataset is distributed through the GitHub Releases section of this repository. Dataset releases include raw images, preprocessed images, class mappings, metadata, and predefined training, validation, and test splits.

Download the desired available release and extract it into the appropriate project directory. Dataset snapshots are versioned to support reproducibility across experiments. Dataset files and model checkpoints are excluded from the tracked repository.

## Limitations

- Reported results are validation metrics, not final held-out test metrics.
- Class-stratified splits are not writer-independent; samples from the same contributor may appear in different splits.
- Multi-seed results measure training variability on fixed splits, not variability across independent datasets.
- Cross-version validation comparisons are descriptive because the evaluation samples differ.
- The models classify individual symbols rather than complete handwritten mathematical expressions.

## Project Status

- [x] Implement custom CNN and lightweight architectures.
- [x] Implement a custom residual CNN.
- [x] Experiment with ResNet18.
- [x] Explore augmentation, scheduling, and weight decay.
- [x] Conduct multi-seed training experiments on v001 and v002.
- [x] Complete the planned training experiments.
- [ ] Perform final held-out test-set evaluation.
- [ ] Deploy the selected model through an interactive symbol recognition application.
