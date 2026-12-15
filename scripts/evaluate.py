import json
from pathlib import Path
import torch
from torchvision import transforms
from src.models.cnn import CustomCNN
from src.data.dataloader import create_dataloaders
from src.evaluation.evaluator import evaluate_checkpoint

ROOT_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT_NAME = 'cnn_baseline'

def main():
    results_dir = ROOT_DIR / 'results' / EXPERIMENT_NAME
    config = json.loads((results_dir / 'config.json').read_text(encoding='utf-8'))
    dataset_dir = ROOT_DIR / 'data' / 'processed' / config['dataset_version']
    splits_dir = ROOT_DIR / 'data' / 'splits' / config['dataset_version']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if config['model'] != 'CustomCNN':
        raise ValueError('Set the matching architecture and transforms in evaluate.py first.')
    
    model = CustomCNN(
        num_classes=config['num_classes'],
        dropout=config['dropout']
    ).to(device)

    _, val_loader, _ = create_dataloaders(
        dataset_dir,
        splits_dir,
        batch_size=config['batch_size'],
        num_workers=0,
        eval_transform=transforms.ToTensor()
    )
    
    evaluate_checkpoint(model, val_loader, device, results_dir, dataset_dir, splits_dir)


if __name__ == '__main__':
    main()
