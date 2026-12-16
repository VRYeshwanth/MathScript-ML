import torch
from torch import nn
from torchvision.models import resnet18

class ResNet18(nn.Module):
    def __init__(self, num_classes=40, dropout=0.3):
        super().__init__()

        self.model = resnet18(weights=None)

        self.model.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.model.maxpool = nn.Identity()

        self.model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.model.fc.in_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)