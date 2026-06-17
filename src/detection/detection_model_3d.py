
from __future__ import annotations
import torch
import torch.nn as nn
from src.utils.logger import get_logger

log = get_logger(__name__)

class LesionDetector3D(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 8):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 32, 3, padding=1), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(64, 128, 3, padding=1), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(128, num_classes), nn.Softmax(dim=1)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

    def load_weights(self, path: str):
        log.info(f"Loading weights from {path}")
        self.load_state_dict(torch.load(path, map_location='cuda'))
        self.eval()
