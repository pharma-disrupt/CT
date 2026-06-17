
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Tuple
import numpy as np
from src.detection.data_classes import DetectedLesion
from src.utils.logger import get_logger

log = get_logger(__name__)

class TumourClassifier(nn.Module):
    """
    3D CNN for tumour classification. 
    Uses a ResNet-style backbone for feature extraction.
    """
    def __init__(self, num_classes: int = 5):
        super().__init__()
        
        # Feature Extractor (Simplified 3D ResNet block)
        self.conv1 = nn.Conv3d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(32)
        self.conv2 = nn.Conv3d(32, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(32)
        
        self.pool = nn.MaxPool3d(2)
        
        # Global Average Pooling -> Linear
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # x: [B, 1, D, H, W]
        identity = self.conv1(x)
        out = F.relu(self.bn1(identity))
        out = self.bn2(self.conv2(out))
        out += identity
        out = F.relu(out)
        
        out = self.pool(out)
        out = torch.mean(out, dim=(2, 3, 4)) # Global Avg Pool
        
        out = F.relu(self.fc1(out))
        out = self.fc2(out)
        return out

    def predict(self, lesion_crop: np.ndarray) -> Tuple[int, float]:
        """
        Predict tumour class and confidence.
        """
        self.eval()
        # Prepare tensor [1, 1, D, H, W]
        tensor = torch.from_numpy(lesion_crop).float().unsqueeze(0).unsqueeze(0).to("cuda")
        
        with torch.no_grad():
            logits = self.forward(tensor)
            probs = F.softmax(logits, dim=1)
            conf, pred = torch.max(probs, dim=1)
            
        return int(pred.item()), float(conf.item())
