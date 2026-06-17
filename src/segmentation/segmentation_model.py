
from __future__ import annotations
import torch
import torch.nn as nn
from monai.networks.nets import AttentionUnet
from src.utils.logger import get_logger

log = get_logger(__name__)

class RefinementSegmentationModel(nn.Module):
    """
    Refinement model using a 3D Attention U-Net architecture.
    """
    def __init__(self, in_channels: int = 1, out_channels: int = 1):
        super().__init__()
        # MONAI AttentionUnet is a gold standard for medical imaging
        self.model = AttentionUnet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
        )

    def forward(self, x):
        # x: [B, C, D, H, W]
        return self.model(x)

    def load_weights(self, path: str):
        log.info(f"Loading refinement weights from {path}")
        self.load_state_dict(torch.load(path, map_location='cuda'))
        self.eval()
