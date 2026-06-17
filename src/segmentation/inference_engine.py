
from __future__ import annotations
import torch
import numpy as np
from pathlib import Path
from monai.inferers import sliding_window_inference
from src.preprocessing.data_classes import CTScan
from src.segmentation.segmentation_model import RefinementSegmentationModel
from src.utils.logger import get_logger

log = get_logger(__name__)

class SegmentationInferenceEngine:
    """
    Handles sliding window inference and TTA for 3D volumes.
    """
    def __init__(self, model: RefinementSegmentationModel, device: str = "cuda"):
        self.model = model
        self.device = device
        self.roi_size = (128, 128, 128)
        self.sw_batch_size = 4

    def predict(self, scan: CTScan) -> tuple[np.ndarray, np.ndarray]:
        """
        Predict mask and confidence map.
        """
        log.info(f"Running inference for scan {scan.scan_id}")
        
        # Prepare input tensor
        input_tensor = torch.from_numpy(scan.volume_hu).float().unsqueeze(0).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Sliding window inference to avoid OOM on 5070 Ti
            output = sliding_window_inference(
                input_tensor, 
                self.roi_size, 
                sw_batch_size=self.sw_batch_size, 
                predictor=self.model
            )
            
            # Probability map for confidence
            probs = torch.sigmoid(output)
            mask = torch.round(probs).cpu().numpy()[0, 0]
            conf = probs.cpu().numpy()[0, 0]
            
        return mask.astype(np.uint8), conf.astype(np.float32)
