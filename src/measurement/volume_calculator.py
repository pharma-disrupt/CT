
from __future__ import annotations
import numpy as np
from typing import Dict, Any, Tuple
from src.preprocessing.data_classes import CTScan
from src.detection.data_classes import DetectedLesion
from src.utils.logger import get_logger

log = get_logger(__name__)

class VolumeCalculator:
    """
    High-precision volumetric measurement engine.
    """
    def calculate_volume(self, mask: np.ndarray, spacing: Tuple[float, float, float]) -> float:
        """
        Calculate volume of a binary mask in mm3.
        """
        voxel_vol = np.prod(spacing)
        total_voxels = np.sum(mask > 0)
        volume_mm3 = total_voxels * voxel_vol
        return float(volume_mm3)

    def get_organ_volumetry(self, scan: CTScan, segmentation_mask: np.ndarray) -> Dict[str, float]:
        """
        Calculate volumes for all segmented organs.
        """
        log.info(f"Calculating volumetry for scan {scan.scan_id}")
        volumes = {}
        unique_labels = np.unique(segmentation_mask)
        
        for label in unique_labels:
            if label == 0: continue
            organ_mask = (segmentation_mask == label)
            vol = self.calculate_volume(organ_mask, scan.spacing_mm)
            volumes[f"organ_{label}"] = vol
            
        return volumes
