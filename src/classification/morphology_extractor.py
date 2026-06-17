
from __future__ import annotations
import numpy as np
from scipy import ndimage
from typing import Dict, Any
from src.detection.data_classes import DetectedLesion
from src.utils.logger import get_logger

log = get_logger(__name__)

class MorphologyExtractor:
    """
    Extracts geometric and density features from a lesion mask.
    """
    def extract(self, volume: np.ndarray, mask: np.ndarray, spacing: tuple) -> Dict[str, Any]:
        log.debug("Extracting morphological features")
        
        # 1. Basic Volume and Area
        voxel_vol = np.prod(spacing)
        volume_mm3 = np.sum(mask) * voxel_vol
        
        # 2. Sphericity Calculation
        # Sphericity = (pi^(1/3) * (6 * Vol)^(2/3)) / Area
        surface_area = self._calculate_surface_area(mask, spacing)
        if surface_area > 0:
            sphericity = (np.pi**(1/3) * (6 * volume_mm3)**(2/3)) / surface_area
        else:
            sphericity = 0.0
            
        # 3. Density Features
        lesion_hu = volume[mask > 0]
        if lesion_hu.size == 0:
            return {}
            
        stats = {
            "volume_mm3": float(volume_mm3),
            "sphericity": float(sphericity),
            "mean_hu": float(np.mean(lesion_hu)),
            "std_hu": float(np.std(lesion_hu)),
            "min_hu": float(np.min(lesion_hu)),
            "max_hu": float(np.max(lesion_hu)),
            "solid_ratio": float(np.sum(lesion_hu > 0) / lesion_hu.size)
        }
        
        return stats

    def _calculate_surface_area(self, mask: np.ndarray, spacing: tuple) -> float:
        # Simplified surface area using voxel-face counting
        # In professional use, we would use marching cubes (skimage.measure.marching_cubes)
        diff_z = np.diff(mask, axis=0, append=0)
        diff_y = np.diff(mask, axis=1, append=0)
        diff_x = np.diff(mask, axis=2, append=0)
        
        area = (np.sum(np.abs(diff_z)) * spacing[1] * spacing[2] +
                np.sum(np.abs(diff_y)) * spacing[0] * spacing[2] +
                np.sum(np.abs(diff_x)) * spacing[0] * spacing[1])
        return float(area)
