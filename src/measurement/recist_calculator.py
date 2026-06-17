
from __future__ import annotations
import numpy as np
from typing import Tuple, Dict, Any
from src.detection.data_classes import DetectedLesion
from src.utils.logger import get_logger

log = get_logger(__name__)

class RECISTCalculator:
    """
    Implements RECIST 1.1 standards for tumour measurement.
    """
    def calculate_longest_diameter(self, mask: np.ndarray, spacing: Tuple[float, float, float]) -> float:
        """
        Find the longest diameter of a lesion in the axial plane.
        """
        # Find the slice with the maximum area
        slice_sums = np.sum(mask, axis=(1, 2))
        max_slice_idx = np.argmax(slice_sums)
        slice_2d = mask[max_slice_idx]
        
        # Find the maximum distance between any two points in the mask (simplified)
        coords = np.argwhere(slice_2d > 0)
        if coords.size == 0: return 0.0
        
        # We approximate the diameter by the bounding box diagonal in the 2D slice
        # For professional accuracy, we would use a rotating calipers algorithm
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        
        dy = (y_max - y_min) * spacing[1]
        dx = (x_max - x_min) * spacing[2]
        
        return float(np.sqrt(dx**2 + dy**2))

    def evaluate_response(self, baseline_sld: float, current_sld: float) -> str:
        """
        Determine response based on Sum of Longest Diameters (SLD).
        """
        pct_change = ((current_sld - baseline_sld) / baseline_sld) * 100
        
        if pct_change <= -30: return "Partial Response (PR)"
        if pct_change >= 20: return "Progressive Disease (PD)"
        return "Stable Disease (SD)"
