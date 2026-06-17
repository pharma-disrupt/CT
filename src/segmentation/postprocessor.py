
from __future__ import annotations
import numpy as np
from scipy import ndimage
from src.utils.logger import get_logger

log = get_logger(__name__)

class SegmentationPostProcessor:
    """
    Cleans up raw segmentation masks.
    """
    def clean_mask(self, mask: np.ndarray, min_size: int = 100) -> np.ndarray:
        """
        Remove small disconnected components (noise).
        """
        log.debug("Cleaning mask with Connected Component Analysis")
        
        cleaned_mask = np.zeros_like(mask)
        labels, num_features = ndimage.label(mask)
        
        for i in range(1, num_features + 1):
            component = (labels == i)
            if np.sum(component) >= min_size:
                cleaned_mask[component] = 1
                
        return cleaned_mask

    def enforce_anatomical_constraints(self, multi_organ_mask: np.ndarray) -> np.ndarray:
        """
        Ensure a voxel only belongs to one organ (Argmax logic).
        """
        # If input is a stack of binary masks, convert to label map
        if multi_organ_mask.ndim == 4:
            return np.argmax(multi_organ_mask, axis=0)
        return multi_organ_mask
