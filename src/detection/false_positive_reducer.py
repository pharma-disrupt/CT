
from __future__ import annotations
import numpy as np
from typing import List
from src.detection.data_classes import DetectedLesion
from src.utils.logger import get_logger

log = get_logger(__name__)

class FalsePositiveReducer:
    def filter(self, lesions: List[DetectedLesion], scan_volume: np.ndarray) -> List[DetectedLesion]:
        log.info(f"Reducing false positives for {len(lesions)} candidates")
        filtered = []
        for lesion in lesions:
            if lesion.volume_mm3 < 1.0:
                lesion.is_false_positive = True
                continue
            filtered.append(lesion)
        return filtered
