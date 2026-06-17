
from __future__ import annotations
import numpy as np
from typing import List, Dict, Any
from src.preprocessing.data_classes import CTScan
from src.detection.data_classes import DetectedLesion, LesionCategory, LesionPriority
from src.utils.logger import get_logger

log = get_logger(__name__)

class HUAnomalyDetector:
    def __init__(self, config: Dict[str, Any]):
        self.thresholds = config.get("detection", {}).get("hu_thresholds", {})

    def detect(self, scan: CTScan, organ_mask: np.ndarray, organ_label: str) -> List[DetectedLesion]:
        log.info(f"Scanning {organ_label} for HU anomalies in scan {scan.scan_id}")
        organ_voxels = scan.volume_hu[organ_mask > 0]
        if organ_voxels.size == 0: return []

        lesions = []
        bounds = self.thresholds.get(organ_label, {"min": -100, "max": 200})
        anomaly_mask = (scan.volume_hu < bounds["min"]) | (scan.volume_hu > bounds["max"])
        anomaly_mask &= (organ_mask > 0)
        
        from scipy import ndimage
        labeled, num_features = ndimage.label(anomaly_mask)
        
        for i in range(1, num_features + 1):
            component = (labeled == i)
            if np.sum(component) < 8: continue
            mean_hu = np.mean(scan.volume_hu[component])
            
            category = LesionCategory.OTHER
            priority = LesionPriority.LOW
            if mean_hu > 200:
                category = LesionCategory.CALCIFICATION
                priority = LesionPriority.MEDIUM
            elif mean_hu < -50:
                category = LesionCategory.FATTY
                priority = LesionPriority.LOW
            else:
                category = LesionCategory.SOLID_MASS
                priority = LesionPriority.HIGH
                
            coords = np.argwhere(component)
            zmin, ymin, xmin = coords.min(axis=0)
            zmax, ymax, xmax = coords.max(axis=0)
            spacing = scan.spacing_mm
            bbox_mm = (zmin*spacing[0], ymin*spacing[1], xmin*spacing[2], zmax*spacing[0], ymax*spacing[1], xmax*spacing[2])
            
            lesions.append(DetectedLesion(
                lesion_id=f"{organ_label}_{i}", host_organ=organ_label, category=category, priority=priority,
                bbox_mm=bbox_mm, confidence=0.6, mean_hu=float(mean_hu),
                volume_mm3=float(np.sum(component) * np.prod(spacing)),
                max_diameter_mm=float(np.max(coords, axis=0) - np.min(coords, axis=0)),
                metadata={}
            ))
        return lesions
