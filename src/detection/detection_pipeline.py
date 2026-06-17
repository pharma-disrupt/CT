
from __future__ import annotations
from pathlib import Path
from typing import List
import numpy as np
import torch
from src.preprocessing.data_classes import CTScan
from src.detection.data_classes import DetectedLesion
from src.detection.hu_anomaly_detector import HUAnomalyDetector
from src.detection.detection_model_3d import LesionDetector3D
from src.detection.false_positive_reducer import FalsePositiveReducer
from src.detection.organ_specific.lung_detector import LungDetector
from src.detection.organ_specific.liver_detector import LiverDetector
from src.utils.logger import get_logger, audit_logger

log = get_logger(__name__)

class DetectionPipeline:
    def __init__(self, config: dict, model_path: str = None):
        self.hu_detector = HUAnomalyDetector(config)
        self.fp_reducer = FalsePositiveReducer()
        self.model = LesionDetector3D()
        if model_path: self.model.load_weights(model_path)
        self.model.to("cuda")
        self.specialists = {"lung": LungDetector(), "liver": LiverDetector()}

    def run(self, scan: CTScan, segmentation_mask: np.ndarray) -> List[DetectedLesion]:
        log.info(f"Executing detection pipeline for scan {scan.scan_id}")
        all_lesions = []
        unique_labels = np.unique(segmentation_mask)
        for label in unique_labels:
            if label == 0: continue
            organ_name = f"organ_{label}"
            organ_mask = (segmentation_mask == label)
            candidates = self.hu_detector.detect(scan, organ_mask, organ_name)
            for lesion in candidates:
                crop = self._get_lesion_crop(scan.volume_hu, lesion.bbox_mm, scan.spacing_mm)
                tensor_crop = torch.from_numpy(crop).float().unsqueeze(0).unsqueeze(0).to("cuda")
                with torch.no_grad():
                    pred = self.model(tensor_crop)
                    lesion.confidence = torch.max(pred).item()
            if organ_name in self.specialists:
                for lesion in candidates:
                    lesion.metadata.update(self.specialists[organ_name].analyze(lesion, None))
            all_lesions.extend(candidates)
        final_lesions = self.fp_reducer.filter(all_lesions, scan.volume_hu)
        audit_logger.log_action("system", "RUN_DETECTION", scan.scan_id, "SUCCESS", {"lesions_found": len(final_lesions)})
        return final_lesions

    def _get_lesion_crop(self, volume, bbox, spacing):
        zmin, ymin, xmin, zmax, ymax, xmax = [int(b/s) for b, s in zip(bbox, spacing)]
        zmin, zmax = max(0, zmin), min(volume.shape[0], zmax)
        ymin, ymax = max(0, ymin), min(volume.shape[1], ymax)
        xmin, xmax = max(0, xmin), min(volume.shape[2], xmax)
        crop = volume[zmin:zmax, ymin:ymax, xmin:xmax]
        padded = np.zeros((32, 32, 32), dtype=np.float32)
        sz = min(crop.shape, (32, 32, 32))
        padded[:sz[0], :sz[1], :sz[2]] = crop[:sz[0], :sz[1], :sz[2]]
        return padded
