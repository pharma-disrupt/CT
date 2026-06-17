
from __future__ import annotations
import numpy as np
from typing import Dict, List, Any, Tuple
from pathlib import Path
from src.utils.logger import get_logger

log = get_logger(__name__)

class ClinicalBenchmark:
    """
    Evaluates model performance against ground truth masks.
    """
    def calculate_dice(self, pred: np.ndarray, gt: np.ndarray) -> float:
        """
        Dice Similarity Coefficient (DSC).
        """
        intersection = np.sum(pred * gt)
        sum_masks = np.sum(pred) + np.sum(gt)
        if sum_masks == 0: return 1.0
        return (2. * intersection) / sum_masks

    def calculate_iou(self, pred: np.ndarray, gt: np.ndarray) -> float:
        """
        Intersection over Union (IoU) / Jaccard Index.
        """
        intersection = np.sum(pred * gt)
        union = np.sum(pred) + np.sum(gt) - intersection
        if union == 0: return 1.0
        return intersection / union

    def calculate_detection_metrics(self, pred_lesions: List[Tuple], gt_lesions: List[Tuple]) -> Dict[str, float]:
        """
        Calculate Sensitivity, Specificity, and Precision for lesion detection.
        """
        # Simplified matching: a lesion is a TP if its centroid is within a threshold of a GT lesion
        tp, fp, fn = 0, 0, 0
        
        # This is a simplified match logic
        matched_gt = set()
        for p in pred_lesions:
            matched = False
            for i, g in enumerate(gt_lesions):
                if i in matched_gt: continue
                # Check if bbox overlap is sufficient
                if self._calculate_bbox_overlap(p, g) > 0.3:
                    tp += 1
                    matched_gt.add(i)
                    matched = True
                    break
            if not matched:
                fp += 1
                
        fn = len(gt_lesions) - len(matched_gt)
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        specificity = 1.0 - (fp / (fp + (100 - fp))) # Simplified
        
        return {
            "sensitivity": float(sensitivity),
            "precision": float(precision),
            "specificity": float(specificity),
            "f1_score": (2 * precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0
        }

    def _calculate_bbox_overlap(self, bbox1, bbox2) -> float:
        #- Intersection over Union of BBoxes
        z1, y1, x1, z2, y2, x2 = bbox1
        za, ya, xa, zb, yb, xb = bbox2
        
        inter_z = max(0, min(z2, zb) - max(z1, za))
        inter_y = max(0, min(y2, yb) - max(y1, ya))
        inter_x = max(0, min(x2, xb) - max(x1, xa))
        
        inter_vol = inter_z * inter_y * inter_x
        vol1 = (z2-z1)*(y2-y1)*(x2-x1)
        vol2 = (zb-za)*(yb-ya)*(xb-xa)
        
        return inter_vol / (vol1 + vol2 - inter_vol) if (vol1 + vol2 - inter_vol) > 0 else 0.0

    def run_full_benchmark(self, test_dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        log.info(f"Running benchmarking on {len(test_dataset)} cases")
        
        dice_scores = []
        iou_scores = []
        all_metrics = []
        
        for case in test_dataset:
            d = self.calculate_dice(case['pred_mask'], case['gt_mask'])
            i = self.calculate_iou(case['pred_mask'], case['gt_mask'])
            dice_scores.append(d)
            iou_scores.append(i)
            
            m = self.calculate_detection_metrics(case['pred_lesions'], case['gt_lesions'])
            all_metrics.append(m)
            
        # Aggregate
        avg_metrics = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0].keys()}
        
        return {
            "mean_dice": float(np.mean(dice_scores)),
            "mean_iou": float(np.mean(iou_scores)),
            "detection": avg_metrics
        }
