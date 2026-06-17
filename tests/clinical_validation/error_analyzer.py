
from __future__ import annotations
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from src.utils.logger import get_logger

log = get_logger(__name__)

class ErrorAnalyzer:
    """
    Extracts Confident Failures (False Positives and False Negatives).
    """
    def analyze_failures(self, scan_volume: np.ndarray, pred_mask: np.ndarray, gt_mask: np.ndarray, conf_map: np.ndarray, output_dir: Path):
        log.info("Analyzing segmentation errors")
        
        # False Positives: Pred=1, GT=0
        fp_mask = (pred_mask == 1) & (gt_mask == 0)
        # False Negatives: Pred=0, GT=1
        fn_mask = (pred_mask == 0) & (gt_mask == 1)
        
        # Find a "Confident" False Positive (High confidence, but wrong)
        if np.any(fp_mask):
            fp_coords = np.argwhere(fp_mask)
            # Find voxel with max confidence in FP region
            max_conf_idx = np.argmax(conf_map[fp_mask])
            # In a real scenario, we would crop this region and save as NIfTI
            log.warning(f"Found Confident False Positive at idx {max_conf_idx} with conf {conf_map[fp_mask][max_conf_idx]}")
            
        # Save error maps
        import nibabel as nib
        nib.save(nib.Nifti1Image(fp_mask.astype(np.uint8), (1,1,1), (0,0,0)), output_dir / "fp_mask.nii.gz")
        nib.save(nib.Nifti1Image(fn_mask.astype(np.uint8), (1,1,1), (0,0,0)), output_dir / "fn_mask.nii.gz")
