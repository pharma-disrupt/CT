
from __future__ import annotations
from pathlib import Path
import numpy as np
from loguru import logger
from src.preprocessing.data_classes import CTScan, OrientationCode
from src.utils.logger import get_logger

log = get_logger(__name__)

class TotalSegmentatorWrapper:
    """
    Wrapper for TotalSegmentator to provide a baseline segmentation.
    """
    def __init__(self, mode: str = "full", device: str = "cuda"):
        self.mode = mode # 'fast' or 'full'
        self.device = device
        try:
            from totalsegmentator.python_api import totalsegmentator
            self.ts_api = totalsegmentator
        except ImportError:
            log.error("TotalSegmentator not installed. Please run pip install TotalSegmentator")
            raise

    def segment(self, scan: CTScan, output_path: Path) -> np.ndarray:
        """
        Perform baseline segmentation.
        """
        log.info(f"Running TotalSegmentator in {self.mode} mode for scan {scan.scan_id}")
        
        # TotalSegmentator expects NifTI files on disk
        temp_input = output_path / "temp_input.nii.gz"
        temp_output = output_path / "ts_baseline.nii.gz"
        
        # Save current volume to disk for TS API
        import nibabel as nib
        img = nib.Nifti1Image(scan.volume_hu, scan.spacing_mm, scan.origin_mm)
        nib.save(img, str(temp_input))
        
        # Execute TS
        self.ts_api(
            temp_input, 
            temp_output, 
            task=self.mode, 
            mlmodel=True
        )
        
        # Load result
        res_img = nib.load(str(temp_output))
        mask = res_img.get_fdata().astype(np.uint8)
        
        log.info(f"Baseline segmentation complete for {scan.scan_id}")
        return mask
