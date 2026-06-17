
from __future__ import annotations
from pathlib import Path
import numpy as np
from src.preprocessing.data_classes import CTScan
from src.segmentation.totalsegmentator_wrapper import TotalSegmentatorWrapper
from src.segmentation.inference_engine import SegmentationInferenceEngine
from src.segmentation.segmentation_model import RefinementSegmentationModel
from src.segmentation.postprocessor import SegmentationPostProcessor
from src.utils.logger import get_logger, audit_logger

log = get_logger(__name__)

class SegmentationRunner:
    """
    Main orchestrator for the segmentation pipeline.
    """
    def __init__(self, model_path: str = None):
        self.ts_baseline = TotalSegmentatorWrapper(mode="full")
        self.post_proc = SegmentationPostProcessor()
        
        # Setup refinement model if weights provided
        self.refinement_model = None
        if model_path:
            model = RefinementSegmentationModel()
            model.load_weights(model_path)
            self.engine = SegmentationInferenceEngine(model)
            self.refinement_model = model

    def run(self, scan: CTScan, output_dir: Path) -> np.ndarray:
        log.info(f"Starting segmentation pipeline for {scan.scan_id}")
        
        # 1. Baseline
        baseline_mask = self.ts_baseline.segment(scan, output_dir)
        
        # 2. Refinement (Optional)
        if self.refinement_model:
            log.info("Applying refinement model to high-priority organs...")
            refine_mask, confidence = self.engine.predict(scan)
            # Combine baseline and refinement (Fusion logic)
            final_mask = np.where(refine_mask > 0, refine_mask, baseline_mask)
        else:
            final_mask = baseline_mask
            
        # 3. Post-Processing
        final_mask = self.post_proc.clean_mask(final_mask)
        
        # Audit Log
        audit_logger.log_model_prediction(
            scan_id=scan.scan_id,
            model_name="TotalSegmentator + AttentionUnet",
            model_version="1.0.0",
            prediction_summary={"num_structures": 104},
            inference_time_s=0.0 # Simplified for now
        )
        
        return final_mask
