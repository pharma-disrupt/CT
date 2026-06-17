
from __future__ import annotations
from pathlib import Path
from src.preprocessing.dicom_loader import DICOMSeriesLoader
from src.preprocessing.preprocessor import CTPreprocessor
from src.segmentation.segmentation_runner import SegmentationRunner
from src.detection.detection_pipeline import DetectionPipeline
from src.reporting.report_generator import ReportGenerator
from src.reporting.pdf_exporter import PDFExporter
from src.utils.logger import get_logger

log = get_logger(__name__)

class PipelineOrchestrator:
    """
    Bridges API requests to the actual ML pipeline.
    """
    def __init__(self):
        # Initialize all a-stage components
        self.loader = DICOMSeriesLoader()
        self.preprocessor = CTPreprocessor(config={}) # Load from config.yaml in real use
        self.seg_runner = SegmentationRunner(model_path=None) # Path to weights
        self.det_pipeline = DetectionPipeline(config={})
        self.report_gen = ReportGenerator()
        self.pdf_export = PDFExporter()

    def execute_all(self, scan_id: str) -> str:
        log.info(f"Orchestrating full pipeline for {scan_id}")
        
        # 1. Load & Preprocess
        raw_dir = Path(f"/app/data/raw_dicoms/{scan_id}")
        scans = self.loader.load_series(raw_dir)
        scan = scans[0] # Process primary series
        
        # Preprocess
        out_dir = Path(f"/app/data/preprocessed/{scan_id}")
        out_dir.mkdir(parents=True, exist_ok=True)
        scan_pre = self.preprocessor.preprocess(scan, out_dir)
        
        # 2. Segment
        seg_out_dir = Path(f"/app/data/outputs/{scan_id}/segmentation")
        seg_out_dir.mkdir(parents=True, exist_ok=True)
        mask = self.seg_runner.run(scan_pre, seg_out_dir)
        
        # 3. Detect
        lesions = self.det_pipeline.run(scan_pre, mask)
        
        # 4. Report
        report_data = self.report_gen.generate_summary(
            scan=scan_pre, 
            lesions=lesions, 
            volumetry={}, # Add call to VolumeCalculator
            staging={}, 
            radiomics={}
        )
        
        pdf_path = Path(f"/app/data/outputs/{scan_id}/final_report.pdf")
        self.pdf_export.export(report_data, pdf_path)
        
        return f"Completed. Report saved to {pdf_path}"
