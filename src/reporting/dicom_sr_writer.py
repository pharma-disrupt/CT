
from __future__ import annotations
from pathlib import Path
from src.reporting.report_generator import ReportData
from src.utils.logger import get_logger

log = get_logger(__name__)

class DICOMSRWriter:
    """
    Writes results as a DICOM Structured Report (SR) for PACS integration.
    """
    def write_sr(self, data: ReportData, output_path: Path):
        log.info(f"Creating DICOM SR at {output_path}")
        
        try:
            import pydicom
            from pydicom.dataset import Dataset, FileDataset
            
            # create a basic DICOM file
            file_meta = pydicom.dataset.FileMetaDataset()
            ds = FileDataset(output_path, {}, file_meta=file_meta, preamble_len=0, transfer_syntax_uid=pydicom.uid.ExplicitVRLittleEndian)
            
            # Basic DICOM tags
            ds.PatientID = data.patient_id_anon
            ds.StudyInstanceUID = "1.2.3.4.5.6.7" # Placeholder
            ds.SeriesDescription = "AI-Generated SR Report"
            
            # In a real SR, we would use a complex Content Sequence (Sequence of Content Items)
            # detailing each lesion. Here we store a summary in a comment field.
            ds.PatientComments = f"Findings: {len(data.findings)} lesions. Conclusion: {data.overall_conclusion}"
            
            ds.save_as(str(output_path))
            log.info("DICOM SR successfully written.")
            
        except ImportError:
            log.error("pydicom not installed. Cannot write DICOM SR.")
        except Exception as e:
            log.error(f"DICOM SR export failed: {e}")
