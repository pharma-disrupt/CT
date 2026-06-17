
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from pathlib import Path
from src.preprocessing.data_classes import CTScan
from src.detection.data_classes import DetectedLesion
from src.utils.logger import get_logger

log = get_logger(__name__)

@dataclass
class ReportData:
    """
    Consolidated data for the final clinical report.
    """
    scan_id: str
    patient_id_anon: str
    scan_date: str
    findings: List[Dict[str, Any]] = field(default_factory=list)
    volumetry: Dict[str, float] = field(default_factory=dict)
    staging: Dict[str, Any] = field(default_factory=dict)
    radiomics_summary: List[str] = field(default_factory=list)
    critical_alerts: List[str] = field(default_factory=list)
    overall_conclusion: str = ""

class ReportGenerator:
    """
    Aggregates data from all pipeline steps into a structured report format.
    """
    def generate_summary(
        self, 
        scan: CTScan, 
        lesions: List[DetectedLesion], 
        volumetry: Dict[str, float], 
        staging: Dict[str, Any], 
        radiomics: Dict[str, Any]
    ) -> ReportData:
        log.info(f"Generating final report data for scan {scan.scan_id}")
        
        # 1. Process Findings
        findings = []
        critical_alerts = []
        
        for lesion in lesions:
            finding = {
                "id": lesion.lesion_id,
                "organ": lesion.host_organ,
                "category": lesion.category.value,
                "priority": lesion.priority.value,
                "volume": f"{lesion.volume_mm3:.2f} mm3",
                "diameter": f"{lesion.max_diameter_mm:.2f} mm",
                "confidence": f"{lesion.confidence*100:.1f}%"
            }
            findings.append(finding)
            
            if lesion.priority == "HIGH":
                critical_alerts.append(f"CRITICAL: {lesion.category.value} detected in {lesion.host_organ}")

        # 2. Conclusion Logic
        conclusion = "No critical pathologies detected."
        if critical_alerts:
            conclusion = f"Potential malignant findings detected in {len(critical_alerts)} regions. Immediate radiologist review suggested."
        elif findings:
            conclusion = "Incidental findings detected. Routine follow-up recommended."

        return ReportData(
            scan_id=scan.scan_id,
            patient_id_anon=scan.patient_metadata.patient_id_anon,
            scan_date="2024-01-01", # Placeholder
            findings=findings,
            volumetry=volumetry,
            staging=staging,
            radiomics_summary=radiomics.get("summary", []),
            critical_alerts=critical_alerts,
            overall_conclusion=conclusion
        )
