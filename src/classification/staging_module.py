
from __future__ import annotations
from typing import List, Dict, Any
from src.detection.data_classes import DetectedLesion
from src.utils.logger import get_logger

log = get_logger(__name__)

class TNMStagingHelper:
    """
    Helper to provide preliminary TNM staging based on lesion data.
    """
    def suggest_stage(self, primary_lesion: DetectedLesion, all_lesions: List[DetectedLesion]) -> Dict[str, Any]:
        log.info(f"Calculating preliminary stage for {primary_lesion.lesion_id}")
        
        # 1. T (Tumour) - based on max diameter
        t_stage = "T1"
        if primary_lesion.max_diameter_mm > 70: t_stage = "T4"
        elif primary_lesion.max_diameter_mm > 30: t_stage = "T3"
        elif primary_lesion.max_diameter_mm > 20: t_stage = "T2"
        
        # 2. N (Nodes) - count lymph nodes > 10mm
        lymph_nodes = [l for l in all_lesions if l.host_organ == "lymph_node" and l.max_diameter_mm > 10]
        n_stage = "N0"
        if len(lymph_nodes) > 0:
            n_stage = "N1" if len(lymph_nodes) < 4 else "N2"
            
        # 3. M (Metastasis) - check for lesions in different organs
        organs = {l.host_organ for l in all_lesions}
        m_stage = "M0"
        if len(organs) > 2: # Primary + Lymph + something else
            m_stage = "M1"
            
        return {
            "t_stage": t_stage,
            "n_stage": n_stage,
            "m_stage": m_stage,
            "summary": f"{t_stage}{n_stage}{m_stage}",
            "confidence": "Preliminary - Requires Radiologist Validation"
        }
