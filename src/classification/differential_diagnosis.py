
from __future__ import annotations
from typing import List, Dict, Any
from src.detection.data_classes import DetectedLesion

class DifferentialDiagnosisEngine:
    """
    Generates top differential diagnoses based on features.
    """
    def generate(self, lesion: DetectedLesion, morphology: Dict[str, Any]) -> List[Dict[str, Any]]:
        # Mock-up of clinical knowledge base
        # In production, this would be a Bayesian network or a Decision Tree
        
        options = []
        
        # Example logic for Liver
        if lesion.host_organ == "liver":
            if morphology["mean_hu"] > 100:
                options.append({"diagnosis": "HCC", "prob": 0.7, "reason": "High HU enhancement"})
                options.append({"diagnosis": "Hemangioma", "prob": 0.2, "reason": "Typical HU"})
            else:
                options.append({"diagnosis": "Cyst", "prob": 0.8, "reason": "Low HU density"})
                options.append({"diagnosis": "Metastasis", "prob": 0.1, "reason": "Atypical morphology"})
        else:
            options.append({"diagnosis": "Indeterminate Mass", "prob": 0.5, "reason": "Insufficient organ-specific data"})
            
        return sorted(options, key=lambda x: x["prob"], reverse=True)[:3]
