
from __future__ import annotations
from typing import Dict, Any, List

class RadiomicsExplainer:
    """
    Translates abstract radiomic features into clinical language.
    """
    def explain_feature(self, feature_name: str, value: float) -> str:
        """
        Maps IBSI feature names to human-readable clinical explanations.
        """
        mapping = {
            "original_firstorder_Entropy": "Texture Heterogeneity (how varied the pixels are)",
            "original_shape_Sphericity": "Shape Roundness (how similar to a sphere it is)",
            "original_firstorder_Kurtosis": "Intensity Distribution Peakedness",
            "original_glcm_Contrast": "Local Contrast (sharpness of changes between pixels)",
            "original_glrlm_RunLengthNonUniformity": "Line-length variability (indicative of growth patterns)"
        }
        
        description = mapping.get(feature_name, "General Radiomic Feature")
        return f"{description}: Value={value:.4f}"

    def summarize_signature(self, features: Dict[str, float], signature: str) -> List[str]:
        """
        Generates a report explaining why a specific signature was chosen.
        """
        explanations = [f"Overall Signature: {signature}"]
        
        # Highlight critical features
        if "original_firstorder_Entropy" in features:
            val = features["original_firstorder_Entropy"]
            status = "High" if val > 3.0 else "Low"
            explanations.append(f"- {status} texture heterogeneity detected.")
            
        if "original_shape_Sphericity" in features:
            val = features["original_shape_Sphericity"]
            status = "Irregular" if val < 0.6 else "Spherical"
            explanations.append(f"- {status} shape morphology.")
            
        return explanations
