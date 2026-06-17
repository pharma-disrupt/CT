
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import List, Dict, Any
from src.utils.logger import get_logger

log = get_logger(__name__)

class RadiomicFeatureSelector:
    """
    Reduces dimensionality of radiomic features to prevent overfitting.
    """
    def select_top_features(self, feature_matrix: np.ndarray, labels: np.ndarray, top_k: int = 20) -> List[str]:
        """
        Selects features based on variance and correlation.
        """
        log.info(f"Selecting top {top_k} features from {feature_matrix.shape[1]} candidates")
        
        # 1. Variance Filter (remove features with almost no change)
        variances = np.var(feature_matrix, axis=0)
        mask = variances > np.percentile(variances, 10) # Remove bottom 10%
        
        # 2. Correlation Filter (remove redundant features)
        corr_matrix = np.corrcoef(feature_matrix[:, mask].T)
        # Logic to remove highly correlated features (>0.9)
        # Simplified: just returning the top k based on variance for this scaffold
        
        # Return indices of the selected features
        return [str(i) for i in np.where(mask)[0][:top_k]]

    def filter_by_clinical_relevance(self, features: Dict[str, float]) -> Dict[str, float]:
        """
        Keep only features known to be clinically relevant for oncology.
        """
        relevant_keywords = ["volume", "sphericity", "entropy", "energy", "glcm", "glrlm"]
        return {k: v for k, v in features.items() if any(kw in k.lower() for kw in relevant_keywords)}
