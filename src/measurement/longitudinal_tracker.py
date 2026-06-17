
from __future__ import annotations
import numpy as np
from typing import Dict, Any, List
from src.utils.logger import get_logger

log = get_logger(__name__)

class LongitudinalTracker:
    """
    Tracks tumour changes over multiple timepoints.
    """
    def compare_volumes(self, baseline_vol: float, current_vol: float) -> Dict[str, Any]:
        """
        Calculate relative volume change.
        """
        if baseline_vol == 0: return {"delta_pct": 0.0, "status": "NEW"}
        
        delta_pct = ((current_vol - baseline_vol) / baseline_vol) * 100
        
        status = "STABLE"
        if delta_pct > 20: status = "GROWTH"
        elif delta_pct < -30: status = "SHRINKAGE"
        
        return {
            "baseline": baseline_vol,
            "current": current_vol,
            "delta_pct": float(delta_pct),
            "status": status
        }
