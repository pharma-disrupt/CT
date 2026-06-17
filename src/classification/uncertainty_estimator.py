
from __future__ import annotations
import torch
import numpy as np
from typing import Tuple

class UncertaintyEstimator:
    """
    Calculates model uncertainty using Monte Carlo Dropout.
    """
    def estimate(self, model, x: torch.Tensor, iterations: int = 10) -> Tuple[int, float]:
        model.train() # Enable dropout
        preds = []
        
        with torch.no_grad():
            for _ in range(iterations):
                out = model(x)
                preds.append(torch.softmax(out, dim=1))
        
        preds_stack = torch.stack(preds) # [Iterations, B, Classes]
        mean_pred = torch.mean(preds_stack, dim=0)
        
        # Variance as uncertainty measure
        variance = torch.var(preds_stack, dim=0).mean().item()
        pred_class = torch.argmax(mean_pred, dim=1).item()
        confidence = torch.max(mean_pred).item()
        
        return pred_class, confidence, variance
