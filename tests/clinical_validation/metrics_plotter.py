
from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from src.utils.logger import get_logger

log = get_logger(__name__)

class MetricsPlotter:
    """
    Visualizes ROC and Precision-Recall curves.
    """
    def plot_roc_curve(self, y_true: np.ndarray, y_probs: np.ndarray, output_path: Path):
        log.info(f"Plotting ROC curve to {output_path}")
        
        from sklearn.metrics import roc_curve, auc
        
        fpr, tpr, thresholds = roc_curve(y_true, y_probs)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.savefig(output_path)
        plt.close()

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, labels: List[str], output_path: Path):
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
        
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
        
        fig, ax = plt.subplots(figsize=(10, 10))
        disp.plot(ax=ax, cmap='Blues')
        plt.title("Segmentation Confusion Matrix")
        plt.savefig(output_path)
        plt.close()
