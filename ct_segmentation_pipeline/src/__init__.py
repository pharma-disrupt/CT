"""
CT Segmentation Pipeline Package

A comprehensive pipeline for automatic organ segmentation, anomaly detection,
and pathology characterization from full-body CT scans.
"""

__version__ = "0.1.0"
__author__ = "Medical AI Development Team"
__description__ = "Full Body CT Scan Auto-Segmentation & Pathology Detection Pipeline"

from .logging_config import setup_logging, get_logger

# Initialize logging when package is imported
setup_logging()

__all__ = [
    "__version__",
    "setup_logging",
    "get_logger",
]
