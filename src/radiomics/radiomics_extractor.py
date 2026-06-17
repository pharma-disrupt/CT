
from __future__ import annotations
import numpy as np
from typing import Dict, Any, Tuple
from pathlib import Path
from src.preprocessing.data_classes import CTScan
from src.utils.logger import get_logger

log = get_logger(__name__)

class RadiomicsExtractor:
    """
    Extracts IBSI-standard radiomic features using PyRadiomics.
    """
    def __init__(self, param_file: str = None):
        self.param_file = param_file
        # Basic internal params if no file provided
        self.default_params = {
            'binWidth': 25,
            'resampledPixelSpacing': None, # We handle resampling in preprocessor
            'interpolator': 'sitk.sitkBSpline',
            'verbose': False
        }

    def extract_features(self, scan: CTScan, mask: np.ndarray) -> Dict[str, float]:
        """
        Extracts first-order, shape, and texture features.
        """
        log.info(f"Extracting radiomic features for scan {scan.scan_id}")
        
        try:
            import radiomics
            from radiomics import featureextractor
            
            # PyRadiomics requires SimpleITK images
            import SimpleITK as sitk
            
            # Convert numpy arrays to SITK images
            sitk_img = sitk.GetImageFromArray(scan.volume_hu)
            sitk_mask = sitk.GetImageFromArray(mask.astype(np.uint8))
            
            # Set spacing and origin
            sitk_img.SetSpacing(scan.spacing_mm)
            sitk_img.SetOrigin(scan.origin_mm)
            sitk_mask.SetSpacing(scan.spacing_mm)
            sitk_mask.SetOrigin(scan.origin_mm)
            
            # Initialize extractor
            extractor = featureextractor.RadiomicsFeatureExtractor(self.param_file)
            
            # Enable specific feature classes
            extractor.enableAllFeatures()
            
            # Run extraction
            result = extractor.execute(sitk_img, sitk_mask)
            
            # Filter out metadata, keep only numeric features
            features = {k: float(v) for k, v in result.items() if isinstance(v, (int, float, np.floating))}
            
            return features
            
        except ImportError:
            log.error("pyradiomics not installed. Please run pip install pyradiomics")
            return {}
        except Exception as e:
            log.error(f"Radiomics extraction failed: {e}")
            return {}
