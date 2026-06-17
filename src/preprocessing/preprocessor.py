# =============================================================================
# PREPROCESSOR - CT SEGMENTATION PIPELINE
# Complete CT preprocessing pipeline:
#   HU windowing → Resampling → Normalization → Orientation → Body masking
# =============================================================================

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from src.preprocessing.data_classes import (
    ContrastPhase,
    CTScan,
    OrientationCode,
    PreprocessingConfig,
    WindowPreset,
)
from src.utils.logger import get_logger, timed

log = get_logger(__name__)


# =============================================================================
# HU WINDOWING
# =============================================================================

class HUWindowing:
    """
    Applies Hounsfield Unit windowing to CT volumes.
    
    Windowing maps raw HU values to a display/model range
    appropriate for the tissue of interest.
    
    Usage:
        windowed = HUWindowing.apply(volume_hu, WindowPreset.SOFT_TISSUE)
        windowed = HUWindowing.apply_custom(volume_hu, center=40, width=400)
    """
    
    # Standard window presets: (center_HU, width_HU, output_range)
    PRESETS = {
        WindowPreset.BONE:        {"center": 700,   "width": 2300},
        WindowPreset.SOFT_TISSUE: {"center": 40,    "width": 400},
        WindowPreset.LUNG:        {"center": -600,  "width": 1500},
        WindowPreset.BRAIN:       {"center": 40,    "width": 80},
        WindowPreset.LIVER:       {"center": 60,    "width": 150},
        WindowPreset.MEDIASTINUM: {"center": 50,    "width": 350},
        WindowPreset.BONE_MARROW: {"center": 300,   "width": 1000},
    }
    
    @classmethod
    def apply(
        cls,
        volume: np.ndarray,
        preset: WindowPreset,
        output_min: float = 0.0,
        output_max: float = 1.0,
    ) -> np.ndarray:
        """
        Apply windowing preset to volume.
        
        Args:
            volume:     Input volume in HU
            preset:     Window preset from WindowPreset enum
            output_min: Output range minimum (default 0.0)
            output_max: Output range maximum (default 1.0)
        
        Returns:
            Windowed volume clipped to [output_min, output_max]
        """
        if preset not in cls.PRESETS:
            log.warning(
                f"Unknown preset {preset}, using SOFT_TISSUE"
            )
            preset = WindowPreset.SOFT_TISSUE
        
        params = cls.PRESETS[preset]
        return cls.apply_custom(
            volume,
            center=params["center"],
            width=params["width"],
            output_min=output_min,
            output_max=output_max,
        )
    
    @staticmethod
    def apply_custom(
        volume: np.ndarray,
        center: float,
        width: float,
        output_min: float = 0.0,
        output_max: float = 1.0,
    ) -> np.ndarray:
        """
        Apply custom window (center, width) to volume.
        
        HU range: [center - width/2, center + width/2]
        Linear map to [output_min, output_max]
        
        Args:
            volume:     Input in HU
            center:     Window centre (HU)
            width:      Window width (HU)
            output_min: Output minimum
            output_max: Output maximum
        
        Returns:
            Windowed and normalised volume
        """
        hu_min = center - width / 2
        hu_max = center + width / 2
        
        windowed = np.clip(volume, hu_min, hu_max)
        
        # Linear normalisation to output range
        if hu_max > hu_min:
            windowed = (windowed - hu_min) / (hu_max - hu_min)
            windowed = windowed * (output_max - output_min) + output_min
        
        return windowed.astype(np.float32)
    
    @staticmethod
    def apply_range(
        volume: np.ndarray,
        hu_min: float,
        hu_max: float,
        output_min: float = 0.0,
        output_max: float = 1.0,
    ) -> np.ndarray:
        """Apply windowing using explicit HU range."""
        return HUWindowing.apply_custom(
            volume,
            center=(hu_min + hu_max) / 2,
            width=hu_max - hu_min,
            output_min=output_min,
            output_max=output_max,
        )
    
    @staticmethod
    def apply_multi_window(
        volume: np.ndarray,
        presets: list,
    ) -> np.ndarray:
        """
        Apply multiple windows and stack as channels.
        Returns [C, Z, Y, X] where C = number of presets.
        
        Useful for multi-channel model inputs.
        """
        channels = []
        for preset in presets:
            windowed = HUWindowing.apply(volume, preset)
            channels.append(windowed[np.newaxis, ...])   # Add channel dim
        return np.concatenate(channels, axis=0)


# =============================================================================
# RESAMPLER
# =============================================================================

class CTResampler:
    """
    Resamples CT volumes to isotropic voxel spacing.
    
    Uses B-spline interpolation for image data and
    nearest-neighbour for binary masks.
    
    Target: 1.5mm × 1.5mm × 1.5mm isotropic (configurable)
    
    Usage:
        resampler = CTResampler(target_spacing=(1.5, 1.5, 1.5))
        resampled_img, new_spacing = resampler.resample_image(sitk_image)
    """
    
    def __init__(
        self,
        target_spacing: Tuple[float, float, float] = (1.5, 1.5, 1.5),
        interpolation_order: int = 3,
    ) -> None:
        """
        Args:
            target_spacing:       Target (dz, dy, dx) in mm
            interpolation_order:  0=NN, 1=linear, 3=B-spline
        """
        self.target_spacing = target_spacing   # (dz, dy, dx)
        self.interpolation_order = interpolation_order
    
    def resample_scan(
        self,
        scan: CTScan,
        target_spacing: Optional[Tuple[float, float, float]] = None,
    ) -> CTScan:
        """
        Resample a CTScan to target isotropic spacing.
        
        Args:
            scan:           Input CTScan with volume_hu loaded
            target_spacing: Override default target spacing
        
        Returns:
            CTScan with resampled volume_hu and updated spacing_mm
        """
        if scan.volume_hu is None:
            raise ValueError("scan.volume_hu is None - load DICOM first")
        
        target = target_spacing or self.target_spacing
        
        log.info(
            f"Resampling: {scan.spacing_mm} → {target} mm "
            f"| scan_id={scan.scan_id}"
        )
        
        # Convert numpy [Z,Y,X] to SimpleITK image
        sitk_image = self._numpy_to_sitk(
            scan.volume_hu,
            spacing=scan.spacing_mm,
            origin=scan.origin_mm,
            direction=scan.direction,
        )
        
        # Resample
        resampled_sitk = self.resample_sitk_image(
            sitk_image, 
            target_spacing=target,
            is_mask=False,
        )
        
        # Back to numpy [Z,Y,X]
        resampled_np = sitk.GetArrayFromImage(resampled_sitk).astype(np.float32)
        
        log.info(
            f"Resampled shape: {scan.volume_hu.shape} → {resampled_np.shape}"
        )
        
        scan.volume_hu = resampled_np
        # SimpleITK spacing is (dx, dy, dz) → convert back to (dz, dy, dx)
        new_sitk_spacing = resampled_sitk.GetSpacing()
        scan.spacing_mm = (
            new_sitk_spacing[2],
            new_sitk_spacing[1],
            new_sitk_spacing[0],
        )
        scan.origin_mm = resampled_sitk.GetOrigin()
        
        scan.log_step("RESAMPLE", f"New shape: {resampled_np.shape}")
        scan.log_step("RESAMPLE", f"New spacing: {scan.spacing_mm} mm")
        
        return scan
    
    def resample_sitk_image(
        self,
        image: sitk.Image,
        target_spacing: Tuple[float, float, float],
        is_mask: bool = False,
        default_value: float = -1000.0,
    ) -> sitk.Image:
        """
        Resample a SimpleITK image to target spacing.
        
        Args:
            image:          Input SimpleITK image
            target_spacing: Target (dz, dy, dx) spacing in mm
            is_mask:        Use nearest-neighbour if True (binary masks)
            default_value:  Fill value for out-of-bounds (HU -1000 = air)
        
        Returns:
            Resampled SimpleITK image
        """
        # SimpleITK uses (dx, dy, dz) convention
        # target_spacing is (dz, dy, dx) → reverse for sitk
        target_spacing_sitk = (
            float(target_spacing[2]),   # dx
            float(target_spacing[1]),   # dy
            float(target_spacing[0]),   # dz
        )
        
        original_spacing = image.GetSpacing()   # (dx, dy, dz)
        original_size = image.GetSize()          # (nx, ny, nz)
        
        # Compute new size
        new_size = [
            int(round(
                original_size[i] * original_spacing[i] / target_spacing_sitk[i]
            ))
            for i in range(3)
        ]
        
        # Select interpolator
        if is_mask:
            interpolator = sitk.sitkNearestNeighbor
        elif self.interpolation_order == 0:
            interpolator = sitk.sitkNearestNeighbor
        elif self.interpolation_order == 1:
            interpolator = sitk.sitkLinear
        elif self.interpolation_order == 3:
            interpolator = sitk.sitkBSpline
        else:
            interpolator = sitk.sitkBSpline
        
        resampler = sitk.ResampleImageFilter()
        resampler.SetOutputSpacing(target_spacing_sitk)
        resampler.SetSize(new_size)
        resampler.SetOutputDirection(image.GetDirection())
        resampler.SetOutputOrigin(image.GetOrigin())
        resampler.SetTransform(sitk.Transform())
        resampler.SetDefaultPixelValue(default_value)
        resampler.SetInterpolator(interpolator)
        
        return resampler.Execute(image)
    
    def resample_mask(
        self,
        mask: np.ndarray,
        original_spacing: Tuple[float, float, float],
        target_spacing: Optional[Tuple[float, float, float]] = None,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        """
        Resample a binary mask using nearest-neighbour interpolation.
        
        Args:
            mask:             Binary mask [Z, Y, X]
            original_spacing: Current (dz, dy, dx) spacing
            target_spacing:   Target (dz, dy, dx) spacing
            origin:           Image origin
        
        Returns:
            Resampled binary mask
        """
        target = target_spacing or self.target_spacing
        
        sitk_mask = self._numpy_to_sitk(
            mask.astype(np.float32),
            spacing=original_spacing,
            origin=origin,
        )
        
        resampled = self.resample_sitk_image(
            sitk_mask,
            target_spacing=target,
            is_mask=True,
            default_value=0.0,
        )
        
        return (sitk.GetArrayFromImage(resampled) > 0.5).astype(np.uint8)
    
    @staticmethod
    def _numpy_to_sitk(
        array: np.ndarray,
        spacing: Tuple[float, float, float],
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        direction: Optional[np.ndarray] = None,
    ) -> sitk.Image:
        """
        Convert numpy [Z,Y,X] array to SimpleITK Image.
        SimpleITK uses [X,Y,Z] convention → must transpose.
        """
        # sitk.GetImageFromArray takes [Z,Y,X] and treats it as (X,Y,Z) internally
        image = sitk.GetImageFromArray(array)
        
        # SimpleITK spacing: (dx, dy, dz)
        dz, dy, dx = spacing
        image.SetSpacing((float(dx), float(dy), float(dz)))
        image.SetOrigin(tuple(float(v) for v in origin))
        
        if direction is not None:
            image.SetDirection(direction.flatten().tolist())
        
        return image


# =============================================================================
# NORMALIZER
# =============================================================================

class CTNormalizer:
    """
    Normalizes CT volume intensity for model input.
    
    Methods:
        - Z-score:  (v - mean) / std (computed on body region)
        - MinMax:   (v - min) / (max - min)
        - None:     Return clipped HU values unchanged
    
    Usage:
        normalizer = CTNormalizer(method="zscore")
        normalized = normalizer.normalize(volume_hu, body_mask)
    """
    
    def __init__(
        self,
        method: str = "zscore",
        clip_min: float = -1000.0,
        clip_max: float = 3000.0,
    ) -> None:
        """
        Args:
            method:   "zscore" | "minmax" | "none"
            clip_min: Pre-clip minimum HU (before normalization)
            clip_max: Pre-clip maximum HU (before normalization)
        """
        self.method = method
        self.clip_min = clip_min
        self.clip_max = clip_max
    
    def normalize(
        self,
        volume: np.ndarray,
        body_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Normalize volume intensity.
        
        Args:
            volume:    CT volume in HU [Z, Y, X]
            body_mask: Binary body mask (normalize on body region only)
        
        Returns:
            Normalized volume [Z, Y, X] float32
        """
        # Step 1: Clip HU range
        volume = np.clip(volume, self.clip_min, self.clip_max).astype(np.float32)
        
        if self.method == "none":
            return volume
        
        # Determine region for stats computation
        if body_mask is not None and body_mask.any():
            region = volume[body_mask.astype(bool)]
        else:
            # Exclude air voxels from statistics
            region = volume[volume > -900]
            if len(region) == 0:
                region = volume.flatten()
        
        if self.method == "zscore":
            mean = float(np.mean(region))
            std = float(np.std(region))
            
            if std < 1e-8:
                log.warning("Volume has near-zero std dev. Skipping z-score.")
                return volume
            
            normalized = (volume - mean) / std
            log.debug(
                f"Z-score normalization: mean={mean:.1f} HU, "
                f"std={std:.1f} HU"
            )
            return normalized.astype(np.float32)
        
        elif self.method == "minmax":
            v_min = float(np.min(region))
            v_max = float(np.max(region))
            
            if v_max - v_min < 1e-8:
                log.warning("Volume has zero range. Skipping minmax.")
                return volume
            
            normalized = (volume - v_min) / (v_max - v_min)
            log.debug(
                f"MinMax normalization: min={v_min:.1f}, max={v_max:.1f} HU"
            )
            return normalized.astype(np.float32)
        
        else:
            raise ValueError(
                f"Unknown normalization method: {self.method}. "
                "Use 'zscore', 'minmax', or 'none'."
            )


# =============================================================================
# ORIENTATION STANDARDIZER
# =============================================================================

class OrientationStandardizer:
    """
    Reorients CT volumes to a canonical orientation.
    
    Target: RAS (Right-Anterior-Superior)
    - DICOM default: LPS (Left-Posterior-Superior)
    
    Usage:
        std = OrientationStandardizer(target=OrientationCode.RAS)
        reoriented_sitk = std.reorient(sitk_image)
    """
    
    ORIENTATION_MAP = {
        OrientationCode.RAS: "RAS",
        OrientationCode.LAS: "LAS",
        OrientationCode.LPS: "LPS",
        OrientationCode.RPS: "RPS",
    }
    
    def __init__(
        self,
        target: OrientationCode = OrientationCode.RAS,
    ) -> None:
        self.target = target
        self.target_str = self.ORIENTATION_MAP[target]
    
    def reorient_scan(self, scan: CTScan) -> CTScan:
        """
        Reorient a CTScan to the target orientation in-place.
        
        Args:
            scan: CTScan with volume_hu loaded
        
        Returns:
            CTScan with reoriented volume and updated orientation
        """
        if scan.volume_hu is None:
            raise ValueError("scan.volume_hu is None")
        
        if scan.orientation == self.target:
            log.debug(f"Already in {self.target} orientation, skipping")
            return scan
        
        log.info(
            f"Reorienting: {scan.orientation.value} → "
            f"{self.target.value} | scan_id={scan.scan_id}"
        )
        
        # Convert to SimpleITK for reorientation
        dz, dy, dx = scan.spacing_mm
        sitk_image = sitk.GetImageFromArray(scan.volume_hu)
        sitk_image.SetSpacing((float(dx), float(dy), float(dz)))
        sitk_image.SetOrigin(tuple(float(v) for v in scan.origin_mm))
        
        if scan.direction is not None:
            sitk_image.SetDirection(scan.direction.flatten().tolist())
        
        # Apply orientation filter
        orient_filter = sitk.DICOMOrientImageFilter()
        orient_filter.SetDesiredCoordinateOrientation(self.target_str)
        reoriented = orient_filter.Execute(sitk_image)
        
        # Extract reoriented data
        scan.volume_hu = sitk.GetArrayFromImage(reoriented).astype(np.float32)
        
        new_spacing = reoriented.GetSpacing()
        scan.spacing_mm = (new_spacing[2], new_spacing[1], new_spacing[0])
        scan.origin_mm = reoriented.GetOrigin()
        scan.orientation = self.target
        
        scan.log_step("ORIENT", f"Reoriented to {self.target.value}")
        
        return scan


# =============================================================================
# BODY MASKER
# =============================================================================

class BodyMasker:
    """
    Creates a binary body mask to isolate patient from CT table/air.
    
    Algorithm:
        1. Threshold: voxels above body_threshold_hu
        2. Binary fill holes (2D per slice)
        3. Keep largest connected component (body)
        4. Morphological closing to smooth edges
        5. Optionally detect and remove CT table
    
    Usage:
        masker = BodyMasker()
        body_mask = masker.create_mask(volume_hu, spacing_mm)
    """
    
    def __init__(
        self,
        hu_threshold: float = -300.0,
        morphology_radius_mm: float = 5.0,
        remove_table: bool = True,
    ) -> None:
        """
        Args:
            hu_threshold:         Voxels above this = body (not air)
            morphology_radius_mm: Morphological closing radius
            remove_table:         Attempt to remove CT table
        """
        self.hu_threshold = hu_threshold
        self.morphology_radius_mm = morphology_radius_mm
        self.remove_table = remove_table
    
    def create_mask(
        self,
        volume: np.ndarray,
        spacing_mm: Tuple[float, float, float],
    ) -> np.ndarray:
        """
        Create binary body mask from CT volume.
        
        Args:
            volume:     CT volume [Z, Y, X] in HU
            spacing_mm: Voxel spacing (dz, dy, dx) in mm
        
        Returns:
            Binary mask [Z, Y, X] uint8 (1=body, 0=background)
        """
        log.info("Creating body mask...")
        
        dz, dy, dx = spacing_mm
        
        # ── Step 1: Threshold ─────────────────────────────────────────────────
        binary = (volume > self.hu_threshold).astype(np.uint8)
        
        # ── Step 2: Fill holes slice by slice (2D) ────────────────────────────
        for z in range(binary.shape[0]):
            binary[z] = ndimage.binary_fill_holes(binary[z]).astype(np.uint8)
        
        # ── Step 3: Largest connected component ───────────────────────────────
        binary = self._keep_largest_component(binary)
        
        # ── Step 4: Morphological closing ────────────────────────────────────
        # Convert radius from mm to voxels
        radius_vox = [
            max(1, int(self.morphology_radius_mm / dz)),
            max(1, int(self.morphology_radius_mm / dy)),
            max(1, int(self.morphology_radius_mm / dx)),
        ]
        struct = ndimage.generate_binary_structure(3, 1)
        struct = ndimage.iterate_structure(struct, max(radius_vox))
        
        binary = ndimage.binary_closing(binary, structure=struct).astype(np.uint8)
        
        # ── Step 5: Remove CT table ───────────────────────────────────────────
        if self.remove_table:
            binary = self._remove_ct_table(binary, volume, spacing_mm)
        
        body_voxels = binary.sum()
        body_volume_ml = (body_voxels * dz * dy * dx) / 1000.0
        log.info(
            f"Body mask created: {body_voxels:,} voxels "
            f"({body_volume_ml:.0f} mL)"
        )
        
        return binary.astype(np.uint8)
    
    def apply_mask_to_scan(
        self,
        scan: CTScan,
    ) -> CTScan:
        """Apply body masking to a CTScan, storing mask on the object."""
        if scan.volume_hu is None:
            raise ValueError("scan.volume_hu is None")
        
        mask = self.create_mask(scan.volume_hu, scan.spacing_mm)
        scan.body_mask = mask
        
        scan.log_step(
            "BODY_MASK",
            f"Body mask: {mask.sum():,} voxels "
            f"({mask.sum() * np.prod(scan.spacing_mm) / 1000:.0f} mL)"
        )
        
        return scan
    
    @staticmethod
    def _keep_largest_component(binary: np.ndarray) -> np.ndarray:
        """Keep only the largest connected component (the body)."""
        labeled, n_labels = ndimage.label(binary)
        
        if n_labels == 0:
            return binary
        
        if n_labels == 1:
            return binary
        
        # Find largest component (exclude background label 0)
        component_sizes = ndimage.sum(
            binary, labeled, range(1, n_labels + 1)
        )
        largest_label = np.argmax(component_sizes) + 1
        
        return (labeled == largest_label).astype(np.uint8)
    
    @staticmethod
    def _remove_ct_table(
        body_mask: np.ndarray,
        volume: np.ndarray,
        spacing_mm: Tuple[float, float, float],
    ) -> np.ndarray:
        """
        Detect and remove CT table from body mask.
        
        The CT table typically appears as a high-density rectangular
        structure at the posterior-inferior portion of the scan.
        
        Strategy:
            1. Find posterior edge of the mask (max Y in each slice)
            2. Check for rectangular high-density region in bottom 20%
            3. Remove if found
        """
        _, ny, nx = body_mask.shape
        
        # Look at bottom 20% of image Y-axis (posterior in supine patient)
        posterior_start = int(ny * 0.80)
        posterior_region = volume[:, posterior_start:, :]
        posterior_mask = body_mask[:, posterior_start:, :]
        
        # Table: high density (-100 to +200 HU) rectangular structure
        table_candidate = (
            (posterior_region > -100) &
            (posterior_region < 200) &
            (posterior_mask > 0)
        )
        
        if table_candidate.sum() == 0:
            return body_mask
        
        # Project to Y-axis to see table profile
        table_col_profile = table_candidate.sum(axis=(0, 2))  # Sum over Z and X
        total_col = posterior_mask.sum(axis=(0, 2))
        
        # Table = rectangular: most columns have similar count
        # If bottom ~3 rows have high density across full width → table
        table_rows = 0
        for y_idx in range(table_col_profile.shape[0] - 1, -1, -1):
            if total_col[y_idx] > 0:
                fill_ratio = table_col_profile[y_idx] / max(total_col[y_idx], 1)
                if fill_ratio > 0.70:   # 70%+ full row = table row
                    table_rows += 1
                else:
                    break
        
        if table_rows > 0:
            # Remove table rows from mask
            actual_y = posterior_start + (table_col_profile.shape[0] - table_rows)
            body_mask[:, actual_y:, :] = 0
            log.debug(f"Removed CT table: {table_rows} rows at posterior edge")
        
        return body_mask


# =============================================================================
# CONTRAST PHASE DETECTOR
# =============================================================================

class ContrastPhaseDetector:
    """
    Automatically detects CT contrast phase from HU values.
    
    Uses HU of aorta and portal vein as phase discriminators:
        Non-contrast:  Aorta HU < 60
        Arterial:      Aorta HU > 150
        Portal venous: Aorta HU 100-150, Portal vein HU > 100
        Delayed:       Aorta HU 60-100
    """
    
    def detect_phase(
        self,
        scan: CTScan,
    ) -> ContrastPhase:
        """
        Detect contrast phase from scan HU statistics.
        
        Args:
            scan: CTScan with volume_hu loaded
        
        Returns:
            Detected ContrastPhase
        """
        if scan.volume_hu is None:
            return ContrastPhase.UNKNOWN
        
        # Find approximate aorta region (midline, central slice)
        # Use rough anatomical priors
        z_mid = scan.volume_hu.shape[0] // 2
        y_range = slice(
            scan.volume_hu.shape[1] // 3,
            2 * scan.volume_hu.shape[1] // 3
        )
        x_range = slice(
            scan.volume_hu.shape[2] // 3,
            2 * scan.volume_hu.shape[2] // 3
        )
        
        central_slice = scan.volume_hu[z_mid, y_range, x_range]
        
        # Find high-density round structures (vessels)
        vessel_mask = (central_slice > 100) & (central_slice < 600)
        
        if vessel_mask.sum() < 10:
            # No vessel-density voxels → non-contrast
            phase = ContrastPhase.NON_CONTRAST
        else:
            # Use 95th percentile of vessel-density region
            vessel_hu = central_slice[vessel_mask]
            peak_hu = float(np.percentile(vessel_hu, 95))
            
            if peak_hu > 250:
                phase = ContrastPhase.ARTERIAL
            elif peak_hu > 150:
                phase = ContrastPhase.PORTAL_VENOUS
            elif peak_hu > 60:
                phase = ContrastPhase.DELAYED
            else:
                phase = ContrastPhase.NON_CONTRAST
        
        # Also check from series description if available
        if scan.acquisition_metadata and scan.acquisition_metadata.series_description:
            desc = scan.acquisition_metadata.series_description.lower()
            
            desc_phase_map = {
                ContrastPhase.ARTERIAL: [
                    "arterial", "art", "early"
                ],
                ContrastPhase.PORTAL_VENOUS: [
                    "portal", "venous", "pv", "late"
                ],
                ContrastPhase.NON_CONTRAST: [
                    "non-contrast", "noncontrast", "nc", "plain", "without"
                ],
                ContrastPhase.DELAYED: [
                    "delayed", "delay", "equil"
                ],
            }
            
            for desc_phase, keywords in desc_phase_map.items():
                if any(kw in desc for kw in keywords):
                    if phase != desc_phase:
                        log.debug(
                            f"Phase mismatch: HU-based={phase.value}, "
                            f"description-based={desc_phase.value}. "
                            f"Using description."
                        )
                    phase = desc_phase
                    break
        
        log.info(f"Detected contrast phase: {phase.value}")
        
        scan.contrast_phase = phase
        scan.is_contrast_enhanced = phase not in (
            ContrastPhase.NON_CONTRAST, ContrastPhase.UNKNOWN
        )
        
        return phase


# =============================================================================
# MAIN PREPROCESSOR (ORCHESTRATOR)
# =============================================================================

class CTPreprocessor:
    """
    Main preprocessing orchestrator.
    
    Applies the complete preprocessing pipeline:
        1. Orientation standardization (LPS → RAS)
        2. Gantry tilt correction (if needed)
        3. Body mask creation
        4. Resampling to isotropic spacing
        5. HU clipping
        6. Normalization (z-score)
        7. Contrast phase detection
        8. Save preprocessed NIfTI
    
    Usage:
        config = PreprocessingConfig()
        preprocessor = CTPreprocessor(config)
        scan = preprocessor.preprocess(scan, output_dir=Path("/data/preprocessed"))
    """
    
    def __init__(
        self,
        config: Optional[PreprocessingConfig] = None,
    ) -> None:
        """
        Args:
            config: PreprocessingConfig (uses defaults if None)
        """
        self.config = config or PreprocessingConfig()
        
        self.resampler = CTResampler(
            target_spacing=self.config.target_spacing,
            interpolation_order=self.config.interpolation_order,
        )
        self.normalizer = CTNormalizer(
            method=self.config.normalization_method,
            clip_min=self.config.clip_hu_min,
            clip_max=self.config.clip_hu_max,
        )
        self.orientation_std = OrientationStandardizer(
            target=self.config.target_orientation,
        )
        self.body_masker = BodyMasker(
            hu_threshold=self.config.body_mask_hu_threshold,
            morphology_radius_mm=self.config.body_mask_morphology_radius_mm,
            remove_table=self.config.remove_ct_table,
        )
        self.phase_detector = ContrastPhaseDetector()
    
    @timed("preprocessing")
    def preprocess(
        self,
        scan: CTScan,
        output_dir: Optional[Path] = None,
    ) -> CTScan:
        """
        Apply complete preprocessing pipeline to a CTScan.
        
        Args:
            scan:       Input CTScan with volume_hu loaded
            output_dir: Save preprocessed NIfTI here (optional)
        
        Returns:
            CTScan with volume_preprocessed populated and
            optionally saved to disk
        """
        if scan.volume_hu is None:
            raise ValueError(
                f"scan.volume_hu is None for {scan.scan_id}. "
                "Run DICOMLoader.load() first."
            )
        
        log.info(f"Preprocessing: scan_id={scan.scan_id}")
        log.info(f"  Input shape: {scan.volume_hu.shape}")
        log.info(f"  Input spacing: {scan.spacing_mm} mm")
        log.info(f"  Input HU range: [{scan.volume_hu.min():.0f}, "
                 f"{scan.volume_hu.max():.0f}]")
        
        # ── Step 1: Contrast phase detection ──────────────────────────────────
        if self.config.auto_detect_contrast:
            self.phase_detector.detect_phase(scan)
        
        # ── Step 2: Orientation standardization ───────────────────────────────
        self.orientation_std.reorient_scan(scan)
        
        # ── Step 3: HU clipping (pre-resample for speed) ──────────────────────
        scan.volume_hu = np.clip(
            scan.volume_hu,
            self.config.clip_hu_min,
            self.config.clip_hu_max,
        ).astype(np.float32)
        scan.log_step("CLIP", f"Clipped to [{self.config.clip_hu_min}, "
                              f"{self.config.clip_hu_max}] HU")
        
        # ── Step 4: Body mask (pre-resample for anatomical accuracy) ─────────
        if self.config.apply_body_mask:
            self.body_masker.apply_mask_to_scan(scan)
        
        # ── Step 5: Resample to isotropic spacing ─────────────────────────────
        self.resampler.resample_scan(scan)
        
        # Resample body mask to match new volume
        if scan.body_mask is not None:
            original_spacing = scan.spacing_mm   # Already updated
            scan.body_mask = self.resampler.resample_mask(
                scan.body_mask,
                original_spacing=original_spacing,
                target_spacing=self.config.target_spacing,
            )
        
        # ── Step 6: Normalization ─────────────────────────────────────────────
        if self.config.normalize:
            scan.volume_preprocessed = self.normalizer.normalize(
                scan.volume_hu,
                body_mask=scan.body_mask,
            )
        else:
            scan.volume_preprocessed = scan.volume_hu.copy()
        
        scan.log_step(
            "NORMALIZE",
            f"Method: {self.config.normalization_method} | "
            f"Range: [{scan.volume_preprocessed.min():.2f}, "
            f"{scan.volume_preprocessed.max():.2f}]"
        )
        
        log.info(
            f"Preprocessing complete: "
            f"shape={scan.volume_preprocessed.shape} | "
            f"spacing={scan.spacing_mm} mm"
        )
        
        # ── Step 7: Save to disk (optional) ───────────────────────────────────
        if output_dir is not None:
            from src.preprocessing.converter import NIfTIConverter
            
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            converter = NIfTIConverter(
                compress=self.config.compress_output
            )
            
            # Save raw HU volume
            scan_temp = CTScan(
                scan_id=scan.scan_id,
                spacing_mm=scan.spacing_mm,
                origin_mm=scan.origin_mm,
                direction=scan.direction,
            )
            scan_temp.volume_hu = scan.volume_hu
            scan_temp.acquisition_metadata = scan.acquisition_metadata
            scan_temp.contrast_phase = scan.contrast_phase
            
            raw_path = converter.convert(scan_temp, output_dir / "resampled")
            scan.log_step("SAVE_RAW", f"Saved resampled HU: {raw_path.name}")
            
            # Save normalized volume
            ext = ".nii.gz" if self.config.compress_output else ".nii"
            norm_path = output_dir / "normalized" / f"{scan.scan_id}_norm{ext}"
            norm_path.parent.mkdir(parents=True, exist_ok=True)
            
            self._save_numpy_as_nifti(
                scan.volume_preprocessed,
                scan.spacing_mm,
                scan.origin_mm,
                norm_path,
            )
            
            scan.preprocessed_path = norm_path
            scan.log_step("SAVE_NORM", f"Saved normalized: {norm_path.name}")
            
            # Save body mask
            if scan.body_mask is not None:
                mask_path = output_dir / "masked" / f"{scan.scan_id}_body{ext}"
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                
                self._save_numpy_as_nifti(
                    scan.body_mask.astype(np.uint8),
                    scan.spacing_mm,
                    scan.origin_mm,
                    mask_path,
                )
                
                scan.body_mask_path = mask_path
                scan.log_step("SAVE_MASK", f"Saved body mask: {mask_path.name}")
        
        return scan
    
    @staticmethod
    def _save_numpy_as_nifti(
        array: np.ndarray,
        spacing_mm: Tuple[float, float, float],
        origin_mm: Tuple[float, float, float],
        output_path: Path,
    ) -> None:
        """Save numpy array as NIfTI using SimpleITK."""
        dz, dy, dx = spacing_mm
        
        sitk_img = sitk.GetImageFromArray(array)
        sitk_img.SetSpacing((float(dx), float(dy), float(dz)))
        sitk_img.SetOrigin(tuple(float(v) for v in origin_mm))
        
        sitk.WriteImage(sitk_img, str(output_path))
📄 