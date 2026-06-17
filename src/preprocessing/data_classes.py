# =============================================================================
# DATA CLASSES - CT SEGMENTATION PIPELINE
# Typed dataclasses for all preprocessing data structures
# =============================================================================

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# =============================================================================
# ENUMERATIONS
# =============================================================================

class ContrastPhase(str, Enum):
    """CT contrast enhancement phase."""
    NON_CONTRAST    = "non_contrast"
    ARTERIAL        = "arterial"
    PORTAL_VENOUS   = "portal_venous"
    DELAYED         = "delayed"
    UNKNOWN         = "unknown"


class ScanQuality(str, Enum):
    """Overall scan quality assessment."""
    EXCELLENT = "excellent"     # All QC checks passed, ideal for pipeline
    GOOD      = "good"          # Minor issues, pipeline should succeed
    ACCEPTABLE = "acceptable"   # Some degradation expected
    POOR      = "poor"          # Significant issues, results unreliable
    FAILED    = "failed"        # Cannot process


class OrientationCode(str, Enum):
    """Image orientation codes."""
    RAS = "RAS"    # Right-Anterior-Superior (target)
    LAS = "LAS"    # Left-Anterior-Superior
    LPS = "LPS"    # Left-Posterior-Superior (DICOM default)
    RPS = "RPS"    # Right-Posterior-Superior


class WindowPreset(str, Enum):
    """HU windowing presets."""
    BONE        = "bone"
    SOFT_TISSUE = "soft_tissue"
    LUNG        = "lung"
    BRAIN       = "brain"
    LIVER       = "liver"
    MEDIASTINUM = "mediastinum"
    BONE_MARROW = "bone_marrow"
    CUSTOM      = "custom"


class ArtifactType(str, Enum):
    """CT artifact types."""
    BEAM_HARDENING  = "beam_hardening"
    MOTION          = "motion"
    METAL           = "metal"
    NOISE           = "noise"
    TRUNCATION      = "truncation"
    RING            = "ring"
    NONE            = "none"


# =============================================================================
# PATIENT METADATA
# =============================================================================

@dataclass
class PatientMetadata:
    """
    De-identified patient metadata extracted from DICOM headers.
    
    ⚠ HIPAA COMPLIANCE: No raw PHI stored in plain text.
    All identifiers are hashed or replaced with anonymous IDs.
    """
    
    # Anonymous ID (never original patient ID)
    patient_id_anon: str = field(
        default_factory=lambda: f"ANON_{uuid.uuid4().hex[:12].upper()}"
    )
    
    # Hashed original ID for linking (never reversible without salt)
    patient_id_hash: Optional[str] = None
    
    # Non-identifying demographics
    age_at_scan: Optional[int] = None          # Years only
    sex: Optional[str] = None                  # M | F | O | Unknown
    weight_kg: Optional[float] = None
    height_cm: Optional[float] = None
    
    # Body Mass Index (computed, non-identifying)
    bmi: Optional[float] = None
    
    # Clinical context (non-identifying)
    clinical_indication: Optional[str] = None  # e.g., "staging lung cancer"
    referring_department: Optional[str] = None
    
    # Ethnicity (optional, for bias monitoring)
    ethnicity: Optional[str] = None
    
    def __post_init__(self) -> None:
        if self.weight_kg and self.height_cm and not self.bmi:
            height_m = self.height_cm / 100
            self.bmi = round(self.weight_kg / (height_m ** 2), 1)
    
    @staticmethod
    def hash_patient_id(raw_id: str, salt: str) -> str:
        """
        One-way hash of patient ID for linking without storing PHI.
        
        Args:
            raw_id: Original patient identifier (NEVER stored)
            salt:   Site-specific secret salt
        
        Returns:
            SHA-256 hash (first 16 chars for brevity)
        """
        combined = f"{salt}:{raw_id}"
        return hashlib.sha256(combined.encode()).hexdigest()[:16]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "patient_id_anon": self.patient_id_anon,
            "age_at_scan": self.age_at_scan,
            "sex": self.sex,
            "bmi": self.bmi,
            "clinical_indication": self.clinical_indication,
        }


# =============================================================================
# ACQUISITION METADATA
# =============================================================================

@dataclass
class AcquisitionMetadata:
    """
    CT acquisition technical parameters from DICOM headers.
    Used for QC, preprocessing decisions, and reproducibility.
    """
    
    # Scanner information
    manufacturer: Optional[str] = None         # GE, Siemens, Philips, Canon
    manufacturer_model: Optional[str] = None
    institution_name: Optional[str] = None     # Will be anonymized
    station_name: Optional[str] = None
    
    # Acquisition parameters
    kvp: Optional[float] = None                # Peak kilovoltage
    mas: Optional[float] = None                # Milliampere-seconds
    exposure_time_ms: Optional[float] = None
    slice_thickness_mm: Optional[float] = None
    reconstruction_kernel: Optional[str] = None
    
    # Spatial parameters
    pixel_spacing_mm: Tuple[float, float] = (1.0, 1.0)   # (row, col)
    slice_spacing_mm: Optional[float] = None
    image_orientation: Optional[List[float]] = None        # 6-element cosine
    image_position: Optional[List[float]] = None           # (x, y, z) mm
    
    # Contrast
    contrast_agent: Optional[str] = None
    contrast_volume_ml: Optional[float] = None
    contrast_flow_rate: Optional[float] = None
    
    # Scan timing (for multi-phase)
    scan_date: Optional[str] = None            # YYYY-MM-DD (date only, no time)
    series_number: Optional[int] = None
    series_description: Optional[str] = None
    
    # CT-Dose
    ctdivol: Optional[float] = None           # mGy
    dlp: Optional[float] = None              # mGy·cm
    
    # Reconstruction
    convolution_kernel: Optional[str] = None
    reconstruction_diameter: Optional[float] = None
    
    # Gantry
    gantry_tilt_degrees: float = 0.0
    table_height_mm: Optional[float] = None
    
    def __post_init__(self) -> None:
        # Anonymize institution (replace with hash)
        if self.institution_name:
            self.institution_name = (
                f"SITE_{hashlib.md5(self.institution_name.encode()).hexdigest()[:8]}"
            )
        if self.station_name:
            self.station_name = None            # Remove station name
    
    @property
    def effective_pixel_spacing(self) -> Tuple[float, float]:
        return self.pixel_spacing_mm
    
    @property
    def voxel_spacing_mm(self) -> Tuple[float, float, float]:
        """Full 3D voxel spacing (row_mm, col_mm, slice_mm)."""
        slice_sp = self.slice_spacing_mm or self.slice_thickness_mm or 1.0
        return (
            self.pixel_spacing_mm[0],
            self.pixel_spacing_mm[1],
            slice_sp,
        )


# =============================================================================
# QC RESULT
# =============================================================================

@dataclass
class QCResult:
    """Result of quality control checks on a CT scan."""
    
    # Overall
    passed: bool = True
    quality: ScanQuality = ScanQuality.EXCELLENT
    
    # Individual check results
    slice_thickness_ok: bool = True
    coverage_ok: bool = True           # Head-to-pelvis coverage
    resolution_ok: bool = True
    no_missing_slices: bool = True
    artifact_level_ok: bool = True
    hu_range_ok: bool = True
    body_detected: bool = True
    
    # Measured values
    measured_slice_thickness_mm: Optional[float] = None
    measured_n_slices: Optional[int] = None
    measured_z_coverage_mm: Optional[float] = None
    max_slice_gap_mm: Optional[float] = None
    matrix_size: Optional[Tuple[int, int]] = None
    
    # Artifacts detected
    artifacts_detected: List[ArtifactType] = field(default_factory=list)
    artifact_fraction: float = 0.0     # Fraction of volume affected
    
    # Warnings and failures
    warnings: List[str] = field(default_factory=list)
    failures: List[str] = field(default_factory=list)
    
    # Contrast phase detection
    detected_phase: ContrastPhase = ContrastPhase.UNKNOWN
    aorta_hu: Optional[float] = None
    portal_vein_hu: Optional[float] = None
    
    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)
        if self.quality == ScanQuality.EXCELLENT:
            self.quality = ScanQuality.GOOD
    
    def add_failure(self, msg: str) -> None:
        self.failures.append(msg)
        self.passed = False
        self.quality = ScanQuality.POOR
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "quality": self.quality.value,
            "slice_thickness_ok": self.slice_thickness_ok,
            "coverage_ok": self.coverage_ok,
            "resolution_ok": self.resolution_ok,
            "artifact_level_ok": self.artifact_level_ok,
            "detected_phase": self.detected_phase.value,
            "warnings": self.warnings,
            "failures": self.failures,
            "measured": {
                "n_slices": self.measured_n_slices,
                "z_coverage_mm": self.measured_z_coverage_mm,
                "slice_thickness_mm": self.measured_slice_thickness_mm,
                "max_gap_mm": self.max_slice_gap_mm,
            },
        }


# =============================================================================
# PREPROCESSING CONFIG
# =============================================================================

@dataclass
class PreprocessingConfig:
    """
    Complete configuration for preprocessing a CT scan.
    All parameters with sensible defaults for the pipeline.
    """
    
    # Target voxel spacing (mm)
    target_spacing: Tuple[float, float, float] = (1.5, 1.5, 1.5)
    
    # Interpolation order (0=NN, 1=linear, 3=B-spline)
    interpolation_order: int = 3
    
    # HU clipping range (pre-normalization)
    clip_hu_min: float = -1000.0
    clip_hu_max: float = 3000.0
    
    # Normalization
    normalize: bool = True
    normalization_method: str = "zscore"  # zscore | minmax | none
    
    # Orientation
    target_orientation: OrientationCode = OrientationCode.RAS
    
    # Body masking
    apply_body_mask: bool = True
    body_mask_hu_threshold: float = -300.0  # Air below this
    body_mask_morphology_radius_mm: float = 5.0
    remove_ct_table: bool = True
    
    # Gantry tilt correction
    correct_gantry_tilt: bool = True
    
    # HU windowing for model input
    window_preset: WindowPreset = WindowPreset.SOFT_TISSUE
    custom_window_center: Optional[float] = None
    custom_window_width: Optional[float] = None
    
    # Quality control thresholds
    min_slice_thickness_mm: float = 0.5
    max_slice_thickness_mm: float = 5.0
    min_slices: int = 50
    max_gap_mm: float = 2.0
    min_matrix_size: int = 256
    max_artifact_fraction: float = 0.10
    
    # Contrast handling
    auto_detect_contrast: bool = True
    
    # Output
    save_intermediate: bool = False
    output_dtype: str = "float32"
    compress_output: bool = True       # .nii.gz
    
    def get_window_range(self) -> Tuple[float, float]:
        """Get HU window [min, max] for current preset."""
        windows = {
            WindowPreset.BONE:        (400, 1800),
            WindowPreset.SOFT_TISSUE: (-160, 240),
            WindowPreset.LUNG:        (-1000, -200),
            WindowPreset.BRAIN:       (0, 80),
            WindowPreset.LIVER:       (-15, 135),
            WindowPreset.MEDIASTINUM: (-125, 225),
            WindowPreset.BONE_MARROW: (-200, 800),
        }
        if self.window_preset == WindowPreset.CUSTOM:
            if self.custom_window_center and self.custom_window_width:
                c = self.custom_window_center
                w = self.custom_window_width
                return (c - w / 2, c + w / 2)
        return windows.get(self.window_preset, (-160, 240))


# =============================================================================
# MAIN CT SCAN DATACLASS
# =============================================================================

@dataclass
class CTScan:
    """
    Central dataclass representing a CT scan through the pipeline.
    
    This object travels through all pipeline stages, accumulating
    results at each step.
    
    Usage:
        scan = CTScan(scan_id="CT_001", dicom_dir=Path("/data/raw/case1"))
        # After loading:
        scan.volume_hu         # numpy array [Z, Y, X] in HU
        scan.spacing_mm        # (dz, dy, dx) in mm
        scan.qc_result         # QCResult after quality control
        scan.preprocessed_path # Path to preprocessed NIfTI
    """
    
    # ── Identity ──────────────────────────────────────────────────────────────
    scan_id: str = field(
        default_factory=lambda: f"CT_{uuid.uuid4().hex[:8].upper()}"
    )
    
    # ── Input paths ───────────────────────────────────────────────────────────
    dicom_dir: Optional[Path] = None
    dicom_series_uid: Optional[str] = None
    
    # ── Output paths (populated during pipeline) ──────────────────────────────
    nifti_path: Optional[Path] = None
    anonymized_nifti_path: Optional[Path] = None
    preprocessed_path: Optional[Path] = None
    body_mask_path: Optional[Path] = None
    
    # ── Volumetric data (in memory during processing) ─────────────────────────
    volume_hu: Optional[np.ndarray] = None        # [Z, Y, X] float32 HU
    volume_preprocessed: Optional[np.ndarray] = None  # [Z, Y, X] normalized
    body_mask: Optional[np.ndarray] = None        # [Z, Y, X] bool
    
    # ── Spatial metadata ──────────────────────────────────────────────────────
    spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0)  # (dz, dy, dx)
    origin_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: Optional[np.ndarray] = None        # 3x3 direction matrix
    orientation: OrientationCode = OrientationCode.LPS
    
    # ── Patient & acquisition metadata ───────────────────────────────────────
    patient_metadata: Optional[PatientMetadata] = None
    acquisition_metadata: Optional[AcquisitionMetadata] = None
    
    # ── Contrast & phase ──────────────────────────────────────────────────────
    contrast_phase: ContrastPhase = ContrastPhase.UNKNOWN
    is_contrast_enhanced: bool = False
    
    # ── Quality control ───────────────────────────────────────────────────────
    qc_result: Optional[QCResult] = None
    
    # ── Pipeline tracking ─────────────────────────────────────────────────────
    pipeline_version: str = "1.0.0"
    created_at: str = field(
        default_factory=lambda: datetime.utcnow().isoformat() + "Z"
    )
    processing_log: List[str] = field(default_factory=list)
    
    # ── Pipeline stage results (populated progressively) ──────────────────────
    segmentation_masks: Dict[str, np.ndarray] = field(default_factory=dict)
    segmentation_paths: Dict[str, Path] = field(default_factory=dict)
    detected_lesions: List[Any] = field(default_factory=list)
    measurements: Dict[str, Any] = field(default_factory=dict)
    radiomics_features: Dict[str, Any] = field(default_factory=dict)
    report_path: Optional[Path] = None
    
    def __post_init__(self) -> None:
        if isinstance(self.dicom_dir, str):
            self.dicom_dir = Path(self.dicom_dir)
    
    # ── Convenience properties ────────────────────────────────────────────────
    
    @property
    def volume_shape(self) -> Optional[Tuple[int, int, int]]:
        """Volume shape as (Z, Y, X)."""
        if self.volume_hu is not None:
            return self.volume_hu.shape
        return None
    
    @property
    def voxel_volume_mm3(self) -> float:
        """Single voxel volume in mm³."""
        dz, dy, dx = self.spacing_mm
        return dz * dy * dx
    
    @property
    def total_volume_ml(self) -> Optional[float]:
        """Total scan volume in mL."""
        if self.volume_hu is not None:
            n_voxels = np.prod(self.volume_hu.shape)
            return (n_voxels * self.voxel_volume_mm3) / 1000.0
        return None
    
    @property
    def hu_stats(self) -> Dict[str, float]:
        """Basic HU statistics for the scan volume."""
        if self.volume_hu is None:
            return {}
        body = self.volume_hu[self.body_mask] if self.body_mask is not None \
               else self.volume_hu
        return {
            "mean": float(np.mean(body)),
            "std": float(np.std(body)),
            "min": float(np.min(body)),
            "max": float(np.max(body)),
            "p5": float(np.percentile(body, 5)),
            "p95": float(np.percentile(body, 95)),
        }
    
    def log_step(self, step: str, message: str) -> None:
        """Add entry to pipeline processing log."""
        timestamp = datetime.utcnow().strftime("%H:%M:%S")
        self.processing_log.append(f"[{timestamp}] [{step}] {message}")
    
    def free_memory(self, keep_preprocessed: bool = True) -> None:
        """Release large numpy arrays from memory after saving to disk."""
        self.volume_hu = None
        if not keep_preprocessed:
            self.volume_preprocessed = None
        self.body_mask = None
        self.segmentation_masks.clear()
    
    def to_summary_dict(self) -> Dict[str, Any]:
        """Serializable summary of scan state."""
        return {
            "scan_id": self.scan_id,
            "created_at": self.created_at,
            "shape": self.volume_shape,
            "spacing_mm": self.spacing_mm,
            "contrast_phase": self.contrast_phase.value,
            "is_contrast_enhanced": self.is_contrast_enhanced,
            "qc_passed": self.qc_result.passed if self.qc_result else None,
            "qc_quality": self.qc_result.quality.value if self.qc_result else None,
            "n_lesions_detected": len(self.detected_lesions),
            "paths": {
                "nifti": str(self.nifti_path) if self.nifti_path else None,
                "preprocessed": str(self.preprocessed_path)
                    if self.preprocessed_path else None,
                "report": str(self.report_path) if self.report_path else None,
            },
            "processing_log": self.processing_log,
        }
📄 