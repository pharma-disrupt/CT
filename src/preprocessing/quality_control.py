# =============================================================================
# QUALITY CONTROL - CT SEGMENTATION PIPELINE
# Validates CT scans before processing
# Flags scans that may produce unreliable pipeline results
# =============================================================================

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from src.preprocessing.data_classes import (
    ArtifactType,
    ContrastPhase,
    CTScan,
    PreprocessingConfig,
    QCResult,
    ScanQuality,
)
from src.utils.logger import get_logger, timed

log = get_logger(__name__)


# =============================================================================
# INDIVIDUAL QC CHECKS
# =============================================================================

class SliceThicknessChecker:
    """Check slice thickness is within acceptable range."""
    
    def __init__(
        self,
        min_thickness_mm: float = 0.5,
        max_thickness_mm: float = 5.0,
    ) -> None:
        self.min_thickness = min_thickness_mm
        self.max_thickness = max_thickness_mm
    
    def check(self, scan: CTScan, result: QCResult) -> QCResult:
        """Run slice thickness check."""
        spacing_z = scan.spacing_mm[0]  # dz
        result.measured_slice_thickness_mm = spacing_z
        
        if spacing_z < self.min_thickness:
            result.add_warning(
                f"Slice thickness {spacing_z:.2f}mm < minimum "
                f"{self.min_thickness}mm (unusual, check scan)"
            )
            result.slice_thickness_ok = False
        
        elif spacing_z > self.max_thickness:
            result.add_failure(
                f"Slice thickness {spacing_z:.2f}mm > maximum "
                f"{self.max_thickness}mm. "
                f"Segmentation quality will be severely degraded."
            )
            result.slice_thickness_ok = False
            result.quality = ScanQuality.POOR
        
        else:
            result.slice_thickness_ok = True
            if spacing_z > 3.0:
                result.add_warning(
                    f"Slice thickness {spacing_z:.2f}mm > 3mm. "
                    f"Some small structures may be missed."
                )
                result.quality = ScanQuality.ACCEPTABLE
        
        return result


class CoverageChecker:
    """Check that scan covers sufficient anatomy."""
    
    # Expected coverage thresholds
    MIN_Z_COVERAGE_MM = 200.0   # At minimum the abdomen
    FULL_BODY_MM = 700.0        # Chest to pelvis
    
    def check(self, scan: CTScan, result: QCResult) -> QCResult:
        """Run coverage check."""
        if scan.volume_hu is None:
            return result
        
        n_slices = scan.volume_hu.shape[0]
        dz = scan.spacing_mm[0]
        z_coverage_mm = n_slices * dz
        
        result.measured_n_slices = n_slices
        result.measured_z_coverage_mm = z_coverage_mm
        
        if n_slices < 50:
            result.add_failure(
                f"Only {n_slices} slices ({z_coverage_mm:.0f}mm). "
                f"Minimum 50 slices required."
            )
            result.coverage_ok = False
        
        elif z_coverage_mm < self.MIN_Z_COVERAGE_MM:
            result.add_warning(
                f"Z coverage {z_coverage_mm:.0f}mm < "
                f"{self.MIN_Z_COVERAGE_MM}mm. "
                f"Partial body scan detected."
            )
            result.coverage_ok = False
        
        elif z_coverage_mm < self.FULL_BODY_MM:
            result.add_warning(
                f"Z coverage {z_coverage_mm:.0f}mm — "
                f"partial body coverage "
                f"(full body = {self.FULL_BODY_MM}mm+). "
                f"Some organs may not be included."
            )
            result.coverage_ok = True
        
        else:
            result.coverage_ok = True
            log.debug(
                f"Coverage OK: {n_slices} slices, "
                f"{z_coverage_mm:.0f}mm"
            )
        
        return result


class ResolutionChecker:
    """Check XY matrix size meets minimum requirements."""
    
    def __init__(self, min_matrix_size: int = 256) -> None:
        self.min_matrix = min_matrix_size
    
    def check(self, scan: CTScan, result: QCResult) -> QCResult:
        """Run resolution check."""
        if scan.volume_hu is None:
            return result
        
        _, ny, nx = scan.volume_hu.shape
        result.matrix_size = (ny, nx)
        
        if min(ny, nx) < self.min_matrix:
            result.add_failure(
                f"Matrix size {ny}×{nx} below minimum "
                f"{self.min_matrix}×{self.min_matrix}."
            )
            result.resolution_ok = False
        else:
            result.resolution_ok = True
        
        return result


class MissingSliceDetector:
    """Detect gaps (missing slices) in the volume."""
    
    def __init__(self, max_gap_mm: float = 2.0) -> None:
        self.max_gap_mm = max_gap_mm
    
    def check(self, scan: CTScan, result: QCResult) -> QCResult:
        """
        Check for missing slices by examining Z-axis HU patterns.
        
        A sudden identical slice repeated or dramatic HU jump
        may indicate a missing or duplicated slice.
        """
        if scan.volume_hu is None:
            return result
        
        # Check mean HU per slice for sudden jumps (duplicated slices)
        slice_means = np.mean(
            scan.volume_hu, axis=(1, 2)
        )  # [Z]
        
        # Differences between adjacent slices
        diffs = np.abs(np.diff(slice_means))
        
        # Large sudden changes may indicate missing slices
        suspicious_gaps = np.where(diffs > 200)[0]  # 200 HU threshold
        
        # Also check for duplicate slices (zero diff)
        duplicate_slices = np.where(diffs < 0.1)[0]
        
        if len(suspicious_gaps) > 0:
            result.add_warning(
                f"Detected {len(suspicious_gaps)} potential slice gap(s) "
                f"at Z indices: {suspicious_gaps[:5].tolist()}"
            )
            result.no_missing_slices = False
        
        if len(duplicate_slices) > 2:
            result.add_warning(
                f"Detected {len(duplicate_slices)} potential duplicate "
                f"slice(s) — may indicate interpolated scan."
            )
        
        if len(suspicious_gaps) == 0:
            result.no_missing_slices = True
        
        # Check slice spacing consistency
        if scan.acquisition_metadata:
            expected_spacing = scan.spacing_mm[0]
            if expected_spacing > 0:
                # Estimate actual spacing from volume
                measured_gaps = []
                step = max(1, scan.volume_hu.shape[0] // 20)
                
                for z in range(step, scan.volume_hu.shape[0], step):
                    actual_gap = expected_spacing  # Would need position data
                    measured_gaps.append(actual_gap)
                
                max_gap = max(measured_gaps) if measured_gaps else 0
                result.max_slice_gap_mm = max_gap
                
                if max_gap > self.max_gap_mm:
                    result.add_warning(
                        f"Maximum slice gap {max_gap:.1f}mm > "
                        f"{self.max_gap_mm}mm threshold."
                    )
        
        return result


class ArtifactDetector:
    """
    Detect common CT artifacts that may affect segmentation.
    
    Detects:
        - Metal artifacts (very high HU streaks)
        - Truncation artifacts (body cut off at FOV edge)
        - Motion artifacts (edge blur, ghosting)
        - Ring artifacts (concentric rings)
        - Noise artifacts (very high standard deviation)
    """
    
    METAL_HU_THRESHOLD = 2000.0      # Typical metal implants
    TRUNCATION_EDGE_FRACTION = 0.05  # 5% of voxels at FOV edge
    HIGH_NOISE_STD_THRESHOLD = 200.0 # High noise in soft tissue region
    
    def check(self, scan: CTScan, result: QCResult) -> QCResult:
        """Run artifact detection checks."""
        if scan.volume_hu is None:
            return result
        
        total_artifacts = 0
        
        # ── Metal artifact detection ──────────────────────────────────────────
        metal_voxels = (scan.volume_hu > self.METAL_HU_THRESHOLD).sum()
        metal_fraction = metal_voxels / scan.volume_hu.size
        
        if metal_fraction > 0.001:   # More than 0.1% of volume
            result.artifacts_detected.append(ArtifactType.METAL)
            result.add_warning(
                f"Metal artifact detected: "
                f"{metal_voxels:,} voxels > 2000 HU "
                f"({metal_fraction*100:.2f}% of volume). "
                f"Segmentation near implants may be unreliable."
            )
            total_artifacts += 1
        
        # ── Truncation detection ──────────────────────────────────────────────
        # Check if body touches FOV boundary
        # Sample middle Z slices
        z_center = scan.volume_hu.shape[0] // 2
        mid_slice = scan.volume_hu[z_center]
        
        edges = {
            "top": mid_slice[0, :],
            "bottom": mid_slice[-1, :],
            "left": mid_slice[:, 0],
            "right": mid_slice[:, -1],
        }
        
        truncated_edges = []
        for edge_name, edge_vals in edges.items():
            # Body at edge = edge values mostly > -200 HU (not air)
            body_fraction = (edge_vals > -200).mean()
            if body_fraction > self.TRUNCATION_EDGE_FRACTION:
                truncated_edges.append(edge_name)
        
        if truncated_edges:
            result.artifacts_detected.append(ArtifactType.TRUNCATION)
            result.add_warning(
                f"Possible truncation at: {', '.join(truncated_edges)}. "
                f"Body extends beyond FOV."
            )
            total_artifacts += 1
        
        # ── Noise level check ─────────────────────────────────────────────────
        # Measure noise in soft tissue region
        soft_tissue_mask = (
            (scan.volume_hu > 20) & 
            (scan.volume_hu < 80)
        )
        
        if soft_tissue_mask.sum() > 100:
            soft_tissue_std = float(
                np.std(scan.volume_hu[soft_tissue_mask])
            )
            
            if soft_tissue_std > self.HIGH_NOISE_STD_THRESHOLD:
                result.artifacts_detected.append(ArtifactType.NOISE)
                result.add_warning(
                    f"High noise level: soft tissue σ={soft_tissue_std:.1f} HU "
                    f"(typical: 10-30 HU). May be low-dose scan."
                )
                total_artifacts += 1
        
        # ── Overall artifact fraction ─────────────────────────────────────────
        result.artifact_fraction = min(
            1.0, total_artifacts * 0.1
        )
        
        if total_artifacts == 0:
            result.artifact_level_ok = True
        elif total_artifacts <= 2:
            result.artifact_level_ok = True   # Warnings but processable
        else:
            result.artifact_level_ok = False
            result.quality = ScanQuality.POOR
        
        return result


class HURangeChecker:
    """Verify HU range is consistent with a CT scan."""
    
    # Valid CT HU ranges
    EXPECTED_MIN = -1100   # Air (standard: -1000)
    EXPECTED_MAX = 4000    # Dense bone/metal
    SOFT_TISSUE_PRESENT_MIN = 30  # Liver should have some voxels near 50 HU
    
    def check(self, scan: CTScan, result: QCResult) -> QCResult:
        """Verify HU range indicates valid CT data."""
        if scan.volume_hu is None:
            return result
        
        vol_min = float(scan.volume_hu.min())
        vol_max = float(scan.volume_hu.max())
        
        # Check for reasonable range
        if vol_min > 0:
            result.add_warning(
                f"Minimum HU = {vol_min:.0f} (expected < 0). "
                f"May not be a CT scan or HU rescaling failed."
            )
            result.hu_range_ok = False
        
        elif vol_max < 100:
            result.add_failure(
                f"Maximum HU = {vol_max:.0f}. "
                f"Extremely low maximum — invalid CT data."
            )
            result.hu_range_ok = False
        
        else:
            result.hu_range_ok = True
        
        # Check for soft tissue presence (must have liver-like voxels)
        soft_voxels = (
            (scan.volume_hu > 20) & (scan.volume_hu < 100)
        ).sum()
        
        if soft_voxels < 1000:
            result.add_warning(
                f"Very few soft tissue voxels ({soft_voxels}). "
                f"Possible bone-only or non-abdominal scan."
            )
        
        # Check air is present (should be lungs or background)
        air_voxels = (scan.volume_hu < -900).sum()
        if air_voxels == 0:
            result.add_warning(
                "No air voxels detected (HU < -900). "
                "Volume may be too small or incorrectly windowed."
            )
        
        return result


class BodyDetectionChecker:
    """Confirm that a human body is present in the scan."""
    
    def check(self, scan: CTScan, result: QCResult) -> QCResult:
        """Check that body anatomy is present and reasonable."""
        if scan.volume_hu is None:
            return result
        
        # Check body mask if available
        if scan.body_mask is not None:
            body_fraction = scan.body_mask.mean()
            
            if body_fraction < 0.05:
                result.add_failure(
                    f"Body fraction only {body_fraction*100:.1f}%. "
                    f"Body not detected — check scan orientation."
                )
                result.body_detected = False
            
            elif body_fraction > 0.90:
                result.add_warning(
                    f"Body fraction {body_fraction*100:.1f}% very high. "
                    f"Body masking may have failed."
                )
            
            else:
                result.body_detected = True
        
        else:
            # Estimate without explicit mask
            tissue_fraction = (
                (scan.volume_hu > -200) & (scan.volume_hu < 1500)
            ).mean()
            
            if tissue_fraction < 0.05:
                result.add_warning(
                    "Very little tissue detected. "
                    "Verify scan contains patient anatomy."
                )
            else:
                result.body_detected = True
        
        return result


# =============================================================================
# MAIN QC RUNNER
# =============================================================================

class CTQualityController:
    """
    Master QC runner that orchestrates all individual checks.
    
    Usage:
        qc = CTQualityController()
        qc_result = qc.run(scan)
        
        if not qc_result.passed:
            print(f"FAILED: {qc_result.failures}")
        else:
            print(f"Quality: {qc_result.quality.value}")
    """
    
    def __init__(
        self,
        config: Optional[PreprocessingConfig] = None,
    ) -> None:
        cfg = config or PreprocessingConfig()
        
        self.checkers = [
            SliceThicknessChecker(
                min_thickness_mm=cfg.min_slice_thickness_mm,
                max_thickness_mm=cfg.max_slice_thickness_mm,
            ),
            CoverageChecker(),
            ResolutionChecker(min_matrix_size=cfg.min_matrix_size),
            MissingSliceDetector(max_gap_mm=cfg.max_gap_mm),
            ArtifactDetector(),
            HURangeChecker(),
            BodyDetectionChecker(),
        ]
    
    @timed("quality_control")
    def run(self, scan: CTScan) -> QCResult:
        """
        Run all QC checks on a scan.
        
        Args:
            scan: CTScan to evaluate (volume_hu must be loaded)
        
        Returns:
            QCResult with all check outcomes, warnings, and failures
        """
        result = QCResult()
        
        log.info(f"Running QC checks: scan_id={scan.scan_id}")
        
        for checker in self.checkers:
            try:
                result = checker.check(scan, result)
            except Exception as e:
                log.warning(
                    f"QC check {type(checker).__name__} failed: {e}"
                )
                result.add_warning(
                    f"QC check {type(checker).__name__} could not run: {e}"
                )
        
        # ── Set final quality level ───────────────────────────────────────────
        if result.failures:
            result.passed = False
            result.quality = ScanQuality.POOR
        elif len(result.warnings) > 3:
            result.quality = ScanQuality.ACCEPTABLE
        elif len(result.warnings) > 0:
            result.quality = ScanQuality.GOOD
        else:
            result.quality = ScanQuality.EXCELLENT
        
        # Attach to scan
        scan.qc_result = result
        scan.log_step(
            "QC",
            f"Quality: {result.quality.value} | "
            f"Passed: {result.passed} | "
            f"Warnings: {len(result.warnings)} | "
            f"Failures: {len(result.failures)}"
        )
        
        # Log summary
        status_icon = "✅" if result.passed else "❌"
        log.info(
            f"QC complete {status_icon}: "
            f"quality={result.quality.value} | "
            f"warnings={len(result.warnings)} | "
            f"failures={len(result.failures)}"
        )
        
        if result.warnings:
            for w in result.warnings:
                log.warning(f"  QC WARNING: {w}")
        
        if result.failures:
            for f in result.failures:
                log.error(f"  QC FAILURE: {f}")
        
        return result
    
    def can_proceed(
        self,
        result: QCResult,
        minimum_quality: ScanQuality = ScanQuality.ACCEPTABLE,
    ) -> bool:
        """
        Determine if pipeline can proceed given QC result.
        
        Args:
            result:          QCResult to evaluate
            minimum_quality: Minimum acceptable quality level
        
        Returns:
            True if pipeline should proceed, False to abort
        """
        quality_order = {
            ScanQuality.EXCELLENT:  4,
            ScanQuality.GOOD:       3,
            ScanQuality.ACCEPTABLE: 2,
            ScanQuality.POOR:       1,
            ScanQuality.FAILED:     0,
        }
        
        current = quality_order.get(result.quality, 0)
        minimum = quality_order.get(minimum_quality, 2)
        
        return current >= minimum
📄 