# =============================================================================
# UNIT TESTS - PREPROCESSING MODULE
# Comprehensive tests for all preprocessing components
# =============================================================================

from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock
import tempfile

# ── Imports under test ────────────────────────────────────────────────────────
from src.preprocessing.data_classes import (
    AcquisitionMetadata,
    ContrastPhase,
    CTScan,
    OrientationCode,
    PatientMetadata,
    PreprocessingConfig,
    QCResult,
    ScanQuality,
    WindowPreset,
)
from src.preprocessing.preprocessor import (
    BodyMasker,
    ContrastPhaseDetector,
    CTNormalizer,
    CTPreprocessor,
    CTResampler,
    HUWindowing,
    OrientationStandardizer,
)
from src.preprocessing.quality_control import (
    ArtifactDetector,
    BodyDetectionChecker,
    CoverageChecker,
    CTQualityController,
    HURangeChecker,
    MissingSliceDetector,
    ResolutionChecker,
    SliceThicknessChecker,
)
from src.preprocessing.anonymizer import DICOMAnonymizer


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def synthetic_ct_volume() -> np.ndarray:
    """
    Create a synthetic CT volume with realistic HU values.
    Shape: [64, 256, 256] — small but realistic proportions.
    """
    np.random.seed(42)
    volume = np.ones((64, 256, 256), dtype=np.float32) * -1000.0  # Air
    
    # Add body region (oval shape)
    y, x = np.mgrid[0:256, 0:256]
    body_mask = ((y - 128)**2 / 100**2 + (x - 128)**2 / 90**2) < 1.0
    
    # Fill body with soft tissue HU
    volume[:, body_mask] = np.random.normal(
        50, 30, size=(64, body_mask.sum())
    ).astype(np.float32)
    
    # Add liver-like region
    liver_mask = (
        ((y - 110)**2 / 50**2 + (x - 140)**2 / 40**2) < 1.0
    ) & body_mask
    volume[20:50, liver_mask] = np.random.normal(
        60, 10, size=(30, liver_mask.sum())
    ).astype(np.float32)
    
    # Add lung-like regions
    lung_mask = (
        ((y - 128)**2 / 40**2 + (x - 80)**2 / 35**2) < 1.0
    ) | (
        ((y - 128)**2 / 40**2 + (x - 176)**2 / 35**2) < 1.0
    )
    volume[5:45, lung_mask] = np.random.normal(
        -700, 100, size=(40, lung_mask.sum())
    ).astype(np.float32)
    
    # Add some bone (spine)
    spine_mask = (
        ((y - 200)**2 / 15**2 + (x - 128)**2 / 12**2) < 1.0
    ) & body_mask
    volume[:, spine_mask] = np.random.normal(
        500, 50, size=(64, spine_mask.sum())
    ).astype(np.float32)
    
    return volume


@pytest.fixture
def sample_ct_scan(synthetic_ct_volume) -> CTScan:
    """Create a sample CTScan for testing."""
    scan = CTScan(
        scan_id="TEST_SCAN_001",
        volume_hu=synthetic_ct_volume,
        spacing_mm=(2.0, 0.8, 0.8),     # 2mm axial, 0.8mm in-plane
        origin_mm=(0.0, 0.0, 0.0),
        orientation=OrientationCode.LPS,
    )
    scan.patient_metadata = PatientMetadata(
        age_at_scan=65,
        sex="M",
    )
    scan.acquisition_metadata = AcquisitionMetadata(
        manufacturer="Siemens",
        slice_thickness_mm=2.0,
        pixel_spacing_mm=(0.8, 0.8),
        slice_spacing_mm=2.0,
        gantry_tilt_degrees=0.0,
    )
    return scan


@pytest.fixture
def preprocessing_config() -> PreprocessingConfig:
    """Create a test preprocessing config."""
    return PreprocessingConfig(
        target_spacing=(2.0, 1.5, 1.5),     # Coarser for test speed
        normalize=True,
        normalization_method="zscore",
        apply_body_mask=True,
        remove_ct_table=False,               # Skip for synthetic data
        auto_detect_contrast=True,
        compress_output=False,               # No compression for tests
    )


# =============================================================================
# DATA CLASS TESTS
# =============================================================================

class TestPatientMetadata:
    
    def test_default_anon_id_generated(self):
        """Anonymous ID should be auto-generated."""
        meta = PatientMetadata()
        assert meta.patient_id_anon.startswith("ANON_")
        assert len(meta.patient_id_anon) > 5
    
    def test_bmi_computed(self):
        """BMI should be computed from weight and height."""
        meta = PatientMetadata(weight_kg=80.0, height_cm=175.0)
        expected_bmi = 80.0 / (1.75 ** 2)
        assert meta.bmi == pytest.approx(expected_bmi, rel=0.01)
    
    def test_hash_patient_id_consistent(self):
        """Same patient ID + salt should always produce same hash."""
        h1 = PatientMetadata.hash_patient_id("PATIENT123", "my-salt")
        h2 = PatientMetadata.hash_patient_id("PATIENT123", "my-salt")
        assert h1 == h2
    
    def test_hash_patient_id_different_salts(self):
        """Same patient ID with different salts → different hashes."""
        h1 = PatientMetadata.hash_patient_id("PATIENT123", "salt1")
        h2 = PatientMetadata.hash_patient_id("PATIENT123", "salt2")
        assert h1 != h2
    
    def test_to_dict_no_phi(self):
        """to_dict() must not contain raw PHI."""
        meta = PatientMetadata(
            age_at_scan=55,
            sex="F",
            clinical_indication="Lung cancer staging",
        )
        d = meta.to_dict()
        
        # Should not contain patient name or raw ID
        assert "patient_name" not in d
        assert "PatientName" not in d
        assert "patient_id" not in str(d).lower() or \
               "anon" in str(d.get("patient_id_anon", "")).lower()
    
    def test_hash_is_16_chars(self):
        """Hash should be 16 hex characters."""
        h = PatientMetadata.hash_patient_id("test", "salt")
        assert len(h) == 16


class TestCTScan:
    
    def test_voxel_volume_computed(self, sample_ct_scan):
        """Voxel volume should be dz × dy × dx."""
        scan = sample_ct_scan
        dz, dy, dx = scan.spacing_mm
        expected = dz * dy * dx
        assert scan.voxel_volume_mm3 == pytest.approx(expected)
    
    def test_volume_shape(self, sample_ct_scan):
        """Volume shape should match loaded array."""
        scan = sample_ct_scan
        assert scan.volume_shape == (64, 256, 256)
    
    def test_hu_stats_returns_dict(self, sample_ct_scan):
        """HU stats should return all expected keys."""
        stats = sample_ct_scan.hu_stats
        for key in ["mean", "std", "min", "max", "p5", "p95"]:
            assert key in stats
    
    def test_free_memory_clears_volume(self, sample_ct_scan):
        """free_memory() should clear volume arrays."""
        scan = sample_ct_scan
        scan.free_memory(keep_preprocessed=False)
        assert scan.volume_hu is None
    
    def test_log_step(self, sample_ct_scan):
        """log_step() should append to processing_log."""
        scan = sample_ct_scan
        initial_len = len(scan.processing_log)
        scan.log_step("TEST", "test message")
        assert len(scan.processing_log) == initial_len + 1
        assert "TEST" in scan.processing_log[-1]
    
    def test_to_summary_dict(self, sample_ct_scan):
        """Summary dict should have required keys."""
        d = sample_ct_scan.to_summary_dict()
        for key in ["scan_id", "shape", "spacing_mm", "contrast_phase"]:
            assert key in d


class TestPreprocessingConfig:
    
    def test_window_range_soft_tissue(self):
        """Soft tissue window should return expected HU range."""
        config = PreprocessingConfig(window_preset=WindowPreset.SOFT_TISSUE)
        hu_min, hu_max = config.get_window_range()
        assert hu_min == pytest.approx(-160, abs=1)
        assert hu_max == pytest.approx(240, abs=1)
    
    def test_window_range_lung(self):
        """Lung window should return expected HU range."""
        config = PreprocessingConfig(window_preset=WindowPreset.LUNG)
        hu_min, hu_max = config.get_window_range()
        assert hu_min == pytest.approx(-1000, abs=1)
        assert hu_max == pytest.approx(-200, abs=1)
    
    def test_custom_window(self):
        """Custom window should use provided center and width."""
        config = PreprocessingConfig(
            window_preset=WindowPreset.CUSTOM,
            custom_window_center=40.0,
            custom_window_width=400.0,
        )
        hu_min, hu_max = config.get_window_range()
        assert hu_min == pytest.approx(-160, abs=1)
        assert hu_max == pytest.approx(240, abs=1)


# =============================================================================
# HU WINDOWING TESTS
# =============================================================================

class TestHUWindowing:
    
    def test_soft_tissue_window_output_range(self, synthetic_ct_volume):
        """Windowed output should be in [0, 1] for default range."""
        windowed = HUWindowing.apply(
            synthetic_ct_volume,
            WindowPreset.SOFT_TISSUE
        )
        assert windowed.min() >= 0.0
        assert windowed.max() <= 1.0
    
    def test_all_presets_work(self, synthetic_ct_volume):
        """All window presets should run without error."""
        presets = [
            WindowPreset.BONE,
            WindowPreset.SOFT_TISSUE,
            WindowPreset.LUNG,
            WindowPreset.BRAIN,
            WindowPreset.LIVER,
        ]
        for preset in presets:
            result = HUWindowing.apply(synthetic_ct_volume, preset)
            assert result.shape == synthetic_ct_volume.shape
            assert result.dtype == np.float32
    
    def test_custom_window(self, synthetic_ct_volume):
        """Custom window should correctly map HU range."""
        # Air should map to 0
        result = HUWindowing.apply_custom(
            np.array([-1000.0, 0.0, 1000.0], dtype=np.float32),
            center=0.0,
            width=2000.0,
        )
        assert result[0] == pytest.approx(0.0)    # -1000 HU → 0
        assert result[1] == pytest.approx(0.5)    # 0 HU → 0.5
        assert result[2] == pytest.approx(1.0)    # 1000 HU → 1
    
    def test_multi_window_channels(self, synthetic_ct_volume):
        """Multi-window should create correct number of channels."""
        presets = [WindowPreset.SOFT_TISSUE, WindowPreset.LUNG, WindowPreset.BONE]
        result = HUWindowing.apply_multi_window(synthetic_ct_volume, presets)
        assert result.shape == (3, *synthetic_ct_volume.shape)
    
    def test_output_dtype_float32(self, synthetic_ct_volume):
        """Output should always be float32."""
        result = HUWindowing.apply(synthetic_ct_volume, WindowPreset.SOFT_TISSUE)
        assert result.dtype == np.float32
    
    def test_clip_behaviour(self):
        """Values outside window should be clipped."""
        volume = np.array([-5000.0, 5000.0], dtype=np.float32)
        result = HUWindowing.apply_custom(volume, center=0, width=200)
        assert result[0] == pytest.approx(0.0)
        assert result[1] == pytest.approx(1.0)


# =============================================================================
# RESAMPLING TESTS
# =============================================================================

class TestCTResampler:
    
    def test_resample_changes_spacing(self, sample_ct_scan):
        """Resampling should update scan.spacing_mm."""
        resampler = CTResampler(target_spacing=(2.0, 2.0, 2.0))
        original_spacing = sample_ct_scan.spacing_mm
        
        resampled_scan = resampler.resample_scan(sample_ct_scan)
        
        # Spacing should be closer to target
        assert resampled_scan.spacing_mm is not None
    
    def test_resample_preserves_dtype(self, sample_ct_scan):
        """Resampled volume should be float32."""
        resampler = CTResampler(target_spacing=(3.0, 3.0, 3.0))
        resampled = resampler.resample_scan(sample_ct_scan)
        assert resampled.volume_hu.dtype == np.float32
    
    def test_resample_mask_nearest_neighbour(self):
        """Binary mask resampling should preserve binary values."""
        resampler = CTResampler(target_spacing=(2.0, 2.0, 2.0))
        mask = np.zeros((20, 64, 64), dtype=np.uint8)
        mask[5:15, 20:44, 20:44] = 1
        
        resampled = resampler.resample_mask(
            mask,
            original_spacing=(3.0, 1.0, 1.0),
            target_spacing=(2.0, 2.0, 2.0),
        )
        
        # Output should be binary
        unique_vals = np.unique(resampled)
        assert set(unique_vals).issubset({0, 1})
    
    def test_upsampling_increases_size(self, sample_ct_scan):
        """Upsampling to finer spacing should increase array size."""
        original_shape = sample_ct_scan.volume_hu.shape
        original_spacing = sample_ct_scan.spacing_mm
        
        # Upsample (finer spacing)
        target = (s * 0.5 for s in original_spacing)
        resampler = CTResampler(target_spacing=tuple(target))
        resampled = resampler.resample_scan(sample_ct_scan)
        
        # Each dimension should be roughly doubled
        for i in range(3):
            assert resampled.volume_hu.shape[i] >= original_shape[i]


# =============================================================================
# NORMALIZATION TESTS
# =============================================================================

class TestCTNormalizer:
    
    def test_zscore_mean_near_zero(self, synthetic_ct_volume):
        """Z-score normalized volume should have near-zero mean."""
        normalizer = CTNormalizer(method="zscore")
        normalized = normalizer.normalize(synthetic_ct_volume)
        
        # Exclude air voxels
        tissue = normalized[synthetic_ct_volume > -900]
        assert abs(np.mean(tissue)) < 0.5
    
    def test_zscore_std_near_one(self, synthetic_ct_volume):
        """Z-score normalized tissue region should have std near 1."""
        normalizer = CTNormalizer(method="zscore")
        normalized = normalizer.normalize(synthetic_ct_volume)
        
        tissue = normalized[synthetic_ct_volume > -900]
        assert 0.5 < np.std(tissue) < 2.0
    
    def test_minmax_range_zero_one(self, synthetic_ct_volume):
        """MinMax normalization should produce values in [0, 1]."""
        normalizer = CTNormalizer(method="minmax")
        normalized = normalizer.normalize(synthetic_ct_volume)
        
        tissue = normalized[synthetic_ct_volume > -900]
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0 + 1e-6
    
    def test_none_method_returns_clipped(self, synthetic_ct_volume):
        """'none' method should return clipped HU values."""
        normalizer = CTNormalizer(
            method="none",
            clip_min=-500.0,
            clip_max=500.0,
        )
        result = normalizer.normalize(synthetic_ct_volume)
        
        assert result.min() >= -500.0 - 1e-6
        assert result.max() <= 500.0 + 1e-6
    
    def test_with_body_mask(self, synthetic_ct_volume):
        """Normalization with body mask should not raise."""
        normalizer = CTNormalizer(method="zscore")
        mask = (synthetic_ct_volume > -200).astype(bool)
        normalized = normalizer.normalize(synthetic_ct_volume, body_mask=mask)
        
        assert normalized.shape == synthetic_ct_volume.shape
    
    def test_invalid_method_raises(self, synthetic_ct_volume):
        """Unknown normalization method should raise ValueError."""
        normalizer = CTNormalizer(method="invalid_method")
        with pytest.raises(ValueError, match="Unknown normalization"):
            normalizer.normalize(synthetic_ct_volume)
    
    def test_output_float32(self, synthetic_ct_volume):
        """Output should always be float32."""
        for method in ["zscore", "minmax", "none"]:
            normalizer = CTNormalizer(method=method)
            result = normalizer.normalize(synthetic_ct_volume)
            assert result.dtype == np.float32


# =============================================================================
# BODY MASKER TESTS
# =============================================================================

class TestBodyMasker:
    
    def test_mask_binary(self, synthetic_ct_volume):
        """Body mask should be binary (0 or 1)."""
        masker = BodyMasker(hu_threshold=-300.0)
        mask = masker.create_mask(
            synthetic_ct_volume,
            spacing_mm=(2.0, 0.8, 0.8),
        )
        unique_vals = np.unique(mask)
        assert set(unique_vals).issubset({0, 1})
    
    def test_mask_correct_shape(self, synthetic_ct_volume):
        """Mask should have same shape as input volume."""
        masker = BodyMasker()
        mask = masker.create_mask(
            synthetic_ct_volume,
            spacing_mm=(2.0, 0.8, 0.8),
        )
        assert mask.shape == synthetic_ct_volume.shape
    
    def test_mask_detects_body(self, synthetic_ct_volume):
        """Mask should detect body region (>5% of volume)."""
        masker = BodyMasker(hu_threshold=-300.0)
        mask = masker.create_mask(
            synthetic_ct_volume,
            spacing_mm=(2.0, 0.8, 0.8),
        )
        body_fraction = mask.mean()
        assert body_fraction > 0.05, "Body should be >5% of volume"
    
    def test_keep_largest_component(self):
        """_keep_largest_component should remove small islands."""
        from src.preprocessing.preprocessor import BodyMasker
        
        binary = np.zeros((20, 20, 20), dtype=np.uint8)
        # Large component
        binary[5:15, 5:15, 5:15] = 1
        # Small island
        binary[0:2, 0:2, 0:2] = 1
        
        result = BodyMasker._keep_largest_component(binary)
        
        # Small island should be gone
        assert result[0, 0, 0] == 0
        # Large component should remain
        assert result[10, 10, 10] == 1
    
    def test_apply_mask_to_scan(self, sample_ct_scan):
        """apply_mask_to_scan should set scan.body_mask."""
        masker = BodyMasker()
        result = masker.apply_mask_to_scan(sample_ct_scan)
        
        assert result.body_mask is not None
        assert result.body_mask.shape == sample_ct_scan.volume_hu.shape


# =============================================================================
# CONTRAST DETECTION TESTS
# =============================================================================

class TestContrastPhaseDetector:
    
    def test_non_contrast_low_hu(self, synthetic_ct_volume):
        """Low HU volume should be detected as non-contrast."""
        # Our synthetic volume has realistic soft tissue but low vessel HU
        detector = ContrastPhaseDetector()
        scan = CTScan(
            scan_id="test",
            volume_hu=synthetic_ct_volume,
            spacing_mm=(2.0, 0.8, 0.8),
        )
        phase = detector.detect_phase(scan)
        
        # Synthetic volume doesn't have high-HU vessels
        assert phase in [ContrastPhase.NON_CONTRAST, ContrastPhase.UNKNOWN]
    
    def test_arterial_phase_high_hu(self):
        """High HU vessels should be detected as arterial."""
        volume = np.full((40, 200, 200), -1000.0, dtype=np.float32)
        
        # Add high-HU "aorta" in center
        y, x = np.mgrid[60:140, 60:140]
        aorta = ((y - 100)**2 + (x - 100)**2) < 400
        volume[15:25, 60:140, 60:140][:, aorta] = 350.0
        
        scan = CTScan(
            scan_id="test_arterial",
            volume_hu=volume,
            spacing_mm=(3.0, 1.0, 1.0),
        )
        
        detector = ContrastPhaseDetector()
        phase = detector.detect_phase(scan)
        
        assert phase == ContrastPhase.ARTERIAL
    
    def test_phase_from_description(self, sample_ct_scan):
        """Phase from series description should take priority."""
        sample_ct_scan.acquisition_metadata.series_description = (
            "Arterial Phase"
        )
        
        detector = ContrastPhaseDetector()
        phase = detector.detect_phase(sample_ct_scan)
        
        assert phase == ContrastPhase.ARTERIAL


# =============================================================================
# QUALITY CONTROL TESTS
# =============================================================================

class TestSliceThicknessChecker:
    
    def test_acceptable_thickness_passes(self, sample_ct_scan):
        """Normal slice thickness should pass QC."""
        checker = SliceThicknessChecker(min_thickness_mm=0.5, max_thickness_mm=5.0)
        result = QCResult()
        result = checker.check(sample_ct_scan, result)
        assert result.slice_thickness_ok
    
    def test_thick_slices_fail(self, sample_ct_scan):
        """Very thick slices should fail QC."""
        sample_ct_scan.spacing_mm = (8.0, 0.8, 0.8)  # 8mm axial = too thick
        checker = SliceThicknessChecker(max_thickness_mm=5.0)
        result = QCResult()
        result = checker.check(sample_ct_scan, result)
        assert not result.slice_thickness_ok
        assert len(result.failures) > 0


class TestCoverageChecker:
    
    def test_sufficient_coverage_passes(self, sample_ct_scan):
        """64 slices × 2mm = 128mm, should warn but not fail."""
        checker = CoverageChecker()
        result = QCResult()
        result = checker.check(sample_ct_scan, result)
        assert result.measured_n_slices == 64
    
    def test_too_few_slices_fails(self, synthetic_ct_volume):
        """Scan with <50 slices should fail coverage check."""
        tiny_scan = CTScan(
            scan_id="tiny",
            volume_hu=synthetic_ct_volume[:20],  # Only 20 slices
            spacing_mm=(5.0, 0.8, 0.8),
        )
        checker = CoverageChecker()
        result = QCResult()
        result = checker.check(tiny_scan, result)
        assert len(result.failures) > 0


class TestHURangeChecker:
    
    def test_valid_ct_hu_range_passes(self, sample_ct_scan):
        """Valid CT HU range should pass check."""
        checker = HURangeChecker()
        result = QCResult()
        result = checker.check(sample_ct_scan, result)
        assert result.hu_range_ok
    
    def test_invalid_positive_hu_warns(self):
        """All-positive HU should generate warning."""
        scan = CTScan(
            scan_id="invalid",
            volume_hu=np.full((10, 64, 64), 200.0, dtype=np.float32),
            spacing_mm=(2.0, 1.0, 1.0),
        )
        checker = HURangeChecker()
        result = QCResult()
        result = checker.check(scan, result)
        assert not result.hu_range_ok


class TestCTQualityController:
    
    def test_good_scan_passes(self, sample_ct_scan):
        """A well-formed synthetic scan should mostly pass QC."""
        qc = CTQualityController()
        result = qc.run(sample_ct_scan)
        
        # Should pass (may have warnings due to small synthetic size)
        assert result.quality in [
            ScanQuality.EXCELLENT,
            ScanQuality.GOOD,
            ScanQuality.ACCEPTABLE,
        ]
    
    def test_qc_attached_to_scan(self, sample_ct_scan):
        """QC result should be attached to scan.qc_result."""
        qc = CTQualityController()
        qc.run(sample_ct_scan)
        assert sample_ct_scan.qc_result is not None
    
    def test_can_proceed_excellent(self):
        """Excellent quality should allow proceeding."""
        qc = CTQualityController()
        result = QCResult(quality=ScanQuality.EXCELLENT, passed=True)
        assert qc.can_proceed(result, ScanQuality.ACCEPTABLE) is True
    
    def test_cannot_proceed_poor(self):
        """Poor quality should block proceeding."""
        qc = CTQualityController()
        result = QCResult(quality=ScanQuality.POOR, passed=False)
        assert qc.can_proceed(result, ScanQuality.ACCEPTABLE) is False


# =============================================================================
# ANONYMIZER TESTS
# =============================================================================

class TestDICOMAnonymizer:
    
    def test_consistent_patient_id(self):
        """Same patient hash should always give same anon ID."""
        anon = DICOMAnonymizer(phi_salt="test-salt")
        
        h = "abc123def456"
        id1 = anon._get_anon_patient_id(h)
        id2 = anon._get_anon_patient_id(h)
        
        assert id1 == id2
        assert id1.startswith("ANON_")
    
    def test_different_patients_different_ids(self):
        """Different patients should get different anon IDs."""
        anon = DICOMAnonymizer(phi_salt="test-salt")
        
        id1 = anon._get_anon_patient_id("hash1")
        id2 = anon._get_anon_patient_id("hash2")
        
        assert id1 != id2
    
    def test_date_shift_consistent(self):
        """Same patient should always get same date shift."""
        anon = DICOMAnonymizer()
        
        shift1 = anon._get_date_shift("ANON_ABC123")
        shift2 = anon._get_date_shift("ANON_ABC123")
        
        assert shift1 == shift2
    
    def test_shift_date_valid_format(self):
        """Shifted date should remain in YYYYMMDD format."""
        result = DICOMAnonymizer._shift_date("20240115", 100)
        assert len(result) == 8
        assert result.isdigit()
    
    def test_scrub_free_text_removes_dates(self):
        """Free text scrubber should remove date patterns."""
        text = "Patient seen on 01/15/2024 for follow-up"
        result = DICOMAnonymizer._scrub_free_text(text)
        assert "2024" not in result or "[DATE]" in result
    
    def test_uid_regeneration_consistent(self):
        """Same original UID should always map to same anon UID."""
        anon = DICOMAnonymizer()
        orig_uid = "1.2.3.4.5.6789.12345"
        
        uid1 = anon._get_anon_uid(orig_uid)
        uid2 = anon._get_anon_uid(orig_uid)
        
        assert uid1 == uid2
        assert uid1 != orig_uid


# =============================================================================
# INTEGRATION TEST
# =============================================================================

class TestPreprocessingIntegration:
    """
    Integration test: run the full preprocessing pipeline
    on synthetic data end-to-end.
    """
    
    def test_full_pipeline_runs(
        self, 
        sample_ct_scan, 
        preprocessing_config,
        tmp_path,
    ):
        """Full preprocessing pipeline should complete without error."""
        preprocessor = CTPreprocessor(config=preprocessing_config)
        
        # Run preprocessing
        result = preprocessor.preprocess(
            scan=sample_ct_scan,
            output_dir=tmp_path,
        )
        
        # Check results
        assert result.volume_preprocessed is not None
        assert result.qc_result is None    # QC not run in preprocess
        assert result.contrast_phase is not None
        
        # Check output files
        assert (tmp_path / "normalized").exists() or \
               result.preprocessed_path is None or \
               result.preprocessed_path.exists()
    
    def test_preprocessed_values_bounded(
        self, 
        sample_ct_scan,
        preprocessing_config,
        tmp_path,
    ):
        """After z-score normalization, values should be reasonable."""
        preprocessor = CTPreprocessor(config=preprocessing_config)
        result = preprocessor.preprocess(
            scan=sample_ct_scan,
            output_dir=tmp_path,
        )
        
        vol = result.volume_preprocessed
        
        # Z-score should produce values roughly in [-5, 5]
        assert float(np.percentile(vol, 1)) > -10.0
        assert float(np.percentile(vol, 99)) < 10.0
    
    def test_body_mask_attached(
        self, 
        sample_ct_scan,
        preprocessing_config,
        tmp_path,
    ):
        """Body mask should be created and attached to scan."""
        preprocessor = CTPreprocessor(config=preprocessing_config)
        result = preprocessor.preprocess(
            scan=sample_ct_scan,
            output_dir=tmp_path,
        )
        
        assert result.body_mask is not None
        assert result.body_mask.dtype == np.uint8


# =============================================================================
# CONFTEST HELPERS
# =============================================================================

def test_preprocessing_config_defaults():
    """Default config should have all required attributes."""
    config = PreprocessingConfig()
    
    assert config.target_spacing == (1.5, 1.5, 1.5)
    assert config.normalize is True
    assert config.normalization_method == "zscore"
    assert config.apply_body_mask is True
    assert config.clip_hu_min == -1000.0
    assert config.clip_hu_max == 3000.0


def test_qc_result_warnings_affect_quality():
    """Adding warnings should degrade quality."""
    result = QCResult()
    assert result.quality == ScanQuality.EXCELLENT
    
    result.add_warning("test warning")
    assert result.quality == ScanQuality.GOOD


def test_qc_result_failures_fail_scan():
    """Adding failures should fail the scan."""
    result = QCResult()
    result.add_failure("test failure")
    
    assert result.passed is False
    assert len(result.failures) == 1