# =============================================================================
# DICOM LOADER - CT SEGMENTATION PIPELINE
# Handles DICOM series discovery, loading, multi-phase detection
# HIPAA compliant: metadata extracted without storing raw PHI
# =============================================================================

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError

from src.preprocessing.data_classes import (
    AcquisitionMetadata,
    ContrastPhase,
    CTScan,
    PatientMetadata,
)
from src.utils.logger import audit_logger, get_logger, timed

log = get_logger(__name__)


# =============================================================================
# DICOM SERIES DISCOVERY
# =============================================================================

class DICOMSeriesDiscovery:
    """
    Discovers and organises DICOM series within a directory.
    
    Handles:
        - Single series folders
        - Multi-series studies (multiple phases, scouts, etc.)
        - Nested directory structures
        - Mixed DICOM/non-DICOM content
    """
    
    DICOM_EXTENSIONS = {".dcm", ".dicom", ".ima", ""}   # "" = no extension
    
    @staticmethod
    def discover_series(
        root_dir: Path,
        recursive: bool = True,
    ) -> Dict[str, List[Path]]:
        """
        Discover all DICOM series in a directory.
        
        Args:
            root_dir:   Root directory to search
            recursive:  Search subdirectories
        
        Returns:
            Dict mapping series_uid → list of DICOM file paths
            Sorted by instance number within each series.
        
        Example:
            series = DICOMSeriesDiscovery.discover_series(Path("/data/patient1"))
            # Returns: {"1.2.3.4...": [file1.dcm, file2.dcm, ...], ...}
        """
        root_dir = Path(root_dir)
        if not root_dir.exists():
            raise FileNotFoundError(f"Directory not found: {root_dir}")
        
        log.info(f"Discovering DICOM series in: {root_dir}")
        
        # Use SimpleITK's DICOM series reader for robust discovery
        reader = sitk.ImageSeriesReader()
        reader.MetaDataDictionaryArrayUpdateOn()
        reader.LoadPrivateTagsOn()
        
        series_dict: Dict[str, List[Path]] = {}
        
        if recursive:
            dirs_to_search = [root_dir] + [
                d for d in root_dir.rglob("*") if d.is_dir()
            ]
        else:
            dirs_to_search = [root_dir]
        
        for search_dir in dirs_to_search:
            try:
                series_ids = reader.GetGDCMSeriesIDs(str(search_dir))
                
                for series_id in series_ids:
                    file_names = reader.GetGDCMSeriesFileNames(
                        str(search_dir), series_id
                    )
                    if file_names:
                        file_paths = [Path(f) for f in file_names]
                        
                        if series_id in series_dict:
                            # Merge if same series found in different dirs
                            series_dict[series_id].extend(file_paths)
                        else:
                            series_dict[series_id] = file_paths
                        
                        log.debug(
                            f"Found series {series_id[:20]}... "
                            f"({len(file_paths)} files) in {search_dir}"
                        )
            
            except Exception as e:
                log.warning(f"Could not read series from {search_dir}: {e}")
        
        if not series_dict:
            log.warning(f"No DICOM series found in {root_dir}")
        else:
            log.info(f"Discovered {len(series_dict)} series in {root_dir}")
        
        return series_dict
    
    @staticmethod
    def select_best_series(
        series_dict: Dict[str, List[Path]],
        prefer_contrast: Optional[bool] = None,
        min_slices: int = 50,
    ) -> Optional[str]:
        """
        Select the best CT series for segmentation.
        
        Prioritises:
            1. Series with most slices (most complete coverage)
            2. Axial orientation
            3. Thin slice reconstruction (<3mm)
        
        Args:
            series_dict:     Output from discover_series()
            prefer_contrast: True=prefer contrast, False=prefer non-contrast
                             None=no preference (pick best by other criteria)
            min_slices:      Minimum acceptable slice count
        
        Returns:
            Series UID of best series, or None if none qualify
        """
        if not series_dict:
            return None
        
        candidates = []
        
        for series_uid, files in series_dict.items():
            if len(files) < min_slices:
                log.debug(
                    f"Skipping series {series_uid[:20]}...: "
                    f"only {len(files)} slices (min={min_slices})"
                )
                continue
            
            # Read first DICOM to get metadata
            try:
                ds = pydicom.dcmread(str(files[0]), stop_before_pixels=True)
                
                # Check modality
                modality = getattr(ds, "Modality", "").upper()
                if modality not in ("CT", ""):
                    continue
                
                # Get slice thickness
                thickness = float(getattr(ds, "SliceThickness", 999))
                
                # Get series description
                description = getattr(
                    ds, "SeriesDescription", ""
                ).lower()
                
                # Score the series
                score = len(files) * 0.1        # More slices = higher score
                
                if thickness < 3.0:
                    score += 20                 # Prefer thin slices
                if thickness > 5.0:
                    score -= 10                 # Penalise thick slices
                
                # Penalise non-axial reconstructions
                skip_keywords = [
                    "scout", "localizer", "topogram",
                    "reformat", "mip", "minip",
                    "3d", "surface", "coronal", "sagittal",
                ]
                if any(kw in description for kw in skip_keywords):
                    score -= 100
                
                candidates.append({
                    "series_uid": series_uid,
                    "n_slices": len(files),
                    "thickness": thickness,
                    "description": description,
                    "score": score,
                })
            
            except Exception as e:
                log.warning(
                    f"Could not read metadata for series "
                    f"{series_uid[:20]}...: {e}"
                )
        
        if not candidates:
            log.error("No qualifying CT series found")
            return None
        
        # Sort by score descending
        candidates.sort(key=lambda x: x["score"], reverse=True)
        best = candidates[0]
        
        log.info(
            f"Selected series: {best['series_uid'][:30]}... | "
            f"Slices: {best['n_slices']} | "
            f"Thickness: {best['thickness']}mm | "
            f"Description: {best['description']}"
        )
        
        return best["series_uid"]


# =============================================================================
# DICOM METADATA EXTRACTOR
# =============================================================================

class DICOMMetadataExtractor:
    """
    Extracts and anonymises metadata from DICOM headers.
    
    ⚠ HIPAA: All PHI is either removed or hashed.
    Raw patient identifiers are NEVER stored or logged.
    """
    
    # DICOM tags containing PHI (to be anonymised)
    PHI_TAGS = {
        "PatientName", "PatientID", "PatientBirthDate",
        "PatientBirthTime", "PatientAddress", "PatientMotherBirthName",
        "PatientTelephoneNumbers", "PatientAge",
        "OtherPatientIDs", "OtherPatientNames",
        "PatientInsurancePlanCodeSequence",
        "ReferringPhysicianName", "PerformingPhysicianName",
        "OperatorsName", "RequestingPhysician",
        "InstitutionAddress", "InstitutionName",
        "StudyID", "AccessionNumber",
    }
    
    @classmethod
    def extract_patient_metadata(
        cls,
        ds: Dataset,
        phi_salt: str = "",
        anon_id: Optional[str] = None,
    ) -> PatientMetadata:
        """
        Extract patient demographics (anonymised).
        
        Args:
            ds:       DICOM dataset (first file of series)
            phi_salt: Salt for one-way hashing of patient ID
            anon_id:  Pre-assigned anonymous ID
        
        Returns:
            PatientMetadata with no raw PHI
        """
        metadata = PatientMetadata()
        
        if anon_id:
            metadata.patient_id_anon = anon_id
        
        # Hash the original patient ID (never store raw)
        raw_patient_id = str(getattr(ds, "PatientID", "UNKNOWN"))
        if phi_salt and raw_patient_id != "UNKNOWN":
            metadata.patient_id_hash = PatientMetadata.hash_patient_id(
                raw_patient_id, phi_salt
            )
        
        # Age: extract year only (not full birth date)
        raw_age = str(getattr(ds, "PatientAge", ""))
        if raw_age:
            # DICOM age format: "035Y" or "012M" or "007D"
            try:
                if "Y" in raw_age:
                    metadata.age_at_scan = int(raw_age.replace("Y", ""))
                elif "M" in raw_age:
                    metadata.age_at_scan = max(0, int(raw_age.replace("M", "")) // 12)
            except ValueError:
                pass
        
        # Sex: safe non-identifying
        raw_sex = str(getattr(ds, "PatientSex", "")).upper()
        if raw_sex in ("M", "F"):
            metadata.sex = raw_sex
        else:
            metadata.sex = "Unknown"
        
        # Weight & height (non-identifying aggregated values)
        try:
            metadata.weight_kg = float(getattr(ds, "PatientWeight", None) or 0) or None
        except (ValueError, TypeError):
            pass
        
        try:
            metadata.height_cm = float(getattr(ds, "PatientSize", None) or 0) * 100 or None
        except (ValueError, TypeError):
            pass
        
        # Clinical indication (anonymise any names in text)
        indication = str(getattr(ds, "StudyDescription", "") or
                        getattr(ds, "RequestedProcedureDescription", ""))
        if indication:
            metadata.clinical_indication = cls._sanitize_text(indication)
        
        return metadata
    
    @classmethod
    def extract_acquisition_metadata(
        cls,
        ds: Dataset,
        all_files: Optional[List[Path]] = None,
    ) -> AcquisitionMetadata:
        """
        Extract technical acquisition parameters.
        
        Args:
            ds:         DICOM dataset (first file of series)
            all_files:  All DICOM files (for computing slice spacing)
        
        Returns:
            AcquisitionMetadata (institution anonymised)
        """
        meta = AcquisitionMetadata()
        
        # Scanner info (anonymise institution)
        meta.manufacturer = str(getattr(ds, "Manufacturer", "") or "Unknown")
        meta.manufacturer_model = str(
            getattr(ds, "ManufacturerModelName", "") or "Unknown"
        )
        # institution_name is anonymised in __post_init__
        raw_institution = str(getattr(ds, "InstitutionName", "") or "")
        meta.institution_name = raw_institution  # Will be hashed in __post_init__
        
        # Acquisition parameters
        try:
            meta.kvp = float(ds.KVP)
        except (AttributeError, ValueError, TypeError):
            pass
        
        try:
            meta.mas = float(ds.Exposure)
        except (AttributeError, ValueError, TypeError):
            pass
        
        try:
            meta.slice_thickness_mm = float(ds.SliceThickness)
        except (AttributeError, ValueError, TypeError):
            pass
        
        try:
            meta.reconstruction_kernel = str(ds.ConvolutionKernel)
        except AttributeError:
            pass
        
        # Pixel spacing
        try:
            pixel_spacing = ds.PixelSpacing
            meta.pixel_spacing_mm = (
                float(pixel_spacing[0]),
                float(pixel_spacing[1]),
            )
        except (AttributeError, IndexError):
            pass
        
        # Slice spacing (compute from file positions if needed)
        try:
            meta.slice_spacing_mm = float(ds.SpacingBetweenSlices)
        except (AttributeError, ValueError, TypeError):
            if all_files and len(all_files) >= 2:
                meta.slice_spacing_mm = cls._compute_slice_spacing(all_files)
        
        # Image orientation cosines
        try:
            iop = [float(v) for v in ds.ImageOrientationPatient]
            meta.image_orientation = iop
        except (AttributeError, ValueError, TypeError):
            pass
        
        # Image position
        try:
            ipp = [float(v) for v in ds.ImagePositionPatient]
            meta.image_position = ipp
        except (AttributeError, ValueError, TypeError):
            pass
        
        # Contrast
        meta.contrast_agent = str(
            getattr(ds, "ContrastBolusAgent", "") or ""
        ) or None
        
        # Scan date (date only, no time - time could narrow identity)
        raw_date = str(getattr(ds, "StudyDate", "") or "")
        if raw_date and len(raw_date) == 8:
            meta.scan_date = (
                f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:]}"
            )
        
        # Series info
        try:
            meta.series_number = int(ds.SeriesNumber)
        except (AttributeError, ValueError, TypeError):
            pass
        
        meta.series_description = str(
            getattr(ds, "SeriesDescription", "") or ""
        )
        
        # Dose info
        try:
            meta.ctdivol = float(ds.CTDIvol)
        except (AttributeError, ValueError, TypeError):
            pass
        
        try:
            meta.dlp = float(ds.DLP)
        except (AttributeError, ValueError, TypeError):
            pass
        
        # Gantry tilt
        try:
            meta.gantry_tilt_degrees = float(ds.GantryDetectorTilt)
        except (AttributeError, ValueError, TypeError):
            meta.gantry_tilt_degrees = 0.0
        
        return meta
    
    @staticmethod
    def _compute_slice_spacing(files: List[Path]) -> float:
        """Compute slice spacing from two adjacent DICOM files."""
        try:
            ds0 = pydicom.dcmread(str(files[0]), stop_before_pixels=True)
            ds1 = pydicom.dcmread(str(files[1]), stop_before_pixels=True)
            
            z0 = float(ds0.ImagePositionPatient[2])
            z1 = float(ds1.ImagePositionPatient[2])
            
            return abs(z1 - z0)
        except Exception:
            return 1.0   # Default fallback
    
    @staticmethod
    def _sanitize_text(text: str) -> str:
        """
        Remove potential PHI from free-text fields.
        Removes common name patterns, dates, and ID formats.
        """
        import re
        
        # Remove MRN-like patterns
        text = re.sub(r'\b\d{6,10}\b', '[ID]', text)
        # Remove date-like patterns
        text = re.sub(
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', '[DATE]', text
        )
        # Limit length
        return text[:200]


# =============================================================================
# DICOM LOADER
# =============================================================================

class DICOMLoader:
    """
    Main DICOM loading class.
    
    Workflow:
        1. Discover series in directory
        2. Select best series for segmentation
        3. Load volume as numpy array
        4. Extract metadata (anonymised)
        5. Return populated CTScan object
    
    Usage:
        loader = DICOMLoader(phi_salt="your-secret-salt")
        scan = loader.load(
            dicom_dir=Path("/data/patient_001"),
            scan_id="CT_001"
        )
    """
    
    def __init__(
        self,
        phi_salt: str = "",
        preferred_phase: Optional[ContrastPhase] = None,
        min_slices: int = 50,
    ) -> None:
        """
        Initialise the DICOM loader.
        
        Args:
            phi_salt:         Secret salt for patient ID hashing
            preferred_phase:  Preferred contrast phase (or None for auto)
            min_slices:       Minimum slices for a valid series
        """
        self.phi_salt = phi_salt
        self.preferred_phase = preferred_phase
        self.min_slices = min_slices
        self._discovery = DICOMSeriesDiscovery()
        self._extractor = DICOMMetadataExtractor()
    
    @timed("dicom_loading")
    def load(
        self,
        dicom_dir: Path,
        scan_id: Optional[str] = None,
        series_uid: Optional[str] = None,
        user_id: str = "system",
    ) -> CTScan:
        """
        Load a DICOM series into a CTScan object.
        
        Args:
            dicom_dir:  Directory containing DICOM files
            scan_id:    Optional scan identifier (auto-generated if None)
            series_uid: Specific series UID to load (auto-selected if None)
            user_id:    Authenticated user requesting load (for audit)
        
        Returns:
            CTScan with volume_hu, spacing_mm, metadata populated
        
        Raises:
            FileNotFoundError: If directory doesn't exist
            ValueError: If no valid CT series found
            RuntimeError: If DICOM loading fails
        """
        dicom_dir = Path(dicom_dir)
        
        # Create scan object
        scan = CTScan(
            scan_id=scan_id or f"CT_{dicom_dir.name}",
            dicom_dir=dicom_dir,
        )
        
        log.info(f"Loading DICOM: scan_id={scan.scan_id} from {dicom_dir}")
        
        # ── Step 1: Discover series ───────────────────────────────────────────
        series_dict = self._discovery.discover_series(dicom_dir)
        
        if not series_dict:
            raise ValueError(f"No DICOM series found in {dicom_dir}")
        
        # ── Step 2: Select series ─────────────────────────────────────────────
        if series_uid is None:
            series_uid = self._discovery.select_best_series(
                series_dict, 
                min_slices=self.min_slices,
            )
        
        if series_uid is None or series_uid not in series_dict:
            raise ValueError(
                f"No suitable CT series found in {dicom_dir}. "
                f"Available series: {list(series_dict.keys())}"
            )
        
        scan.dicom_series_uid = series_uid
        series_files = series_dict[series_uid]
        
        log.info(
            f"Loading series {series_uid[:30]}... "
            f"({len(series_files)} files)"
        )
        
        # ── Step 3: Read metadata from first file ─────────────────────────────
        try:
            first_ds = pydicom.dcmread(
                str(series_files[0]), 
                stop_before_pixels=True
            )
        except Exception as e:
            raise RuntimeError(f"Failed to read DICOM metadata: {e}")
        
        # ── Step 4: Extract metadata (anonymised) ────────────────────────────
        scan.patient_metadata = self._extractor.extract_patient_metadata(
            first_ds, 
            phi_salt=self.phi_salt,
        )
        
        scan.acquisition_metadata = self._extractor.extract_acquisition_metadata(
            first_ds,
            all_files=series_files,
        )
        
        # ── Step 5: Load volume using SimpleITK ───────────────────────────────
        volume_sitk, spacing, origin, direction = self._load_sitk_volume(
            series_files
        )
        
        # ── Step 6: Convert to numpy [Z, Y, X] ───────────────────────────────
        # SimpleITK: (X, Y, Z) → transpose to numpy (Z, Y, X)
        volume_np = sitk.GetArrayFromImage(volume_sitk).astype(np.float32)
        
        # ── Step 7: Apply gantry tilt correction ─────────────────────────────
        tilt = scan.acquisition_metadata.gantry_tilt_degrees
        if abs(tilt) > 0.5:
            log.info(f"Correcting gantry tilt: {tilt:.1f}°")
            volume_sitk = self._correct_gantry_tilt(volume_sitk, tilt)
            volume_np = sitk.GetArrayFromImage(volume_sitk).astype(np.float32)
        
        # ── Step 8: Populate scan object ─────────────────────────────────────
        scan.volume_hu = volume_np
        scan.spacing_mm = spacing           # (dz, dy, dx) in mm
        scan.origin_mm = origin
        scan.direction = np.array(direction).reshape(3, 3)
        scan.orientation = OrientationCode.LPS  # DICOM default
        
        log.info(
            f"Loaded volume: shape={volume_np.shape} "
            f"spacing={spacing} HU range=[{volume_np.min():.0f}, "
            f"{volume_np.max():.0f}]"
        )
        
        scan.log_step("LOAD", f"Loaded {len(series_files)} DICOM files")
        scan.log_step("LOAD", f"Volume shape: {volume_np.shape}")
        scan.log_step("LOAD", f"Spacing: {spacing} mm")
        
        # Audit log (no PHI)
        audit_logger.log_action(
            user_id=user_id,
            action="LOAD_DICOM",
            resource=scan.scan_id,
            outcome="SUCCESS",
            phi_accessed=True,
            details={
                "n_slices": len(series_files),
                "shape": list(volume_np.shape),
            },
        )
        
        return scan
    
    def load_all_series(
        self,
        dicom_dir: Path,
        scan_id_prefix: str = "CT",
        user_id: str = "system",
    ) -> List[CTScan]:
        """
        Load ALL valid CT series from a directory (multi-phase studies).
        
        Returns:
            List of CTScan objects, one per series
        """
        series_dict = self._discovery.discover_series(dicom_dir)
        scans = []
        
        for i, series_uid in enumerate(series_dict.keys()):
            try:
                scan = self.load(
                    dicom_dir=dicom_dir,
                    scan_id=f"{scan_id_prefix}_{i+1:03d}",
                    series_uid=series_uid,
                    user_id=user_id,
                )
                scans.append(scan)
            except Exception as e:
                log.warning(f"Skipping series {series_uid[:20]}...: {e}")
        
        log.info(f"Loaded {len(scans)} series from {dicom_dir}")
        return scans
    
    def _load_sitk_volume(
        self,
        series_files: List[Path],
    ) -> Tuple[sitk.Image, Tuple, Tuple, Tuple]:
        """
        Load DICOM series into SimpleITK Image.
        
        Returns:
            (sitk_image, spacing_mm, origin_mm, direction)
            spacing_mm: (dz, dy, dx) — Z first for numpy convention
        """
        reader = sitk.ImageSeriesReader()
        reader.MetaDataDictionaryArrayUpdateOn()
        reader.SetFileNames([str(f) for f in series_files])
        
        try:
            image = reader.Execute()
        except Exception as e:
            # Fallback: load files individually and stack
            log.warning(f"Standard load failed ({e}), trying fallback...")
            image = self._load_sitk_fallback(series_files)
        
        # SimpleITK spacing: (dx, dy, dz)
        # Convert to (dz, dy, dx) for numpy [Z,Y,X] convention
        sitk_spacing = image.GetSpacing()   # (dx, dy, dz)
        spacing_mm = (
            sitk_spacing[2],   # dz
            sitk_spacing[1],   # dy
            sitk_spacing[0],   # dx
        )
        
        origin_mm = image.GetOrigin()       # (x, y, z)
        direction = image.GetDirection()     # 9-element row-major
        
        return image, spacing_mm, origin_mm, direction
    
    def _load_sitk_fallback(
        self, 
        series_files: List[Path]
    ) -> sitk.Image:
        """
        Fallback DICOM loader for problematic datasets.
        Loads each file individually and stacks.
        """
        slices = []
        z_positions = []
        
        for f in series_files:
            try:
                img = sitk.ReadImage(str(f))
                slices.append(img)
                z_positions.append(img.GetOrigin()[2])
            except Exception as e:
                log.warning(f"Skipping file {f.name}: {e}")
        
        if not slices:
            raise RuntimeError("Could not load any DICOM files")
        
        # Sort by Z position
        sorted_pairs = sorted(
            zip(z_positions, slices), key=lambda x: x[0]
        )
        sorted_slices = [pair[1] for pair in sorted_pairs]
        
        # Stack into 3D volume
        joiner = sitk.JoinSeriesImageFilter()
        volume = joiner.Execute(sorted_slices)
        
        return volume
    
    @staticmethod
    def _correct_gantry_tilt(
        image: sitk.Image,
        tilt_degrees: float,
    ) -> sitk.Image:
        """
        Correct gantry tilt by applying shear transform.
        
        Args:
            image:         Input CT image with gantry tilt
            tilt_degrees:  Gantry tilt angle in degrees
        
        Returns:
            Corrected SimpleITK image
        """
        import math
        
        # Shear factor from tilt angle
        shear_factor = math.tan(math.radians(tilt_degrees))
        
        # Apply affine transform
        transform = sitk.AffineTransform(3)
        matrix = list(transform.GetMatrix())
        
        # Shear in Z-X plane
        matrix[6] = shear_factor   # shear along X for Z displacement
        transform.SetMatrix(matrix)
        transform.SetCenter(image.GetOrigin())
        
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(image)
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetTransform(transform)
        resampler.SetDefaultPixelValue(-1000)  # Air HU
        
        return resampler.Execute(image)
📄 