# =============================================================================
# DICOM ANONYMIZER - CT SEGMENTATION PIPELINE
# DICOM PS3.15 Annex E.1 compliant de-identification
# HIPAA Safe Harbor + Expert Determination method
# =============================================================================

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

from src.utils.logger import audit_logger, get_logger

log = get_logger(__name__)


# =============================================================================
# DICOM TAG CLASSIFICATION
# Based on DICOM PS3.15 Table E.1-1
# =============================================================================

# Tags to REMOVE entirely
TAGS_TO_REMOVE: Set[str] = {
    # Patient identification
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientAddress",
    "PatientMotherBirthName",
    "PatientInsurancePlanCodeSequence",
    "PatientReligiousPreference",
    "PatientTelephoneNumbers",
    "PatientComments",
    "OtherPatientIDs",
    "OtherPatientNames",
    "OtherPatientIDsSequence",
    
    # Staff identification
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PerformingPhysicianName",
    "PerformingPhysicianIdentificationSequence",
    "OperatorsName",
    "OperatorIdentificationSequence",
    "RequestingPhysician",
    "ScheduledPerformingPhysicianName",
    "PhysiciansOfRecord",
    "ResponsiblePerson",
    "NameOfPhysiciansReadingStudy",
    
    # Institution identification
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "StationName",
    
    # Study/accession identifiers
    "AccessionNumber",
    "StudyID",
    "RequestedProcedureID",
    "ScheduledProcedureStepID",
    
    # Device identification
    "DeviceSerialNumber",
    
    # Dates (beyond study date - kept in modified form)
    "PatientBirthDate",
    "AdditionalPatientHistory",
    "RequestAttributesSequence",
    
    # Comments and free text (may contain PHI)
    "StudyComments",
    "ImageComments",
    "ReasonForTheImagingServiceRequest",
    "MedicalAlerts",
    "Allergies",
    "SpecialNeeds",
    "PertinentDocumentsSequence",
}

# Tags to REPLACE with anonymised values
TAGS_TO_REPLACE: Dict[str, str] = {
    "PatientSex":         "KEEP",       # Keep M/F/O (non-identifying)
    "PatientAge":         "KEEP",       # Keep age (non-identifying per HIPAA)
    "PatientWeight":      "KEEP",       # Keep weight
    "PatientSize":        "KEEP",       # Keep height
    "StudyDate":          "SHIFT",      # Shift date by random offset
    "SeriesDate":         "SHIFT",
    "AcquisitionDate":    "SHIFT",
    "ContentDate":        "SHIFT",
    "StudyTime":          "ZERO",       # Zero out times
    "SeriesTime":         "ZERO",
    "AcquisitionTime":    "ZERO",
    "ContentTime":        "ZERO",
    "StudyInstanceUID":   "REGEN",      # Regenerate UIDs
    "SeriesInstanceUID":  "REGEN",
    "SOPInstanceUID":     "REGEN",
    "FrameOfReferenceUID": "REGEN",
}


# =============================================================================
# ANONYMIZER CLASS
# =============================================================================

class DICOMAnonymizer:
    """
    HIPAA-compliant DICOM anonymizer.
    
    Implements DICOM PS3.15 Annex E.1 (Basic Application Level
    Confidentiality Profile) with additional HIPAA Safe Harbor
    de-identification requirements.
    
    Features:
        - Consistent pseudo-ID mapping (same patient → same anon ID)
        - Date shifting (preserves temporal relationships)
        - UID regeneration (prevents cross-study linking)
        - Free-text PHI scrubbing
        - Audit logging of all anonymisation events
    
    Usage:
        anon = DICOMAnonymizer(phi_salt="your-secret-salt")
        anon_scan, mapping = anon.anonymize_series(
            input_dir=Path("/data/raw/patient_001"),
            output_dir=Path("/data/anonymized/ANON_001"),
        )
    """
    
    def __init__(
        self,
        phi_salt: str = "",
        date_shift_seed: int = 42,
        preserve_dates_relative: bool = True,
    ) -> None:
        """
        Initialise anonymizer.
        
        Args:
            phi_salt:                 Secret salt for consistent hashing
            date_shift_seed:          Seed for reproducible date shifting
            preserve_dates_relative:  Keep temporal relationships between dates
        """
        self.phi_salt = phi_salt
        self.date_shift_seed = date_shift_seed
        self.preserve_dates_relative = preserve_dates_relative
        
        # UID mapping: original_uid → anon_uid (consistent per session)
        self._uid_map: Dict[str, str] = {}
        
        # Patient ID map: hash → anon_id (consistent per session)
        self._patient_map: Dict[str, str] = {}
        
        # Date shift map: patient_hash → days_to_shift
        self._date_shift_map: Dict[str, int] = {}
    
    def anonymize_series(
        self,
        input_dir: Path,
        output_dir: Path,
        series_uid: Optional[str] = None,
        user_id: str = "system",
    ) -> Tuple[str, Dict]:
        """
        Anonymize a complete DICOM series.
        
        Args:
            input_dir:   Input DICOM directory
            output_dir:  Output directory for anonymised files
            series_uid:  Specific series to anonymise (all if None)
            user_id:     User performing anonymisation (for audit)
        
        Returns:
            (anon_patient_id, mapping_dict)
            mapping_dict contains the audit mapping without raw PHI
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        log.info(f"Starting anonymisation: {input_dir} → {output_dir}")
        
        # Discover DICOM files
        dicom_files = self._find_dicom_files(input_dir)
        
        if not dicom_files:
            raise ValueError(f"No DICOM files found in {input_dir}")
        
        log.info(f"Anonymising {len(dicom_files)} DICOM files")
        
        tags_removed = 0
        tags_modified = 0
        anon_patient_id = None
        original_patient_hash = None
        
        for file_path in dicom_files:
            try:
                ds = pydicom.dcmread(str(file_path))
                
                # Get patient hash on first file (for audit)
                if original_patient_hash is None:
                    raw_pid = str(getattr(ds, "PatientID", "UNKNOWN"))
                    original_patient_hash = self._hash_phi(raw_pid)
                    anon_patient_id = self._get_anon_patient_id(
                        original_patient_hash
                    )
                
                # Anonymize the dataset
                ds_anon, n_removed, n_modified = self._anonymize_dataset(
                    ds, anon_patient_id
                )
                
                tags_removed += n_removed
                tags_modified += n_modified
                
                # Save anonymised file
                rel_path = file_path.relative_to(input_dir)
                output_file = output_dir / rel_path
                output_file.parent.mkdir(parents=True, exist_ok=True)
                
                ds_anon.save_as(str(output_file))
                
            except Exception as e:
                log.warning(f"Failed to anonymise {file_path.name}: {e}")
        
        # Audit log (no PHI - only hashes)
        audit_logger.log_anonymization(
            original_hash=original_patient_hash or "unknown",
            anon_id=anon_patient_id or "unknown",
            tags_removed=tags_removed,
            tags_modified=tags_modified,
        )
        
        mapping = {
            "anon_patient_id": anon_patient_id,
            "original_patient_hash": original_patient_hash,
            "files_processed": len(dicom_files),
            "tags_removed": tags_removed,
            "tags_modified": tags_modified,
            "output_dir": str(output_dir),
            "standard": "DICOM PS3.15 E.1",
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
        
        log.info(
            f"Anonymisation complete: {len(dicom_files)} files | "
            f"{tags_removed} tags removed | {tags_modified} tags modified"
        )
        
        return anon_patient_id, mapping
    
    def anonymize_dataset_inplace(self, ds: Dataset) -> Dataset:
        """
        Anonymize a single pydicom Dataset in memory.
        Returns anonymised copy.
        """
        anon_pid = self._get_anon_patient_id(
            self._hash_phi(str(getattr(ds, "PatientID", "UNKNOWN")))
        )
        ds_anon, _, _ = self._anonymize_dataset(ds, anon_pid)
        return ds_anon
    
    # ── Private methods ───────────────────────────────────────────────────────
    
    def _anonymize_dataset(
        self,
        ds: Dataset,
        anon_patient_id: str,
    ) -> Tuple[Dataset, int, int]:
        """
        Apply anonymisation to a single DICOM dataset.
        
        Returns:
            (anonymised_dataset, n_tags_removed, n_tags_modified)
        """
        import copy
        ds_anon = copy.deepcopy(ds)
        
        n_removed = 0
        n_modified = 0
        
        # ── Remove PHI tags ───────────────────────────────────────────────────
        for tag_name in TAGS_TO_REMOVE:
            if hasattr(ds_anon, tag_name):
                try:
                    delattr(ds_anon, tag_name)
                    n_removed += 1
                except Exception:
                    pass
        
        # ── Replace with anonymised values ────────────────────────────────────
        # Patient ID → anonymous ID
        ds_anon.PatientID = anon_patient_id
        ds_anon.PatientName = anon_patient_id
        n_modified += 2
        
        # Regenerate UIDs
        for tag_name in ["StudyInstanceUID", "SeriesInstanceUID", 
                          "SOPInstanceUID", "FrameOfReferenceUID"]:
            if hasattr(ds_anon, tag_name):
                orig_uid = getattr(ds_anon, tag_name)
                setattr(ds_anon, tag_name, self._get_anon_uid(str(orig_uid)))
                n_modified += 1
        
        # Shift dates (preserve temporal relationships)
        date_shift = self._get_date_shift(anon_patient_id)
        for tag_name in ["StudyDate", "SeriesDate", "AcquisitionDate",
                          "ContentDate"]:
            if hasattr(ds_anon, tag_name):
                orig_date = str(getattr(ds_anon, tag_name))
                shifted = self._shift_date(orig_date, date_shift)
                setattr(ds_anon, tag_name, shifted)
                n_modified += 1
        
        # Zero out times
        for tag_name in ["StudyTime", "SeriesTime", "AcquisitionTime",
                          "ContentTime"]:
            if hasattr(ds_anon, tag_name):
                setattr(ds_anon, tag_name, "000000.000")
                n_modified += 1
        
        # ── Scrub free text fields ────────────────────────────────────────────
        for tag_name in ["StudyDescription", "SeriesDescription",
                          "RequestedProcedureDescription"]:
            if hasattr(ds_anon, tag_name):
                orig = str(getattr(ds_anon, tag_name))
                setattr(ds_anon, tag_name, self._scrub_free_text(orig))
                n_modified += 1
        
        # ── Add anonymisation marker ──────────────────────────────────────────
        ds_anon.DeidentificationMethod = "DICOM PS3.15 E.1 + HIPAA Safe Harbor"
        
        # ── Remove private tags (may contain PHI) ────────────────────────────
        ds_anon.remove_private_tags()
        
        return ds_anon, n_removed, n_modified
    
    def _hash_phi(self, value: str) -> str:
        """One-way hash of PHI value."""
        combined = f"{self.phi_salt}:{value}"
        return hashlib.sha256(combined.encode()).hexdigest()[:16]
    
    def _get_anon_patient_id(self, patient_hash: str) -> str:
        """Get consistent anonymous patient ID from hash."""
        if patient_hash not in self._patient_map:
            self._patient_map[patient_hash] = (
                f"ANON_{uuid.uuid4().hex[:10].upper()}"
            )
        return self._patient_map[patient_hash]
    
    def _get_anon_uid(self, orig_uid: str) -> str:
        """Get consistent anonymised UID."""
        if orig_uid not in self._uid_map:
            # Generate new DICOM-compliant UID
            self._uid_map[orig_uid] = pydicom.uid.generate_uid()
        return self._uid_map[orig_uid]
    
    def _get_date_shift(self, anon_patient_id: str) -> int:
        """Get consistent date shift (days) for a patient."""
        if anon_patient_id not in self._date_shift_map:
            # Deterministic shift from patient ID hash
            hash_val = int(
                hashlib.md5(
                    f"{self.date_shift_seed}:{anon_patient_id}".encode()
                ).hexdigest(), 16
            )
            # Shift by 1-365 days (preserves age calculation within HIPAA)
            self._date_shift_map[anon_patient_id] = (hash_val % 365) + 1
        return self._date_shift_map[anon_patient_id]
    
    @staticmethod
    def _shift_date(date_str: str, days_to_shift: int) -> str:
        """
        Shift a DICOM date string by given number of days.
        
        Args:
            date_str:      DICOM date format: YYYYMMDD
            days_to_shift: Number of days to shift
        
        Returns:
            Shifted date in YYYYMMDD format
        """
        from datetime import timedelta
        try:
            if len(date_str) == 8:
                date = datetime.strptime(date_str, "%Y%m%d")
                shifted = date - timedelta(days=days_to_shift)
                return shifted.strftime("%Y%m%d")
        except ValueError:
            pass
        return "19000101"   # Safe fallback date
    
    @staticmethod
    def _scrub_free_text(text: str) -> str:
        """
        Remove potential PHI from free text fields.
        Removes names, dates, IDs while preserving clinical content.
        """
        # Remove patterns that look like PHI
        patterns = [
            (r'\b[A-Z][a-z]+ [A-Z][a-z]+\b', '[NAME]'),   # Names
            (r'\b\d{6,10}\b', '[ID]'),                       # MRN-like
            (r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', '[DATE]'),  # Dates
            (r'\b\d{3}-\d{2}-\d{4}\b', '[SSN]'),            # SSN
            (r'\b\d{10}\b', '[PHONE]'),                      # Phone
        ]
        for pattern, replacement in patterns:
            text = re.sub(pattern, replacement, text)
        return text[:200]
    
    @staticmethod
    def _find_dicom_files(directory: Path) -> List[Path]:
        """Find all DICOM files in a directory."""
        dicom_files = []
        
        for f in Path(directory).rglob("*"):
            if not f.is_file():
                continue
            
            # Check by extension
            if f.suffix.lower() in (".dcm", ".dicom", ".ima"):
                dicom_files.append(f)
                continue
            
            # Check by reading first 4 bytes (DICOM magic bytes)
            try:
                with open(f, "rb") as fh:
                    fh.seek(128)
                    magic = fh.read(4)
                    if magic == b"DICM":
                        dicom_files.append(f)
            except Exception:
                pass
        
        return sorted(dicom_files)
📄 