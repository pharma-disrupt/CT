# =============================================================================
# FORMAT CONVERTER - CT SEGMENTATION PIPELINE
# DICOM → NIfTI conversion with full metadata preservation
# Handles multi-phase, gantry tilt, non-standard orientations
# =============================================================================

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import SimpleITK as sitk
import nibabel as nib

from src.preprocessing.data_classes import CTScan, OrientationCode
from src.utils.logger import get_logger, timed

log = get_logger(__name__)


# =============================================================================
# NIFTI CONVERTER
# =============================================================================

class NIfTIConverter:
    """
    Converts loaded CT volumes to NIfTI format with full spatial metadata.
    
    Handles:
        - Correct affine matrix construction from DICOM geometry
        - Voxel spacing preservation
        - Orientation encoding (qform/sform)
        - Gantry tilt preservation in NIfTI header
        - Compression (.nii.gz)
    
    Usage:
        converter = NIfTIConverter()
        nifti_path = converter.convert(scan, output_dir)
    """
    
    def __init__(self, compress: bool = True) -> None:
        """
        Args:
            compress: Save as .nii.gz (recommended) or .nii
        """
        self.compress = compress
        self._ext = ".nii.gz" if compress else ".nii"
    
    @timed("nifti_conversion")
    def convert(
        self,
        scan: CTScan,
        output_dir: Path,
        filename_prefix: Optional[str] = None,
    ) -> Path:
        """
        Convert a CTScan volume to NIfTI format.
        
        Args:
            scan:             CTScan with volume_hu loaded
            output_dir:       Output directory
            filename_prefix:  Custom filename prefix (default: scan_id)
        
        Returns:
            Path to saved NIfTI file
        
        Raises:
            ValueError: If scan has no volume data loaded
        """
        if scan.volume_hu is None:
            raise ValueError(
                f"scan.volume_hu is None for scan_id={scan.scan_id}. "
                "Load DICOM before converting."
            )
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        prefix = filename_prefix or scan.scan_id
        output_path = output_dir / f"{prefix}{self._ext}"
        
        log.info(
            f"Converting to NIfTI: {scan.scan_id} → {output_path.name}"
        )
        
        # ── Build NIfTI affine matrix ─────────────────────────────────────────
        affine = self._build_affine(
            spacing=scan.spacing_mm,
            origin=scan.origin_mm,
            direction=scan.direction,
        )
        
        # ── Create NIfTI image ────────────────────────────────────────────────
        # nibabel expects [X, Y, Z] — transpose from numpy [Z, Y, X]
        volume_xyz = np.transpose(scan.volume_hu, (2, 1, 0))
        
        nifti_img = nib.Nifti1Image(
            volume_xyz.astype(np.float32),
            affine=affine,
        )
        
        # ── Set NIfTI header metadata ─────────────────────────────────────────
        header = nifti_img.header
        
        # Voxel dimensions (mm)
        header.set_zooms((
            float(scan.spacing_mm[2]),   # dx (X-axis)
            float(scan.spacing_mm[1]),   # dy (Y-axis)
            float(scan.spacing_mm[0]),   # dz (Z-axis)
        ))
        
        # Data type
        header.set_data_dtype(np.float32)
        
        # Description (non-PHI metadata)
        acq = scan.acquisition_metadata
        if acq:
            desc = (
                f"CT | {acq.manufacturer or 'Unknown'} | "
                f"{acq.slice_thickness_mm or '?'}mm | "
                f"Pipeline v{scan.pipeline_version}"
            )
            header["descrip"] = desc[:79].encode("ascii", errors="replace")
        
        # Intent code: 0 = NIFTI_INTENT_NONE (raw image)
        header["intent_code"] = 0
        
        # Units: mm + seconds
        header.set_xyzt_units(xyz=2, t=8)   # 2=mm, 8=sec
        
        # QForm and SForm codes (both = 1 = scanner coordinates)
        header["qform_code"] = 1
        header["sform_code"] = 1
        header.set_qform(affine)
        header.set_sform(affine)
        
        # ── Save ──────────────────────────────────────────────────────────────
        nib.save(nifti_img, str(output_path))
        
        # ── Save companion JSON sidecar ───────────────────────────────────────
        sidecar_path = output_dir / f"{prefix}.json"
        self._save_json_sidecar(scan, sidecar_path)
        
        file_size_mb = output_path.stat().st_size / 1e6
        log.info(
            f"NIfTI saved: {output_path.name} "
            f"({file_size_mb:.1f} MB) "
            f"shape={volume_xyz.shape}"
        )
        
        scan.nifti_path = output_path
        scan.log_step("CONVERT", f"Saved NIfTI: {output_path.name}")
        
        return output_path
    
    def convert_from_sitk(
        self,
        sitk_image: sitk.Image,
        output_path: Path,
        scan_id: str = "unknown",
    ) -> Path:
        """
        Direct SimpleITK Image → NIfTI conversion.
        Alternative entry point for when you have a sitk.Image directly.
        """
        output_path = Path(output_path)
        
        # Use SimpleITK writer (handles all spacing/direction)
        writer = sitk.ImageFileWriter()
        writer.SetFileName(str(output_path))
        writer.Execute(sitk_image)
        
        log.info(f"Saved NIfTI via SimpleITK: {output_path}")
        return output_path
    
    @staticmethod
    def _build_affine(
        spacing: Tuple[float, float, float],
        origin: Tuple[float, float, float],
        direction: Optional[np.ndarray],
    ) -> np.ndarray:
        """
        Build 4×4 NIfTI affine matrix from DICOM geometry.
        
        The affine maps voxel indices (i,j,k) to mm coordinates (x,y,z):
            [x]   [R * diag(spacing)] [origin]   [i]
            [y] = [                 ] [      ] × [j]
            [z]   [     zeros       ] [  1   ]   [k]
            [1]                                   [1]
        
        DICOM to NIfTI coordinate system conversion:
            DICOM: LPS (Left-Posterior-Superior)
            NIfTI: RAS (Right-Anterior-Superior)
            Conversion: flip X and Y axes
        """
        dz, dy, dx = spacing
        ox, oy, oz = origin
        
        if direction is not None and direction.shape == (3, 3):
            # Use direction cosines from DICOM
            R = direction.copy()
        else:
            # Identity (standard axial)
            R = np.eye(3)
        
        # Build affine with voxel spacing
        affine = np.eye(4)
        affine[:3, :3] = R * np.array([dx, dy, dz])
        affine[:3, 3] = [ox, oy, oz]
        
        # Convert LPS (DICOM) → RAS (NIfTI)
        # Negate X and Y
        lps_to_ras = np.diag([-1, -1, 1, 1])
        affine = lps_to_ras @ affine
        
        return affine
    
    @staticmethod
    def _save_json_sidecar(scan: CTScan, path: Path) -> None:
        """
        Save BIDS-compatible JSON sidecar with acquisition metadata.
        No PHI included.
        """
        metadata = {}
        
        acq = scan.acquisition_metadata
        if acq:
            metadata.update({
                "Manufacturer": acq.manufacturer,
                "ManufacturersModelName": acq.manufacturer_model,
                "SliceThickness": acq.slice_thickness_mm,
                "PixelSpacing": list(acq.pixel_spacing_mm),
                "SpacingBetweenSlices": acq.slice_spacing_mm,
                "KVP": acq.kvp,
                "Exposure": acq.mas,
                "ConvolutionKernel": acq.reconstruction_kernel,
                "ContrastBolusAgent": acq.contrast_agent,
                "GantryDetectorTilt": acq.gantry_tilt_degrees,
                "CTDIvol": acq.ctdivol,
                "DLP": acq.dlp,
                "SeriesDescription": acq.series_description,
            })
        
        metadata.update({
            "ScanID": scan.scan_id,
            "ContrastPhase": scan.contrast_phase.value,
            "PipelineVersion": scan.pipeline_version,
            "VoxelSpacing_ZYX": list(scan.spacing_mm),
            "VolumeShape_ZYX": list(scan.volume_shape) if scan.volume_shape else None,
        })
        
        # Remove None values
        metadata = {k: v for k, v in metadata.items() if v is not None}
        
        with open(path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)


# =============================================================================
# DICOM-RT STRUCTURE CONVERTER
# =============================================================================

class DICOMRTConverter:
    """
    Convert DICOM-RT Structure Sets to NIfTI binary masks.
    
    Handles radiotherapy structure sets (RT-STRUCT) which contain
    contour data from radiation planning systems.
    
    Usage:
        converter = DICOMRTConverter()
        masks = converter.convert_rtstruct(
            rtstruct_path=Path("RS.1.2.3.4.dcm"),
            reference_nifti=Path("ct_volume.nii.gz"),
            output_dir=Path("/data/masks/")
        )
    """
    
    def convert_rtstruct(
        self,
        rtstruct_path: Path,
        reference_nifti: Path,
        output_dir: Path,
        structure_names: Optional[list] = None,
    ) -> Dict[str, Path]:
        """
        Convert RT-STRUCT contours to NIfTI binary masks.
        
        Args:
            rtstruct_path:    Path to DICOM RT-STRUCT file
            reference_nifti:  Reference CT NIfTI for spatial alignment
            output_dir:       Output directory for masks
            structure_names:  List of structure names to convert (all if None)
        
        Returns:
            Dict mapping structure_name → NIfTI mask path
        """
        try:
            import rt_utils
        except ImportError:
            raise ImportError(
                "rt-utils required for DICOM-RT support. "
                "Install: pip install rt-utils"
            )
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        log.info(f"Converting RT-STRUCT: {rtstruct_path}")
        
        # Load RT-STRUCT
        rtstruct = rt_utils.RTStruct(
            dicom_series_path=str(reference_nifti.parent),
            ds=pydicom.dcmread(str(rtstruct_path)),
        )
        
        # Load reference image for geometry
        ref_img = nib.load(str(reference_nifti))
        ref_shape = ref_img.shape
        
        saved_masks = {}
        structure_list = rtstruct.get_roi_names()
        
        if structure_names:
            structure_list = [
                s for s in structure_list 
                if any(name.lower() in s.lower() for name in structure_names)
            ]
        
        for struct_name in structure_list:
            try:
                mask_3d = rtstruct.get_roi_mask_by_name(struct_name)
                
                if mask_3d is None or not mask_3d.any():
                    log.debug(f"Empty mask for structure: {struct_name}")
                    continue
                
                # Ensure same shape as reference
                mask_img = nib.Nifti1Image(
                    mask_3d.astype(np.uint8),
                    affine=ref_img.affine,
                )
                
                # Safe filename
                safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", struct_name)
                mask_path = output_dir / f"{safe_name}.nii.gz"
                nib.save(mask_img, str(mask_path))
                
                saved_masks[struct_name] = mask_path
                log.debug(f"Saved RT mask: {struct_name} → {mask_path.name}")
                
            except Exception as e:
                log.warning(f"Failed to convert structure '{struct_name}': {e}")
        
        log.info(f"Converted {len(saved_masks)} RT structures")
        return saved_masks
📄 