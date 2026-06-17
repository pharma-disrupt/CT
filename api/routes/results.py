
from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException
from api.middleware.auth import verify_api_key
from pathlib import Path
from src.utils.logger import get_logger

log = get_logger(__name__)
router = APIRouter()

RESULTS_DIR = Path("/app/data/outputs")

@router.get("/results/{scan_id}")
async def get_results(scan_id: str, api_key: str = Depends(verify_api_key)):
    """
    Retrieve results and report links for a scan.
    """
    scan_output = RESULTS_DIR / scan_id
    if not scan_output.exists():
        raise HTTPException(status_code=404, detail="Results not found or still processing")
        
    # In a real app, we'd read a JSON summary file here
    return {
        "scan_id": scan_id,
        "status": "completed",
        "reports": f"/download/{scan_id}/report.pdf",
        "masks": f"/download/{scan_id}/mask.nii.gz"
    }
