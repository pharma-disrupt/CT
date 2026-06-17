
from __future__ import annotations
from fastapi import APIRouter, UploadFile, File, Depends
from api.middleware.auth import verify_api_key
import uuid
from pathlib import Path
from src.utils.logger import get_logger

log = get_logger(__name__)
router = APIRouter()

UPLOAD_DIR = Path("/app/data/raw_dicoms")

@router.post("/upload")
async def upload_dicom_zip(file: UploadFile = File(...), api_key: str = Depends(verify_api_key)):
    """
    Upload a ZIP file containing a DICOM series.
    """
    scan_id = f"scan_{uuid.uuid4().hex[:12]}"
    scan_path = UPLOAD_DIR / scan_id
    scan_path.mkdir(parents=True, exist_ok=True)
    
    file_path = scan_path / file.filename
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())
        
    log.info(f"Received upload for {scan_id} - saved to {file_path}")
    return {"scan_id": scan_id, "status": "uploaded", "message": "DICOM series received."}
