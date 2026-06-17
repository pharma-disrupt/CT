
from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException
from api.middleware.auth import verify_api_key
from worker.tasks import run_full_pipeline_task
from src.utils.logger import get_logger

log = get_logger(__name__)
router = APIRouter()

@router.post("/process/{scan_id}")
async def start_processing(scan_id: str, api_key: str = Depends(verify_api_key)):
    """
    Trigger the async preprocessing and segmentation pipeline.
    """
    # we use .delay() to send the task to Celery/Redis queue
    task = run_full_pipeline_task.delay(scan_id)
    
    log.info(f"Queued processing for {scan_id} - Task ID: {task.id}")
    return {"scan_id": scan_id, "task_id": task.id, "status": "queued"}
