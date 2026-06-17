
from __future__ import annotations
from celery import Celery
from worker.pipeline_orchestrator import PipelineOrchestrator
from src.utils.logger import get_logger

log = get_logger(__name__)

# Setup Celery with Redis broker
celery_app = Celery(
    "ct_analyzer_worker",
    broker="redis://redis:6379/0",
    backend="redis://redis:6379/0"
)

@celery_app.task(name="run_full_pipeline_task", bind=True, max_retries=3)
def run_full_pipeline_task(self, scan_id: str):
    """
    The overarching Celery task that runs the entire pipeline.
    """
    log.info(f"Worker starting pipeline for scan {scan_id}")
    
    try:
        orchestrator = PipelineOrchestrator()
        result = orchestrator.execute_all(scan_id)
        return {"status": "success", "scan_id": scan_id, "result": result}
    except Exception as e:
        log.error(f"Pipeline failed for {scan_id}: {e}")
        self.retry(exc=e, countdown=60)
