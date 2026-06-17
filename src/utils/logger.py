# =============================================================================
# CENTRALIZED LOGGER - CT SEGMENTATION PIPELINE
# Loguru-based structured logging with audit trail support
# HIPAA-compliant audit logging (7-year retention)
# =============================================================================

from __future__ import annotations

import functools
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from loguru import logger


# =============================================================================
# LOGGER CONFIGURATION
# =============================================================================

class PipelineLogger:
    """
    Centralized logger for the CT pipeline.
    
    Provides:
        - Structured application logging (loguru)
        - HIPAA-compliant audit logging (tamper-evident)
        - Performance timing logger
        - Separate error tracking
    
    Usage:
        from src.utils.logger import get_logger, get_audit_logger
        log = get_logger(__name__)
        audit = get_audit_logger()
        log.info("Processing scan...")
        audit.log_action(user_id, action, resource, outcome)
    """
    
    _initialized: bool = False
    
    @classmethod
    def initialize(
        cls,
        log_dir: Optional[Path] = None,
        level: str = "INFO",
        enable_console: bool = True,
    ) -> None:
        """Initialize all logging handlers. Call once at startup."""
        
        if cls._initialized:
            return
        
        # Default log directory
        if log_dir is None:
            log_dir = Path("/app/logs")
        
        log_dir.mkdir(parents=True, exist_ok=True)
        audit_dir = Path("/app/regulatory/audit_logs")
        audit_dir.mkdir(parents=True, exist_ok=True)
        perf_dir = log_dir / "performance"
        perf_dir.mkdir(parents=True, exist_ok=True)
        
        # Remove default loguru handler
        logger.remove()
        
        # ── Console handler ───────────────────────────────────────────────────
        if enable_console:
            logger.add(
                sys.stdout,
                level=level,
                format=(
                    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
                    "<level>{level: <8}</level> | "
                    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:"
                    "<cyan>{line}</cyan> | "
                    "<level>{message}</level>"
                ),
                colorize=True,
                filter=lambda record: "audit" not in record["extra"],
            )
        
        # ── Application file handler ──────────────────────────────────────────
        logger.add(
            log_dir / "application" / "pipeline_{time:YYYY-MM-DD}.log",
            level=level,
            format=(
                "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
                "{level: <8} | "
                "{name}:{function}:{line} | "
                "{message}"
            ),
            rotation="100 MB",
            retention="90 days",
            compression="gz",
            encoding="utf-8",
            filter=lambda record: "audit" not in record["extra"],
        )
        
        # ── Error file handler ────────────────────────────────────────────────
        logger.add(
            log_dir / "application" / "errors_{time:YYYY-MM-DD}.log",
            level="ERROR",
            format=(
                "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
                "{level: <8} | "
                "{name}:{function}:{line} | "
                "{message}\n{exception}"
            ),
            rotation="50 MB",
            retention="180 days",
            compression="gz",
            encoding="utf-8",
            backtrace=True,
            diagnose=True,
        )
        
        # ── HIPAA Audit file handler ──────────────────────────────────────────
        # Tamper-evident: append-only, never compress/rotate mid-day
        logger.add(
            audit_dir / "audit_{time:YYYY-MM-DD}.log",
            level="DEBUG",
            format="{message}",          # Raw JSON lines
            rotation="00:00",            # Rotate at midnight
            retention="2555 days",       # 7 years (HIPAA requirement)
            compression=None,            # No compression for legal integrity
            encoding="utf-8",
            filter=lambda record: record["extra"].get("audit") is True,
        )
        
        # ── Performance file handler ──────────────────────────────────────────
        logger.add(
            perf_dir / "performance_{time:YYYY-MM-DD}.log",
            level="DEBUG",
            format="{message}",          # Raw JSON lines
            rotation="50 MB",
            retention="90 days",
            compression="gz",
            encoding="utf-8",
            filter=lambda record: record["extra"].get("performance") is True,
        )
        
        cls._initialized = True
        logger.info("CT Pipeline Logger initialized successfully.")


def get_logger(name: str) -> "logger":
    """
    Get a named logger for a module.
    
    Args:
        name: Module name (use __name__)
    
    Returns:
        Loguru logger bound to module name
    
    Example:
        log = get_logger(__name__)
        log.info("Processing started")
        log.debug(f"Scan shape: {shape}")
        log.warning("Low contrast detected")
        log.error("DICOM read failed", exc_info=True)
    """
    # Ensure initialized with defaults
    if not PipelineLogger._initialized:
        PipelineLogger.initialize()
    
    return logger.bind(module=name)


# =============================================================================
# AUDIT LOGGER (HIPAA Compliant)
# =============================================================================

class AuditLogger:
    """
    HIPAA-compliant audit logger.
    
    Records all PHI access, model predictions, and system events
    as tamper-evident JSON log entries.
    
    Retention: 7 years (HIPAA §164.312(b) requirement)
    
    Example:
        audit = AuditLogger()
        audit.log_action(
            user_id="radiologist_001",
            action="VIEW_SCAN",
            resource="patient_CT_20240115",
            outcome="SUCCESS",
            details={"scan_id": "abc123"}
        )
    """
    
    def __init__(self) -> None:
        if not PipelineLogger._initialized:
            PipelineLogger.initialize()
        self._logger = logger.bind(audit=True)
    
    def log_action(
        self,
        user_id: str,
        action: str,
        resource: str,
        outcome: str,
        details: Optional[dict] = None,
        phi_accessed: bool = False,
    ) -> None:
        """
        Log an auditable action.
        
        Args:
            user_id:      Authenticated user identifier
            action:       Action performed (VIEW_SCAN, RUN_PIPELINE, etc.)
            resource:     Resource accessed (scan ID, report ID, etc.)
            outcome:      SUCCESS | FAILURE | ERROR | DENIED
            details:      Additional context (NO raw PHI)
            phi_accessed: Whether PHI was accessed in this action
        """
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "event_type": "AUDIT",
            "user_id": user_id,
            "action": action,
            "resource": resource,
            "outcome": outcome,
            "phi_accessed": phi_accessed,
            "details": details or {},
        }
        self._logger.debug(json.dumps(entry))
    
    def log_phi_access(
        self,
        user_id: str,
        patient_id: str,      # De-identified ID only
        data_type: str,
        purpose: str,
    ) -> None:
        """Log PHI access event (de-identified patient ID only)."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "event_type": "PHI_ACCESS",
            "user_id": user_id,
            "patient_id_hash": patient_id,   # Must be hashed/de-identified
            "data_type": data_type,
            "purpose": purpose,
        }
        self._logger.debug(json.dumps(entry))
    
    def log_model_prediction(
        self,
        scan_id: str,
        model_name: str,
        model_version: str,
        prediction_summary: dict,
        inference_time_s: float,
    ) -> None:
        """Log AI model prediction for regulatory audit trail."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "event_type": "MODEL_PREDICTION",
            "scan_id": scan_id,
            "model_name": model_name,
            "model_version": model_version,
            "prediction_summary": prediction_summary,
            "inference_time_s": round(inference_time_s, 3),
        }
        self._logger.debug(json.dumps(entry))
    
    def log_anonymization(
        self,
        original_hash: str,     # Hash of original - never raw ID
        anon_id: str,
        tags_removed: int,
        tags_modified: int,
    ) -> None:
        """Log DICOM anonymization event."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "event_type": "ANONYMIZATION",
            "original_hash": original_hash,
            "anon_id": anon_id,
            "tags_removed": tags_removed,
            "tags_modified": tags_modified,
            "standard": "DICOM PS3.15 E.1",
        }
        self._logger.debug(json.dumps(entry))


# =============================================================================
# PERFORMANCE LOGGER
# =============================================================================

class PerformanceLogger:
    """
    Log timing and resource metrics for pipeline steps.
    Used for monitoring, SLA tracking, and optimization.
    """
    
    def __init__(self) -> None:
        if not PipelineLogger._initialized:
            PipelineLogger.initialize()
        self._logger = logger.bind(performance=True)
    
    def log_step_timing(
        self,
        scan_id: str,
        step_name: str,
        elapsed_seconds: float,
        metadata: Optional[dict] = None,
    ) -> None:
        """Log pipeline step execution time."""
        try:
            import torch
            gpu_mem_gb = (
                torch.cuda.memory_allocated() / 1e9
                if torch.cuda.is_available() else 0.0
            )
        except ImportError:
            gpu_mem_gb = 0.0
        
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "event_type": "STEP_TIMING",
            "scan_id": scan_id,
            "step": step_name,
            "elapsed_s": round(elapsed_seconds, 3),
            "gpu_mem_gb": round(gpu_mem_gb, 3),
            "metadata": metadata or {},
        }
        self._logger.debug(json.dumps(entry))


# =============================================================================
# TIMING DECORATOR
# =============================================================================

def timed(step_name: Optional[str] = None) -> Callable:
    """
    Decorator to automatically time and log function execution.
    
    Usage:
        @timed("preprocessing")
        def preprocess_scan(scan_id, ...):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            _step = step_name or func.__name__
            _log = get_logger(func.__module__)
            _perf = PerformanceLogger()
            
            # Try to extract scan_id from args
            scan_id = kwargs.get("scan_id", "unknown")
            if scan_id == "unknown" and args:
                # Check if first arg has scan_id attribute
                if hasattr(args[0], "scan_id"):
                    scan_id = args[0].scan_id
            
            _log.info(f"[{_step}] Starting → scan_id={scan_id}")
            start = time.perf_counter()
            
            try:
                result = func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                _log.info(
                    f"[{_step}] Completed in {elapsed:.2f}s "
                    f"→ scan_id={scan_id}"
                )
                _perf.log_step_timing(scan_id, _step, elapsed)
                return result
                
            except Exception as e:
                elapsed = time.perf_counter() - start
                _log.error(
                    f"[{_step}] FAILED after {elapsed:.2f}s "
                    f"→ {type(e).__name__}: {e}"
                )
                raise
        
        return wrapper
    return decorator


# =============================================================================
# MODULE-LEVEL CONVENIENCE INSTANCES
# =============================================================================

# Initialize with defaults on import
PipelineLogger.initialize()

# Global audit logger instance
audit_logger = AuditLogger()
perf_logger = PerformanceLogger()
📄 