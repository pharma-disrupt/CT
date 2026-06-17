
from __future__ import annotations
from typing import List
from src.reporting.report_generator import ReportData
from src.utils.logger import get_logger

log = get_logger(__name__)

class AlertSystem:
    """
    High-priority alert system for critical clinical findings.
    """
    def process_alerts(self, data: ReportData):
        if not data.critical_alerts:
            return
            
        log.warning(f"!!! CRITICAL ALERT for Scan {data.scan_id} !!!")
        for alert in data.critical_alerts:
            log.warning(f"ALERT: {alert}")
        
        # In production, this would trigger a webhook to a hospital notification system (SMS/Email)
        self._trigger_external_notification(data.critical_alerts)

    def _trigger_external_notification(self, alerts: List[str]):
        log.info("Sending critical alerts to Clinical Review Queue...")
