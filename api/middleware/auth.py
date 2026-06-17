
from __future__ import annotations
from fastapi import HTTPException, Security
from fastapi.security.api_key import APIKeyHeader
from src.utils.logger import get_logger

log = get_logger(__name__)

API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

# In production, this would be checked against a database/vault
VALID_API_KEYS = {"commercial_secret_key_2026", "researcher_access_key"}

async def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key in VALID_API_KEYS:
        return api_key
    
    log.warning(f"Unauthorized access attempt with key: {api_key}")
    raise HTTPException(
        status_code=403, 
        detail="Invalid or missing API Key. Access Denied."
    )
