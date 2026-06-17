
from __future__ import annotations
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from api.routes import upload, process, results
from api.middleware.auth import verify_api_key
from src.utils.logger import get_logger

log = get_logger(__name__)

app = FastAPI(
    title="CT-Analyzer API",
    description="Commercial Grade CT Segmentation & Pathology Detection API",
    version="0.1.0"
)

# CORS for Frontend/Viewer integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routes
app.include_router(upload.router, prefix="/api/v1", tags=["Upload"])
app.include_router(process.router, prefix="/api/v1", tags=["Process"])
app.include_router(results.router, prefix="/api/v1", tags=["Results"])

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "0.1.0", "gpu": "RTX 5070 Ti"}

@app.get("/")
async def root():
    return {"message": "Welcome to CT-Analyzer API. Please refer to /docs for API specification."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
