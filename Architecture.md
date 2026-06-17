# 🏗️ System Architecture: CT-Analyzer
**Full Body CT Auto-Segmentation & Pathology Detection Pipeline**

## 1. Executive Overview
CT-Analyzer is a commercial-grade medical AI pipeline designed for the automated segmentation of 104 anatomical structures and the detection/characterization of pathological lesions. The system transforms raw DICOM data into clinically actionable reports, adhering to HIPAA, FDA, and CE-MDR regulatory frameworks.

## 2. High-Level Data Journey
The pipeline follows a linear, stage-gated architecture where each step depends on the successful validation of the previous one:

`Raw DICOM` $ightarrow$ `Anonymization` $ightarrow$ `NIfTI Conversion` $ightarrow$ `Preprocessing (Resample/Norm)` $ightarrow$ `Segmentation` $ightarrow$ `Anomaly Detection` $ightarrow$ `Classification` $ightarrow$ `Quantification` $ightarrow$ `Radiomics` $ightarrow$ `Clinical Report`

---

## 3. Detailed Component Architecture

### A. Data Ingestion & Preprocessing (`src/preprocessing`)
*   **DICOM Loader**: Handles multi-series ingestion and metadata extraction.
*   **HIPAA Anonymizer**: Implements DICOM PS3.15 E.1 standards. Uses one-way SHA-256 hashing with salt for patient IDs and date-shifting for temporal preservation.
*   **Preprocessor**: 
    *   **Isotropic Resampling**: B-spline interpolation to $1.5	ext{mm}^3$.
    *   **HU Windowing**: Phase-aware clipping (Bone, Lung, Soft Tissue).
    *   **Body Masking**: Automated removal of CT tables/background.

### B. Segmentation Engine (`src/segmentation`)
*   **Hybrid Approach**:
    *   **Baseline**: `TotalSegmentator` providing 104 anatomical masks.
    *   **Refinement**: 3D Attention U-Net for high-priority organs.
*   **Inference**: Sliding window inference (patches of $128^3$) to ensure VRAM stability on the NVIDIA RTX 5070 Ti.

### C. Pathology Detection (`src/detection`)
*   **Multi-Stage Cascade**:
    1.  **HU-Flagging**: Identifies voxels deviating from organ-specific norms.
    2.  **3D-CNN**: Confirms lesions using a 3D ROI-based classifier.
    3.  **Specialists**: Organ-specific logic (e.g., Lung-RADS for nodules, LI-RADS for liver).
*   **FP Reduction**: Morphological filtering to remove imaging artifacts.

### D. Characterization & Analysis (`src/classification` & `src/measurement`)
*   **Tumour Analysis**: 3D ResNet-50 for classification + Morphology extractor for Sphericity and Texture.
*   **Clinical Staging**: Automated TNM staging helper based on tumour diameter and nodal involvement.
*   **Quantification**: RECIST 1.1 compliant longest-diameter measurement and precision volumetry.

### E. Radiomics & Insights (`src/radiomics`)
*   **Feature Extraction**: IBSI-standard extraction of first-order, shape, and texture (GLCM/GLRLM) features.
*   **Explainability**: Translation of abstract radiomic vectors into clinical descriptions.

---

## 4. Deployment & Infrastructure

### A. Technology Stack
*   **Language**: Python 3.10+
*   **ML Framework**: PyTorch $ightarrow$ MONAI
*   **GPU Accelerator**: NVIDIA RTX 5070 Ti (Ada Lovelace)
*   **API Gateway**: FastAPI
*   **Async Orchestration**: Celery + Redis
*   **Containerization**: Docker + NVIDIA Container Toolkit

### B. Deployment Topology
```mermaid
graph LR
    Client[Client/PACS] -- Upload DICOM --> API[FastAPI Gateway]
    API -- Enqueue Task --> Redis[(Redis Queue)]
    Redis -- Pick Task --> Worker[GPU Worker]
    Worker -- Execute --> Pipeline[Preprocessing -> Seg -> Det -> Report]
    Pipeline -- Save --> Storage[(NIfTI/PDF Storage)]
    Worker -- Update Status --> API
    API -- Return Result --> Client
```

---

## 5. Compliance & Regulatory Design

| Requirement | Implementation Strategy |
| :--- | :--- |
| **HIPAA / GDPR** | Mandatory anonymization layer; No PHI in plain text; Hashed IDs. |
| **Audit Trail** | Tamper-evident JSON logs for every PHI access and model prediction. |
| **Transparency** | AI Disclaimer hard-coded in all PDF reports;Confidence maps for masks. |
| **Reproducibility** | Pinned dependencies in `environment.yml`; Dockerized environment. |
| **Validation** | Dice/IoU benchmarks against IRB-approved ground truth datasets. |
