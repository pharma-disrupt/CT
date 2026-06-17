
# CT-Analyzer: Full Body CT Auto-Segmentation & Pathology Pipeline

## Overview
Medical AI pipeline for automated organ segmentation and lesion detection.
Designed for researchers and oncologists in a commercial clinical context.

## Tech Stack
- **Framework**: PyTorch / MONAI
- **Baseline**: TotalSegmentator (104 structures)
- **API**: FastAPI / Docker
- **Hardware Target**: NVIDIA RTX 5070 Ti

## Quick Start
1. **Environment Setup**:
   ```bash
   conda env create -f environment.yml
   conda activate ct_analyzer
   ```
2. **Verify Installation**:
   ```bash
   python scripts/verify_setup.py
   python scripts/gpu_test.py
   ```

## Project Structure
- `src/`: Core pipeline logic (preprocessing -> segmentation -> detection -> reporting)
- `data/`: Organized storage for raw DICOMs and processed NIfTIs
- `configs/`: Central configuration for HU windows and model params
- `api/`: Backend serving layer
