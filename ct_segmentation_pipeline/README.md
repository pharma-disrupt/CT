# Full Body CT Scan Auto-Segmentation & Pathology Detection Pipeline

## Overview
This project implements a comprehensive pipeline for automatic organ segmentation, anomaly detection, and pathology characterization from full-body CT scans.

## Tech Stack
- **Python**: 3.10+
- **Deep Learning**: PyTorch, MONAI, nnU-Net
- **Medical Imaging**: SimpleITK, nibabel, pydicom, TotalSegmentator
- **Radiomics**: PyRadiomics
- **Backend**: FastAPI, Uvicorn
- **Visualization**: Plotly, VTK, Matplotlib
- **Deployment**: Docker, Docker Compose

## Project Structure
```
ct_segmentation_pipeline/
├── data/                  # Data storage (raw DICOMs, NIfTI, preprocessed)
├── models/                # Trained model checkpoints
├── src/                   # Source code modules
│   ├── preprocessing/     # DICOM loading, conversion, preprocessing
│   ├── segmentation/      # Organ segmentation models
│   ├── detection/         # Anomaly/lesion detection
│   ├── measurement/       # Volume calculation, measurements
│   ├── radiomics/         # Radiomics feature extraction
│   └── reporting/         # Report generation, visualization
├── configs/               # Configuration files
├── notebooks/             # Jupyter notebooks for exploration
├── tests/                 # Unit and integration tests
├── api/                   # FastAPI backend
└── docker/                # Docker configuration files
```

## Quick Start

### Prerequisites
- NVIDIA GPU with CUDA 11.7+ (recommended)
- Docker & Docker Compose (for containerized deployment)
- Conda or pip for environment management

### Installation

#### Option 1: Conda Environment
```bash
conda env create -f environment.yml
conda activate ct_segmentation
```

#### Option 2: Pip
```bash
pip install -r requirements.txt
```

#### Option 3: Docker
```bash
docker-compose up -d
```

### Configuration
Edit `configs/config.yaml` to set:
- Data paths
- Model parameters
- Processing thresholds
- GPU settings

### Running the Pipeline
```python
from src.preprocessing import DICOMLoader
from src.segmentation import SegmentationEngine
from src.detection import AnomalyDetector

# Initialize components
loader = DICOMLoader()
segmenter = SegmentationEngine()
detector = AnomalyDetector()

# Process a scan
scan = loader.load_series("path/to/dicom/folder")
segmentation = segmenter.predict(scan)
findings = detector.detect(scan, segmentation)
```

## Clinical Disclaimer
⚠️ **IMPORTANT**: This system is for research and educational purposes only. 
It is NOT approved for clinical diagnosis or treatment decisions. 
All outputs MUST be reviewed by qualified medical professionals before any clinical use.

## License
[Specify License]

## Citation
[To be added]

## Contact
[Contact Information]
