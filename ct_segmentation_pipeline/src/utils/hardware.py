"""
GPU and hardware detection utilities for the CT Segmentation Pipeline.
"""

import torch
import subprocess
from typing import Dict, Any, Optional
from pathlib import Path

from ..logging_config import get_logger

logger = get_logger(__name__)


def detect_gpu() -> Dict[str, Any]:
    """
    Detect available GPU hardware and configuration.
    
    Returns:
        Dictionary containing GPU information
    """
    gpu_info = {
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": 0,
        "gpus": [],
        "recommended_device": "cpu",
        "memory_total_gb": 0,
        "memory_allocated_gb": 0,
        "compute_capability": None,
    }
    
    if torch.cuda.is_available():
        gpu_info["gpu_count"] = torch.cuda.device_count()
        gpu_info["recommended_device"] = "cuda"
        
        for i in range(torch.cuda.device_count()):
            gpu_props = torch.cuda.get_device_properties(i)
            gpu_data = {
                "id": i,
                "name": gpu_props.name,
                "memory_total_gb": round(gpu_props.total_memory / (1024**3), 2),
                "memory_allocated_gb": round(
                    torch.cuda.memory_allocated(i) / (1024**3), 2
                ),
                "compute_capability": f"{gpu_props.major}.{gpu_props.minor}",
                "multi_processor_count": gpu_props.multi_processor_count,
            }
            gpu_info["gpus"].append(gpu_data)
            
            if i == 0:
                gpu_info["memory_total_gb"] = gpu_data["memory_total_gb"]
                gpu_info["compute_capability"] = gpu_data["compute_capability"]
        
        logger.info(f"Detected {gpu_info['gpu_count']} GPU(s): {[g['name'] for g in gpu_info['gpus']]}")
    else:
        logger.warning("CUDA not available - running on CPU only")
    
    return gpu_info


def get_optimal_batch_size(
    model_type: str = "unet3d",
    image_size: tuple = (128, 128, 128),
    gpu_memory_gb: Optional[float] = None,
) -> int:
    """
    Estimate optimal batch size based on available GPU memory.
    
    Args:
        model_type: Type of model (unet3d, resnet3d, etc.)
        image_size: Input image dimensions
        gpu_memory_gb: Available GPU memory in GB
    
    Returns:
        Recommended batch size
    """
    if gpu_memory_gb is None:
        gpu_info = detect_gpu()
        gpu_memory_gb = gpu_info.get("memory_total_gb", 0)
    
    # Rough estimates based on model type and image size
    # These are approximate and should be tuned based on actual usage
    base_memory_requirements = {
        "unet3d": 2.0,  # GB for batch_size=1 with 128^3 input
        "resnet3d": 1.5,
        "detection": 3.0,
        "classification": 1.0,
    }
    
    base_req = base_memory_requirements.get(model_type, 2.0)
    
    # Adjust for image size (roughly cubic scaling)
    size_factor = (image_size[0] * image_size[1] * image_size[2]) / (128**3)
    adjusted_req = base_req * size_factor
    
    # Leave 20% headroom for CUDA overhead
    available_memory = gpu_memory_gb * 0.8
    
    batch_size = max(1, int(available_memory / adjusted_req))
    
    logger.info(f"Recommended batch size for {model_type}: {batch_size}")
    return batch_size


def check_cuda_compatibility() -> bool:
    """
    Check if CUDA is properly configured and compatible.
    
    Returns:
        True if CUDA is available and working, False otherwise
    """
    if not torch.cuda.is_available():
        logger.error("CUDA is not available")
        return False
    
    try:
        # Test basic CUDA operation
        test_tensor = torch.zeros(1).cuda()
        test_tensor = test_tensor + 1
        del test_tensor
        torch.cuda.empty_cache()
        logger.info("CUDA compatibility check passed")
        return True
    except Exception as e:
        logger.error(f"CUDA compatibility check failed: {e}")
        return False


def get_system_info() -> Dict[str, Any]:
    """
    Get comprehensive system information.
    
    Returns:
        Dictionary with system specifications
    """
    import platform
    import psutil
    
    system_info = {
        "platform": platform.system(),
        "platform_release": platform.release(),
        "platform_version": platform.version(),
        "architecture": platform.machine(),
        "hostname": platform.node(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "cpu_count": psutil.cpu_count(logical=False),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "memory_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "memory_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
    }
    
    # Add GPU info
    system_info["gpu"] = detect_gpu()
    
    return system_info


def print_system_summary():
    """Print a formatted summary of system capabilities."""
    info = get_system_info()
    
    print("\n" + "="*60)
    print("SYSTEM SUMMARY")
    print("="*60)
    print(f"Platform: {info['platform']} {info['platform_release']}")
    print(f"Python: {info['python_version']}")
    print(f"PyTorch: {info['pytorch_version']}")
    print(f"CUDA: {info['cuda_version']}")
    print(f"cuDNN: {info['cudnn_version']}")
    print(f"CPU: {info['cpu_count']} cores ({info['cpu_count_logical']} logical)")
    print(f"RAM: {info['memory_available_gb']}/{info['memory_total_gb']} GB available")
    
    if info["gpu"]["cuda_available"]:
        print(f"\nGPU: {info['gpu']['gpus'][0]['name']}")
        print(f"GPU Memory: {info['gpu']['memory_total_gb']} GB")
        print(f"Compute Capability: {info['gpu']['compute_capability']}")
    else:
        print("\n⚠️  No GPU detected - running on CPU")
    
    print("="*60 + "\n")


if __name__ == "__main__":
    print_system_summary()
