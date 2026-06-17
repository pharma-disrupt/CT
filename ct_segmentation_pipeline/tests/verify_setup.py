"""Setup verification script for the CT Segmentation Pipeline."""

import sys
from pathlib import Path


def check_python_version():
    """Verify Python version is 3.10+"""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print("❌ ERROR: Python 3.10+ is required")
        return False
    print("✓ Python version OK")
    return True


def check_required_packages():
    """Check if required packages are installed."""
    required_packages = [
        "torch",
        "monai",
        "nibabel",
        "SimpleITK",
        "pydicom",
        "numpy",
        "scipy",
        "pyyaml",
        "loguru",
    ]
    
    optional_packages = [
        ("TotalSegmentator", "totalsegmentator"),
        ("nnunetv2", "nnunetv2"),
        ("pyradiomics", "radiomics"),
        ("plotly", "plotly"),
        ("vtk", "vtk"),
        ("fastapi", "fastapi"),
        ("celery", "celery"),
    ]
    
    missing = []
    print("\nChecking required packages...")
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ❌ {package}")
            missing.append(package)
    
    print("\nChecking optional packages...")
    for display_name, import_name in optional_packages:
        try:
            __import__(import_name)
            print(f"  ✓ {display_name}")
        except ImportError:
            print(f"  ⚠ {display_name} (optional)")
    
    if missing:
        print(f"\n❌ Missing required packages: {missing}")
        print("   Install with: pip install -r requirements.txt")
        return False
    
    print("\n✓ All required packages installed")
    return True


def check_gpu_availability():
    """Check GPU availability."""
    print("\nChecking GPU availability...")
    try:
        import torch
        
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  ✓ CUDA available")
            print(f"  ✓ GPU count: {gpu_count}")
            print(f"  ✓ GPU 0: {gpu_name}")
            
            # Test basic CUDA operation
            test_tensor = torch.zeros(1).cuda()
            test_tensor = test_tensor + 1
            del test_tensor
            torch.cuda.empty_cache()
            print("  ✓ CUDA test passed")
            return True
        else:
            print("  ⚠ CUDA not available - running on CPU only")
            print("     GPU acceleration recommended for production use")
            return True  # Not a fatal error
    except Exception as e:
        print(f"  ❌ GPU check failed: {e}")
        return False


def check_directory_structure():
    """Verify project directory structure exists."""
    print("\nChecking directory structure...")
    
    base_dir = Path(__file__).parent.parent
    required_dirs = [
        "data/raw_dicoms",
        "data/nifti_converted",
        "data/preprocessed",
        "data/outputs",
        "models/segmentation",
        "models/detection",
        "models/classification",
        "src/preprocessing",
        "src/segmentation",
        "src/detection",
        "src/measurement",
        "src/radiomics",
        "src/reporting",
        "configs",
        "notebooks",
        "tests",
        "api",
        "docker",
    ]
    
    missing_dirs = []
    for dir_path in required_dirs:
        full_path = base_dir / dir_path
        if full_path.exists():
            print(f"  ✓ {dir_path}")
        else:
            print(f"  ❌ {dir_path}")
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"\n❌ Missing directories: {missing_dirs}")
        return False
    
    print("\n✓ Directory structure OK")
    return True


def check_config_files():
    """Verify configuration files exist."""
    print("\nChecking configuration files...")
    
    base_dir = Path(__file__).parent.parent
    required_files = [
        "configs/config.yaml",
        ".env.template",
        "requirements.txt",
        "environment.yml",
    ]
    
    missing_files = []
    for file_path in required_files:
        full_path = base_dir / file_path
        if full_path.exists():
            print(f"  ✓ {file_path}")
        else:
            print(f"  ❌ {file_path}")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n❌ Missing files: {missing_files}")
        return False
    
    print("\n✓ Configuration files OK")
    return True


def run_verification():
    """Run all verification checks."""
    print("="*60)
    print("CT SEGMENTATION PIPELINE - SETUP VERIFICATION")
    print("="*60)
    
    checks = [
        ("Python Version", check_python_version),
        ("Required Packages", check_required_packages),
        ("GPU Availability", check_gpu_availability),
        ("Directory Structure", check_directory_structure),
        ("Configuration Files", check_config_files),
    ]
    
    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ {name} check failed with exception: {e}")
            results.append((name, False))
    
    print("\n" + "="*60)
    print("VERIFICATION SUMMARY")
    print("="*60)
    
    all_passed = True
    for name, result in results:
        status = "✓ PASS" if result else "❌ FAIL"
        print(f"{status}: {name}")
        if not result:
            all_passed = False
    
    print("="*60)
    
    if all_passed:
        print("\n✅ ALL CHECKS PASSED - Setup is complete!")
        print("\nNext steps:")
        print("1. Copy .env.template to .env and configure your settings")
        print("2. Download pre-trained models (see documentation)")
        print("3. Add DICOM data to data/raw_dicoms/")
        print("4. Run: python src/main.py --help")
        return True
    else:
        print("\n❌ SOME CHECKS FAILED - Please address the issues above")
        return False


if __name__ == "__main__":
    success = run_verification()
    sys.exit(0 if success else 1)
