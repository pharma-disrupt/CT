
import sys

required_packages = [
    'torch', 'monai', 'SimpleITK', 'nibabel', 'pydicom', 
    'pyradiomics', 'fastapi', 'yaml'
]

def verify():
    print("--- Pipeline Setup Verification ---")
    missing = []
    for pkg in required_packages:
        try:
            __import__(pkg if pkg != 'yaml' else 'yaml')
            print(f"[OK] {pkg}")
        except ImportError:
            print(f"[FAIL] {pkg} not found")
            missing.append(pkg)
    
    if missing:
        print(f"\nMissing packages: {missing}")
        sys.exit(1)
    else:
        print("\nAll core dependencies are installed correctly.")

if __name__ == "__main__":
    verify()
