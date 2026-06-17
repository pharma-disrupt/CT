"""Main entry point for the CT Segmentation Pipeline."""

import argparse
from pathlib import Path

from .logging_config import setup_logging, get_logger
from .utils.hardware import print_system_summary, detect_gpu


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Full Body CT Scan Auto-Segmentation & Pathology Detection Pipeline"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/config.yaml",
        help="Path to configuration file (default: ./configs/config.yaml)",
    )
    
    parser.add_argument(
        "--input",
        type=str,
        required=False,
        help="Path to input DICOM directory or NIfTI file",
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="./data/outputs",
        help="Output directory for results (default: ./data/outputs)",
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["segmentation", "detection", "full"],
        default="full",
        help="Processing mode (default: full)",
    )
    
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="GPU device ID (default: auto-detect)",
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    
    parser.add_argument(
        "--verify-setup",
        action="store_true",
        help="Run setup verification and exit",
    )
    
    parser.add_argument(
        "--test-gpu",
        action="store_true",
        help="Run GPU tests and exit",
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logging(log_level=log_level)
    
    logger.info("="*60)
    logger.info("CT SEGMENTATION PIPELINE")
    logger.info("="*60)
    
    # Handle special modes
    if args.verify_setup:
        from ..tests.verify_setup import run_verification
        success = run_verification()
        return 0 if success else 1
    
    if args.test_gpu:
        from ..tests.test_gpu import run_all_tests
        success = run_all_tests()
        return 0 if success else 1
    
    # Print system summary
    print_system_summary()
    
    # Check GPU
    gpu_info = detect_gpu()
    if not gpu_info["cuda_available"]:
        logger.warning("Running on CPU - performance will be limited")
    
    # Load configuration
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Configuration file not found: {config_path}")
        return 1
    
    logger.info(f"Loading configuration from: {config_path}")
    
    # TODO: Load config and initialize pipeline components
    # This will be implemented in subsequent steps
    
    logger.info("Pipeline initialized successfully")
    logger.info("Note: Full pipeline implementation is in progress")
    logger.info("Proceeding to Step 2: DICOM Data Ingestion & Preprocessing")
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
