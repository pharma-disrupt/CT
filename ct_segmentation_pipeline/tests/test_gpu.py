"""GPU test script to verify CUDA availability and performance."""

import torch
import time
from typing import Dict, Any


def test_cuda_basic():
    """Test basic CUDA functionality."""
    print("\n" + "="*60)
    print("BASIC CUDA TEST")
    print("="*60)
    
    if not torch.cuda.is_available():
        print("❌ CUDA is not available")
        print("   Please ensure NVIDIA drivers and CUDA toolkit are installed")
        return False
    
    print(f"✓ CUDA version: {torch.version.cuda}")
    print(f"✓ cuDNN version: {torch.backends.cudnn.version()}")
    print(f"✓ GPU count: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(i)
        print(f"  - Memory: {props.total_memory / 1024**3:.2f} GB")
        print(f"  - Compute Capability: {props.major}.{props.minor}")
        print(f"  - Multiprocessors: {props.multi_processor_count}")
    
    # Basic tensor operation test
    print("\nRunning basic tensor operations...")
    try:
        a = torch.randn(1000, 1000).cuda()
        b = torch.randn(1000, 1000).cuda()
        c = torch.matmul(a, b)
        result = c.sum().item()
        print(f"✓ Matrix multiplication test passed (result: {result:.4f})")
        del a, b, c
        torch.cuda.empty_cache()
        return True
    except Exception as e:
        print(f"❌ Tensor operation failed: {e}")
        return False


def test_cuda_performance():
    """Test CUDA performance with realistic workload."""
    print("\n" + "="*60)
    print("CUDA PERFORMANCE TEST")
    print("="*60)
    
    if not torch.cuda.is_available():
        print("⚠ Skipping performance test - CUDA not available")
        return None
    
    device = torch.device("cuda:0")
    
    # Simulate 3D convolution workload (similar to UNet)
    batch_size = 2
    channels = 1
    depth, height, width = 128, 128, 128
    
    print(f"\nTest configuration:")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Input shape: ({batch_size}, {channels}, {depth}, {height}, {width})")
    
    # Create sample data
    x = torch.randn(batch_size, channels, depth, height, width, device=device)
    
    # 3D Convolution layer
    conv = torch.nn.Conv3d(channels, 32, kernel_size=3, padding=1).to(device)
    
    # Warm-up
    print("\nWarming up...")
    for _ in range(5):
        _ = conv(x)
    torch.cuda.synchronize()
    
    # Benchmark
    print("Running benchmark (10 iterations)...")
    start = time.time()
    for _ in range(10):
        y = conv(x)
        _ = y.sum()  # Ensure computation is done
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    avg_time = elapsed / 10 * 1000  # ms
    print(f"\n✓ Average inference time: {avg_time:.2f} ms")
    print(f"✓ Throughput: {batch_size / (elapsed/10):.2f} samples/sec")
    
    # Memory usage
    memory_allocated = torch.cuda.memory_allocated(device) / 1024**3
    memory_reserved = torch.cuda.memory_reserved(device) / 1024**3
    print(f"  - Memory allocated: {memory_allocated:.2f} GB")
    print(f"  - Memory reserved: {memory_reserved:.2f} GB")
    
    del x, conv
    torch.cuda.empty_cache()
    
    return {
        "avg_inference_ms": avg_time,
        "throughput_samples_sec": batch_size / (elapsed/10),
        "memory_allocated_gb": memory_allocated,
        "memory_reserved_gb": memory_reserved,
    }


def test_mixed_precision():
    """Test mixed precision (AMP) support."""
    print("\n" + "="*60)
    print("MIXED PRECISION TEST")
    print("="*60)
    
    if not torch.cuda.is_available():
        print("⚠ Skipping mixed precision test - CUDA not available")
        return False
    
    device = torch.device("cuda:0")
    
    # Check if AMP is supported
    if not torch.cuda.is_bf16_supported():
        print("⚠ BF16 not supported on this GPU")
    else:
        print("✓ BF16 (BFloat16) is supported")
    
    # Test FP16 with autocast
    print("\nTesting FP16 with torch.cuda.amp...")
    try:
        x = torch.randn(2, 1, 64, 64, 64, device=device)
        conv = torch.nn.Conv3d(1, 16, 3, padding=1).to(device)
        
        with torch.cuda.amp.autocast():
            y = conv(x)
        
        print(f"✓ Mixed precision test passed")
        print(f"  - Output dtype: {y.dtype}")
        
        del x, conv, y
        torch.cuda.empty_cache()
        return True
    except Exception as e:
        print(f"❌ Mixed precision test failed: {e}")
        return False


def run_all_tests():
    """Run all GPU tests."""
    print("\n" + "="*70)
    print(" " * 20 + "GPU TEST SUITE")
    print("="*70)
    
    results = {
        "basic_test": None,
        "performance_test": None,
        "mixed_precision_test": None,
    }
    
    # Run tests
    results["basic_test"] = test_cuda_basic()
    
    if results["basic_test"]:
        results["performance_test"] = test_cuda_performance()
        results["mixed_precision_test"] = test_mixed_precision()
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    passed = 0
    total = 3
    
    print(f"Basic CUDA Test:          {'✓ PASS' if results['basic_test'] else '❌ FAIL'}")
    if results['performance_test']:
        print(f"Performance Test:         ✓ PASS ({results['performance_test']['avg_inference_ms']:.2f} ms/inference)")
        passed += 1
    else:
        print(f"Performance Test:         ⚠ SKIPPED" if not torch.cuda.is_available() else "❌ FAIL")
    
    print(f"Mixed Precision Test:     {'✓ PASS' if results['mixed_precision_test'] else '❌ FAIL' if results['basic_test'] else '⚠ SKIPPED'}")
    
    if results['basic_test']:
        passed += 1
    if results['mixed_precision_test']:
        passed += 1
    
    print(f"\nTotal: {passed}/{total} tests passed")
    print("="*70 + "\n")
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
