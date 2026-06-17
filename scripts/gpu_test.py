
import torch

def test_gpu():
    print("--- GPU Readiness Test ---")
    if not torch.cuda.is_available():
        print("CRITICAL: CUDA not available. Please check drivers.")
        return
    
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    print(f"Device: {props.name}")
    print(f"Compute Capability: {props.major}.{props.minor}")
    print(f"Total VRAM: {props.total_memory / 1e9:.2f} GB")
    
    # Simple tensor operation to verify kernels
    try:
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = torch.matmul(x, y)
        print("CUDA Tensor Operation: SUCCESS")
    except Exception as e:
        print(f"CUDA Tensor Operation: FAILED - {e}")

if __name__ == "__main__":
    test_gpu()
