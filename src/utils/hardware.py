
import torch
import psutil
import logging

logger = logging.getLogger("CTAnalyzer.hardware")

def get_hardware_stats():
    stats = {}
    # GPU
    if torch.cuda.is_available():
        stats['gpu'] = {
            'available': True,
            'device_name': torch.cuda.get_device_name(0),
            'vram_total': torch.cuda.get_device_properties(0).total_memory / 1e9, 
            'vram_current': torch.cuda.memory_allocated(0) / 1e9,
            'cuda_version': torch.version.cuda
        }
    else:
        stats['gpu'] = {'available': False}
    
    # RAM
    stats['ram'] = {
        'total': psutil.virtual_memory().total / 1e9,
        'available': psutil.virtual_memory().available / 1e9
    }
    
    return stats

if __name__ == "__main__":
    import logging as log_module
    log_module.basicConfig(level=log_module.INFO)
    print("Checking Hardware...")
    print(get_hardware_stats())
