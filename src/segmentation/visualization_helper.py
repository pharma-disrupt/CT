
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def save_segmentation_slice(volume, mask, slice_idx, output_path):
    """
    Save an overlay of the segmentation mask on a CT slice.
    """
    plt.figure(figsize=(10, 10))
    plt.imshow(volume[slice_idx], cmap='gray')
    plt.imshow(mask[slice_idx], alpha=0.5, cmap='jet')
    plt.axis('off')
    plt.savefig(output_path)
    plt.close()
