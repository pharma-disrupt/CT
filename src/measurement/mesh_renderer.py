
from __future__ import annotations
import numpy as np
from pathlib import Path
from src.utils.logger import get_logger

log = get_logger(__name__)

class MeshRenderer:
    """
    Converts 3D segmentation masks to meshes (STL/OBJ).
    """
    def generate_mesh(self, mask: np.ndarray, spacing: tuple, output_path: Path):
        """
        Extract surface mesh using Marching Cubes.
        """
        log.info(f"Generating 3D mesh at {output_path}")
        
        try:
            from skimage import measure
            # Marching Cubes algorithm to find the surface
            verts, faces, normals, values = measure.marching_cubes(mask, level=0.5)
            
            # Scale vertices by spacing
            verts = verts * np.array(spacing)
            
            # Save as basic STL (ASCII)
            with open(output_path, 'w') as f:
                f.write("solid lesion\n")
                for face in faces:
                    v1, v2, v3 = verts[face]
                    # Simplified STL format
                    f.write(f"facet normal 0 0 0\n  outer loop\n")
                    f.write(f"    vertex {v1[0]} {v1[1]} {v1[2]}\n")
                    f.write(f"    vertex {v2[0]} {v2[1]} {v2[2]}\n")
                    f.write(f"    vertex {v3[0]} {v3[1]} {v3[2]}\n")
                    f.write("  endloop\nendfacet\n")
                f.write("endsolid lesion\n")
                
            log.info("Mesh successfully exported.")
            
        except ImportError:
            log.error("scikit-image not installed. Cannot generate mesh.")
        except Exception as e:
            log.error(f"Mesh generation failed: {e}")
