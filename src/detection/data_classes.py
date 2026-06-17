
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple, Dict, Any
import numpy as np

class LesionPriority(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    CANDIDATE = "CANDIDATE"

class LesionCategory(str, Enum):
    SOLID_MASS = "solid_mass"
    CYSTIC = "cystic"
    CALCIFICATION = "calcification"
    FATTY = "fatty"
    HEMORRHAGE = "hemorrhage"
    INFARCTION = "infarction"
    LYMPH_NODE = "lymph_node"
    VASCULAR = "vascular"
    BONE_LYTIC = "bone_lytic"
    BONE_SCLEROTIC = "bone_sclerotic"
    OTHER = "other"

@dataclass
class DetectedLesion:
    lesion_id: str
    host_organ: str
    category: LesionCategory
    priority: LesionPriority
    bbox_mm: Tuple[float, float, float, float, float, float]
    confidence: float
    mean_hu: float
    volume_mm3: float
    max_diameter_mm: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    is_false_positive: bool = False
