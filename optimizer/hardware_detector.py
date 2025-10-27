"""
Hardware Detection - Detect system GPU and CPU capabilities.
"""

import logging
import torch
import psutil
from typing import Dict

logger = logging.getLogger(__name__)


class HardwareDetector:
    """Detects hardware capabilities and returns optimization profile."""
    
    def detect(self) -> Dict:
        """
        Detect hardware and return profile.
        
        Returns:
            Hardware profile dict
        """
        profile = {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "gpu_available": torch.cuda.is_available(),
            "system": self._detect_system(),
        }
        
        if torch.cuda.is_available():
            profile["gpus"] = self._detect_gpus()
            profile["tier"] = self._determine_tier(profile["gpus"])
        else:
            profile["tier"] = "cpu_only"
        
        logger.info(f"Detected hardware tier: {profile['tier']}")
        return profile
    
    def _detect_gpus(self) -> list:
        """Detect available GPUs."""
        gpus = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            total_memory_mb = props.total_memory / 1024 / 1024
            
            gpus.append({
                "id": i,
                "name": props.name,
                "total_memory_gb": round(total_memory_mb / 1024, 2),
                "compute_capability": f"{props.major}.{props.minor}"
            })
            logger.info(
                f"GPU {i}: {props.name} - {total_memory_mb/1024:.1f}GB "
                f"(Compute {props.major}.{props.minor})"
            )
        return gpus
    
    def _detect_system(self) -> Dict:
        """Detect system resources."""
        try:
            cpu_count = psutil.cpu_count()
            memory = psutil.virtual_memory()
            
            return {
                "cpu_count": cpu_count,
                "cpu_percent": psutil.cpu_percent(interval=1),
                "memory_total_gb": round(memory.total / (1024**3), 2),
                "memory_available_gb": round(memory.available / (1024**3), 2)
            }
        except Exception as e:
            logger.error(f"Failed to detect system resources: {e}")
            return {}
    
    def _determine_tier(self, gpus: list) -> str:
        """Determine device tier based on GPU specs."""
        if not gpus:
            return "cpu_only"
        
        # Use best GPU
        best_gpu = max(gpus, key=lambda x: x["total_memory_gb"])
        memory_gb = best_gpu["total_memory_gb"]
        name = best_gpu["name"].lower()
        
        # Determine tier
        if memory_gb < 6:
            return "entry"
        elif memory_gb < 12:
            return "mid"
        else:
            return "high"
