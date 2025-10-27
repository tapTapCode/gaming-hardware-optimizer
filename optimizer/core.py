"""
Core Hardware Optimizer - Main optimization engine.
Coordinates all optimization and deployment operations.
"""

import logging
from dataclasses import dataclass
from typing import Dict, Optional
from enum import Enum

logger = logging.getLogger(__name__)


class QuantizationType(str, Enum):
    """Quantization types."""
    NONE = "none"
    INT4 = "int4"
    INT8 = "int8"
    FP16 = "fp16"


@dataclass
class OptimizationRecommendation:
    """Recommendation for model optimization."""
    quantization: QuantizationType
    batch_size: int
    estimated_throughput_tokens_per_sec: float
    estimated_memory_usage_mb: float
    estimated_latency_ms: float
    confidence: float
    rationale: str


@dataclass
class ModelProfile:
    """Model profiling information."""
    model_name: str
    model_size_mb: float
    input_sequence_length: int = 2048
    output_sequence_length: int = 256
    num_parameters_billions: Optional[float] = None
    supports_quantization: bool = True


class HardwareOptimizer:
    """
    Main optimization engine.
    Coordinates hardware detection, profiling, and optimization.
    """
    
    def __init__(self, hardware_profile: Dict):
        """
        Initialize optimizer with hardware profile.
        
        Args:
            hardware_profile: Hardware capabilities dict
        """
        self.hardware_profile = hardware_profile
        self.device_tier = hardware_profile.get("tier", "mid")
        self.total_vram_mb = self._get_total_vram()
        logger.info(f"Optimizer initialized for {self.device_tier} tier with {self.total_vram_mb}MB VRAM")
    
    def _get_total_vram(self) -> float:
        """Extract total VRAM from hardware profile."""
        if "gpus" in self.hardware_profile:
            gpu_specs = self.hardware_profile["gpus"]
            if gpu_specs:
                return gpu_specs[0].get("total_memory_gb", 8) * 1024
        return 8192  # 8GB default
    
    def recommend_optimizations(self, model_profile: ModelProfile) -> OptimizationRecommendation:
        """
        Recommend optimization settings for a model.
        
        Args:
            model_profile: Model profiling information
            
        Returns:
            Optimization recommendation
        """
        logger.info(f"Recommending optimizations for {model_profile.model_name}")
        
        # Select quantization
        quantization = self._select_quantization(model_profile)
        
        # Calculate memory usage
        memory_usage = self._estimate_memory_usage(model_profile, quantization)
        
        # Select batch size
        batch_size = self._select_batch_size(model_profile, quantization, memory_usage)
        
        # Estimate performance
        throughput = self._estimate_throughput(model_profile, quantization, batch_size)
        latency = self._estimate_latency(model_profile, quantization, batch_size)
        
        # Generate rationale
        rationale = self._generate_rationale(
            model_profile, quantization, batch_size, memory_usage, throughput
        )
        
        return OptimizationRecommendation(
            quantization=quantization,
            batch_size=batch_size,
            estimated_throughput_tokens_per_sec=throughput,
            estimated_memory_usage_mb=memory_usage,
            estimated_latency_ms=latency,
            confidence=0.85,
            rationale=rationale
        )
    
    def _select_quantization(self, model_profile: ModelProfile) -> QuantizationType:
        """Select quantization type based on hardware and model size."""
        model_size = model_profile.model_size_mb
        available_vram = self.total_vram_mb * 0.8  # Leave 20% buffer
        
        # Estimate quantized sizes
        int4_size = model_size * 0.125
        int8_size = model_size * 0.25
        fp16_size = model_size * 0.5
        
        logger.info(
            f"Quantization selection - Model: {model_size}MB, Available: {available_vram}MB\n"
            f"INT4: {int4_size}MB, INT8: {int8_size}MB, FP16: {fp16_size}MB"
        )
        
        # Select based on device tier and available memory
        if self.device_tier == "high":
            # High-end: prefer less compression for better quality
            if fp16_size <= available_vram:
                logger.info("Selected FP16 quantization")
                return QuantizationType.FP16
            elif int8_size <= available_vram:
                logger.info("Selected INT8 quantization")
                return QuantizationType.INT8
        
        # Mid-tier or fallback
        if int8_size <= available_vram:
            logger.info("Selected INT8 quantization")
            return QuantizationType.INT8
        elif int4_size <= available_vram:
            logger.info("Selected INT4 quantization")
            return QuantizationType.INT4
        else:
            logger.warning(f"Model too large even with INT4. Need {int4_size}MB, have {available_vram}MB")
            return QuantizationType.INT4  # Force it anyway
    
    def _select_batch_size(self, model_profile: ModelProfile, 
                          quantization: QuantizationType, 
                          memory_per_sample: float) -> int:
        """Select optimal batch size."""
        available_vram = self.total_vram_mb * 0.7  # Leave 30% buffer
        
        # Estimate per-sample memory for batching
        if quantization == QuantizationType.INT4:
            activation_multiplier = 1.5
        elif quantization == QuantizationType.INT8:
            activation_multiplier = 2.0
        elif quantization == QuantizationType.FP16:
            activation_multiplier = 2.5
        else:
            activation_multiplier = 3.0
        
        per_sample_memory = memory_per_sample * activation_multiplier
        max_batch_size = int(available_vram / per_sample_memory)
        
        # Round to nice number
        batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
        selected_batch = 1
        for bs in batch_sizes:
            if bs <= max_batch_size:
                selected_batch = bs
            else:
                break
        
        logger.info(f"Selected batch size: {selected_batch}")
        return selected_batch
    
    def _estimate_memory_usage(self, model_profile: ModelProfile, 
                              quantization: QuantizationType) -> float:
        """Estimate memory usage in MB."""
        model_size = model_profile.model_size_mb
        
        compression_ratios = {
            QuantizationType.NONE: 1.0,
            QuantizationType.INT4: 0.125,
            QuantizationType.INT8: 0.25,
            QuantizationType.FP16: 0.5
        }
        
        compression = compression_ratios.get(quantization, 1.0)
        return model_size * compression
    
    def _estimate_throughput(self, model_profile: ModelProfile, 
                            quantization: QuantizationType, batch_size: int) -> float:
        """Estimate tokens per second throughput."""
        # Throughput depends on model size, quantization, hardware tier
        base_throughput_per_gpu = {
            "entry": 5.0,    # RTX 3060
            "mid": 20.0,     # RTX 4070
            "high": 50.0     # RTX 4090
        }
        
        base = base_throughput_per_gpu.get(self.device_tier, 20.0)
        
        # Adjust for model size (larger models are slower)
        model_size_billions = model_profile.model_size_mb / 1000
        size_penalty = 1.0 / (1.0 + model_size_billions / 7.0)  # 7B is baseline
        
        # Adjust for quantization (less compression = faster)
        quantization_bonus = {
            QuantizationType.INT4: 0.8,
            QuantizationType.INT8: 0.9,
            QuantizationType.FP16: 1.0,
            QuantizationType.NONE: 1.0
        }.get(quantization, 0.8)
        
        # Batch size improves throughput (more parallel) but hurts latency
        batch_bonus = 1.0 + (batch_size - 1) * 0.3
        
        throughput = base * size_penalty * quantization_bonus * batch_bonus
        return throughput
    
    def _estimate_latency(self, model_profile: ModelProfile, 
                         quantization: QuantizationType, batch_size: int) -> float:
        """Estimate latency in milliseconds."""
        # Base latency depends on hardware
        base_latency_ms = {
            "entry": 200,
            "mid": 100,
            "high": 50
        }.get(self.device_tier, 100)
        
        # Adjust for model size
        model_size_billions = model_profile.model_size_mb / 1000
        size_multiplier = 1.0 + (model_size_billions - 7.0) * 0.15
        
        # Adjust for quantization (more compression = better latency)
        quantization_multiplier = {
            QuantizationType.INT4: 0.7,
            QuantizationType.INT8: 0.85,
            QuantizationType.FP16: 1.0,
            QuantizationType.NONE: 1.2
        }.get(quantization, 1.0)
        
        # Batch size increases latency slightly
        batch_penalty = 1.0 + (batch_size - 1) * 0.05
        
        latency = base_latency_ms * size_multiplier * quantization_multiplier * batch_penalty
        return latency
    
    def _generate_rationale(self, model_profile: ModelProfile,
                           quantization: QuantizationType, batch_size: int,
                           memory_usage: float, throughput: float) -> str:
        """Generate human-readable explanation of recommendations."""
        return (
            f"Recommended configuration for {model_profile.model_name} on {self.device_tier} tier hardware:\n"
            f"  • Quantization: {quantization.value} (reduces memory from "
            f"{model_profile.model_size_mb}MB to {memory_usage:.0f}MB)\n"
            f"  • Batch size: {batch_size} (balances throughput vs latency)\n"
            f"  • Expected performance: ~{throughput:.1f} tokens/sec\n"
            f"  • This configuration leaves ~{self.total_vram_mb - memory_usage:.0f}MB for overhead"
        )
    
    @staticmethod
    def auto_detect() -> "HardwareOptimizer":
        """Auto-detect hardware and create optimizer."""
        from .hardware_detector import HardwareDetector
        detector = HardwareDetector()
        profile = detector.detect()
        logger.info(f"Auto-detected hardware profile: {profile['tier']}")
        return HardwareOptimizer(profile)
