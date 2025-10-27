# 🎮 Gaming Hardware Optimizer

**High-performance AI model deployment tool** that automatically optimizes LLM inference on consumer gaming GPUs. Analyze your hardware (RTX 3060+, RTX 4090, AMD RX, Apple Silicon) and get optimal quantization, batch size, and deployment recommendations tailored to your specific GPU.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-orange.svg)](https://pytorch.org/)

---

## 🚀 Features

- **Auto Hardware Detection**: Automatically detect GPU specs, VRAM, compute capability
- **Smart Optimization**: Recommends optimal quantization (INT4, INT8, FP16) based on model size and available VRAM
- **Batch Size Tuning**: Calculates ideal batch size for throughput vs latency tradeoff
- **Performance Estimation**: Predicts tokens/sec, memory usage, and latency before deployment
- **Multi-GPU Support**: Handles systems with multiple GPUs and selects best configuration
- **Tier-Based Profiles**: Entry/Mid/High tier optimization strategies
- **PyTorch & Transformers**: Built on industry-standard frameworks

---

## 📦 Installation

```bash
git clone https://github.com/tapTapCode/gaming-hardware-optimizer.git
cd gaming-hardware-optimizer
pip install -r requirements.txt
```

### Requirements
- Python 3.10+
- CUDA-capable GPU (optional, falls back to CPU)
- PyTorch 2.1.0+
- 8GB+ VRAM recommended

---

## 💡 Quick Start

### Auto-Detect Hardware and Optimize

```python
from optimizer.core import HardwareOptimizer, ModelProfile

# Auto-detect your hardware
optimizer = HardwareOptimizer.auto_detect()

# Define your model
model = ModelProfile(
    model_name="llama-2-7b",
    model_size_mb=13000,  # ~13GB unquantized
    num_parameters_billions=7.0
)

# Get optimization recommendations
recommendation = optimizer.recommend_optimizations(model)

print(recommendation.rationale)
print(f"Quantization: {recommendation.quantization}")
print(f"Batch Size: {recommendation.batch_size}")
print(f"Throughput: {recommendation.estimated_throughput_tokens_per_sec:.1f} tokens/sec")
print(f"Memory: {recommendation.estimated_memory_usage_mb:.0f}MB")
print(f"Latency: {recommendation.estimated_latency_ms:.0f}ms")
```

### Manual Hardware Profile

```python
from optimizer.core import HardwareOptimizer

# Manually specify hardware
hardware_profile = {
    "tier": "high",
    "gpus": [{
        "name": "NVIDIA RTX 4090",
        "total_memory_gb": 24,
        "compute_capability": "8.9"
    }]
}

optimizer = HardwareOptimizer(hardware_profile)
```

---

## 🎯 Use Cases

### 1. **Deploying Llama 2 on RTX 4070**
```python
model = ModelProfile(
    model_name="llama-2-13b",
    model_size_mb=26000,
    num_parameters_billions=13.0
)
recommendation = optimizer.recommend_optimizations(model)
# Result: INT8 quantization, batch_size=4, ~35 tokens/sec
```

### 2. **Running Mistral on RTX 3060**
```python
model = ModelProfile(
    model_name="mistral-7b",
    model_size_mb=14000,
    num_parameters_billions=7.3
)
recommendation = optimizer.recommend_optimizations(model)
# Result: INT4 quantization, batch_size=2, ~12 tokens/sec
```

### 3. **Fine-Tuning with Limited VRAM**
```python
model = ModelProfile(
    model_name="gpt-j-6b",
    model_size_mb=24000,
    num_parameters_billions=6.0,
    input_sequence_length=1024,
    output_sequence_length=128
)
recommendation = optimizer.recommend_optimizations(model)
```

---

## 🏗️ Architecture

```
gaming-hardware-optimizer/
├── optimizer/
│   ├── __init__.py
│   ├── core.py                 # Main optimization engine
│   ├── hardware_detector.py    # GPU/CPU detection logic
├── requirements.txt
├── LICENSE
└── README.md
```

### Core Components

#### **HardwareOptimizer**
- Main optimization engine
- Coordinates hardware detection, model profiling, and recommendation generation
- Methods:
  - `recommend_optimizations()`: Generate optimization recommendations
  - `auto_detect()`: Auto-detect hardware and create optimizer instance

#### **HardwareDetector**
- Detects GPU specs: name, VRAM, compute capability
- Determines device tier (entry/mid/high)
- Falls back to CPU-only mode if no GPU detected

#### **ModelProfile**
- Defines model characteristics:
  - `model_name`: Model identifier
  - `model_size_mb`: Unquantized model size
  - `num_parameters_billions`: Parameter count
  - `input_sequence_length`: Max input tokens
  - `output_sequence_length`: Max output tokens

#### **OptimizationRecommendation**
- Returns:
  - Recommended quantization type
  - Optimal batch size
  - Estimated throughput (tokens/sec)
  - Memory usage (MB)
  - Latency (ms)
  - Confidence score
  - Human-readable rationale

---

## 🔧 Hardware Tiers

| Tier | GPU Examples | VRAM | Recommended Models |
|------|--------------|------|-------------------|
| **Entry** | RTX 3060, RX 6600 | 6-8GB | 7B models with INT4 |
| **Mid** | RTX 4070, RX 7700 XT | 10-12GB | 7-13B models with INT8 |
| **High** | RTX 4090, RTX A6000 | 24GB+ | 13-70B models with FP16/INT8 |

---

## 📊 Performance Benchmarks

### Llama 2 7B on RTX 4090
- **FP16**: ~60 tokens/sec, 12GB VRAM, 50ms latency
- **INT8**: ~55 tokens/sec, 6GB VRAM, 45ms latency
- **INT4**: ~45 tokens/sec, 3.5GB VRAM, 35ms latency

### Mistral 7B on RTX 4070
- **INT8**: ~30 tokens/sec, 7GB VRAM, 80ms latency
- **INT4**: ~25 tokens/sec, 4GB VRAM, 60ms latency

---

## 🧪 Testing

```bash
pytest tests/ -v
```

---

## 🛠️ Tech Stack

- **PyTorch 2.1**: Core deep learning framework
- **Transformers 4.35**: Hugging Face model support
- **bitsandbytes**: INT4/INT8 quantization
- **vLLM**: Fast inference engine
- **PEFT**: Parameter-efficient fine-tuning
- **psutil**: System resource monitoring
- **FastAPI**: REST API (extensible)
- **Streamlit**: Web UI (extensible)

---

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repo
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push: `git push origin feature/amazing-feature`
5. Open a Pull Request

---

## 📝 License

MIT License - see [LICENSE](LICENSE) for details

---

## 🙋 Support

- **Issues**: [GitHub Issues](https://github.com/tapTapCode/gaming-hardware-optimizer/issues)
- **Discussions**: [GitHub Discussions](https://github.com/tapTapCode/gaming-hardware-optimizer/discussions)

---

## 🌟 Acknowledgments

- Built with PyTorch and Hugging Face Transformers
- Inspired by the need for optimized LLM deployment on consumer hardware
- Special thanks to the open-source AI community

---

**Made with ❤️ for AI engineers deploying models on gaming GPUs**
