# Setup Guide

## Installation

### 1. Clone/Create Project
```bash
cd /Users/joel.arambur/Desktop/RL_demo
```

### 2. Create Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## Dependencies

- **stable-baselines3** — RL algorithms
- **gymnasium** — RL environments
- **torch** — Neural networks (with MPS support for Apple Silicon)
- **tensorboard** — Training visualization
- **pygame** — Rendering support

## macOS-Specific Notes

### Apple Silicon (M1/M2/M3)
- PyTorch automatically uses MPS (Metal Performance Shaders) for GPU acceleration
- No additional setup needed

### System Requirements
- Python 3.8+
- 2GB+ RAM
- ~500MB disk space for models/logs

## Troubleshooting

### ModuleNotFoundError: No module named 'xxx'
```bash
pip install xxx
```

### TensorBoard imghdr Error
```bash
pip install tensorboard==2.18.0
```

### Gymnasium Atari Issues
Not all environments work on macOS. Stick with:
- ✅ CartPole-v1
- ✅ MountainCar-v0
- ✅ LunarLander-v3
- ✅ Acrobot-v1

### Box2D / BipedalWalker Issues
Requires system-level SWIG setup. Recommend using other environments instead.

## GPU Acceleration

Check if MPS is being used:
```python
import torch
print(torch.backends.mps.is_available())
```

All training scripts automatically detect and use MPS if available.
