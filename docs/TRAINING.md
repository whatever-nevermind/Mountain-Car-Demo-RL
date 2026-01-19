# Training Guide

## Overview

This guide explains how to train RL agents on different environments.

## Quick Start

### Training a New Model

```bash
python scripts/train_mountain_car.py
```

This will:
1. Create environment
2. Initialize PPO agent
3. Train for 200,000 timesteps
4. Save model to `models/ppo_mountain_car.zip`
5. Evaluate on 10 episodes

### Continuing Training

If you want to train an existing model further:

```bash
python scripts/continue_training_mountain_car.py
```

This adds another 200,000 timesteps to the model without losing previous progress.

## Configuration

Edit these parameters in training scripts to customize:

### Learning Rate
```python
learning_rate=0.0005  # Lower = slower, more stable
                      # Higher = faster, might diverge
```

### Exploration (Entropy Coefficient)
```python
ent_coef=0.05  # Higher = more random exploration
               # Lower = more greedy
```

### Training Steps
```python
TOTAL_TIMESTEPS = 200000  # Increase for better results
```

### Episodes per Update
```python
n_steps=4096  # More = longer training but more stable
```

## Monitoring Training

### TensorBoard (Real-time)
```bash
tensorboard --logdir=logs --port=6006
```
Open http://localhost:6006 in browser

### Key Metrics
- **ep_rew_mean** — Average reward (higher = better)
- **loss** — Policy loss (should decrease)
- **entropy_loss** — Exploration bonus
- **explained_variance** — Value function quality

## Results Interpretation

### MountainCar Example

**Initial (untrained):**
- Reward: -200 (takes 200 steps max)
- Actions: Random

**After 200k steps:**
- Reward: -174 (takes ~174 steps)
- Agent learns basic strategy

**After 400k steps:**
- Reward: -152 (takes ~152 steps)
- Improved momentum management

**Target:**
- Reward > -120 (reaches goal in <120 steps)

## Tips for Better Training

1. **More data** — Increase `TOTAL_TIMESTEPS`
2. **More exploration** — Increase `ent_coef`
3. **Larger batches** — Increase `n_steps`
4. **Monitor logs** — Use TensorBoard to catch issues early
5. **Save checkpoints** — Use callbacks to save intermediate models

## Common Issues

### Not Learning
- Increase training timesteps
- Increase entropy coefficient
- Check that reward is being computed

### Training is Unstable
- Decrease learning rate
- Decrease entropy coefficient
- Check environment is working correctly

### Very Slow Training
- Lower `verbose` setting
- Reduce episode length if possible
- Check GPU acceleration is active
