# Mountain Car Demo RL

A hands-on reinforcement learning project using Stable Baselines3 and PPO to train agents on MountainCar and other Gymnasium environments.

## 📁 Project Structure

```
RL_demo/
├── README.md                          # Project overview
├── docs/                              # Documentation
│   ├── SETUP.md                       # Installation & setup guide
│   ├── TRAINING.md                    # Training guide
│   ├── ENVIRONMENTS.md                # Environment descriptions
│   └── RESULTS.md                     # Results & benchmarks
├── notebooks/                         # Jupyter notebooks
│   └── analysis.ipynb                 # Data analysis & visualization
├── models/                            # Trained model checkpoints
│   ├── ppo_mountain_car.zip
│   ├── ppo_cartpole.zip
│   └── checkpoints/                   # Training checkpoints
├── logs/                              # TensorBoard logs
│   ├── PPO_Cartpole_Run1_1/
│   └── PPO_Cartpole_Run1_2/
├── scripts/                           # Main training/visualization scripts
│   ├── train_mountain_car.py
│   ├── continue_training_mountain_car.py
│   ├── visualize_trained_mountain_car.py
│   └── visualize_raw.py
├── environments/                      # Environment visualization scripts
│   ├── visualize_lunar.py
│   ├── visualize_space_invaders.py
│   └── visualize_mountain_car.py
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore file
└── venv/                              # Virtual environment (not in git)
```

## 🚀 Quick Start

### Installation
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Training
```bash
python scripts/train_mountain_car.py
```

### Visualization
```bash
python scripts/visualize_trained_mountain_car.py
```

### TensorBoard
```bash
tensorboard --logdir=logs --port=6006
```

## 📊 Environments Tested

| Environment | Status | Best Reward | Notes |
|-----------|--------|------------|-------|
| MountainCar-v0 | ✅ Working | -152 | Improved from -200 |
| CartPole-v1 | ✅ Working | ~200 | Baseline trained |
| Acrobot-v1 | ✅ Working | Variable | Swing-up task |
| LunarLander-v3 | ✅ Working | Variable | Landing task |
| BipedalWalker-v3 | ❌ Box2D issues | N/A | Needs SWIG setup |

## 🔧 Tools & Libraries

- **Stable Baselines3** — RL algorithms (PPO, DQN, etc.)
- **Gymnasium** — Environment toolkit
- **PyTorch** — Neural network backend
- **TensorBoard** — Training visualization
- **Apple Silicon** — GPU acceleration via MPS

## 📝 Key Files

- `train_mountain_car.py` — Train new model
- `continue_training_mountain_car.py` — Resume training
- `visualize_trained_mountain_car.py` — Test trained agent
- `visualize_raw.py` — Test random agent (baseline)

## 📈 Results

### MountainCar Training Progress
- Initial reward: -200 (random actions)
- After 200k steps: -174
- After 400k steps: -152
- Improvement: **24%** faster to reach goal

## 🛠️ Troubleshooting

See [SETUP.md](docs/SETUP.md) for common issues and solutions.

## 📚 References

- [Stable Baselines3 Docs](https://stable-baselines3.readthedocs.io/)
- [Gymnasium Docs](https://gymnasium.farama.org/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)

## 📝 License

MIT License - Feel free to use for educational purposes.
