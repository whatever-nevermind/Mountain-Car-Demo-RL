# ============== CONTINUE TRAINING MOUNTAIN CAR ==============
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import os
import torch

# ============== 1. PATHS & PARAMETERS ==============
LOCAL_PROJECT_ROOT = "/Users/joel.arambur/Desktop/RL_demo/"
MODEL_LOAD_PATH = os.path.join(LOCAL_PROJECT_ROOT, "models", "ppo_mountain_car.zip")
MODEL_SAVE_PATH = os.path.join(LOCAL_PROJECT_ROOT, "models", "ppo_mountain_car.zip")
LOG_PATH = os.path.join(LOCAL_PROJECT_ROOT, "logs")

ENV_ID = "MountainCar-v0"
ADDITIONAL_TIMESTEPS = 200000  # Train for another 200k steps

os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
os.makedirs(LOG_PATH, exist_ok=True)

# ============== 2. DEVICE DETECTION ==============
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple Silicon GPU (MPS) for PyTorch.")
else:
    device = torch.device("cpu")
    print("MPS not available, using CPU for PyTorch.")

# ============== 3. LOAD THE EXISTING MODEL ==============
print(f"\nLoading existing model from: {MODEL_LOAD_PATH}")
try:
    model = PPO.load(MODEL_LOAD_PATH, device=device)
    print("Model loaded successfully!")
except FileNotFoundError:
    print(f"Error: Model file not found at {MODEL_LOAD_PATH}")
    print("Please run train_mountain_car.py first to create the initial model.")
    exit()

# ============== 4. CREATE VECTORIZED ENVIRONMENT ==============
env = make_vec_env(ENV_ID, n_envs=1)
model.set_env(env)
print(f"Created vectorized environment: {ENV_ID}")

# ============== 5. CONTINUE TRAINING ==============
print(f"\nContinuing training for an additional {ADDITIONAL_TIMESTEPS} timesteps...")
print(f"(This will add to the existing {model.num_timesteps} timesteps)\n")

model.learn(total_timesteps=ADDITIONAL_TIMESTEPS, reset_num_timesteps=False)

# ============== 6. SAVE THE MODEL ==============
model.save(MODEL_SAVE_PATH)
print(f"\nUpdated model saved to: {MODEL_SAVE_PATH}")
print(f"Total timesteps trained: {model.num_timesteps}")

env.close()
print("\nContinued training complete!")
