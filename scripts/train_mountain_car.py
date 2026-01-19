# ============== TRAIN MOUNTAIN CAR WITH PPO ==============
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import os
import torch

# ============== 1. PATHS & PARAMETERS ==============
LOCAL_PROJECT_ROOT = "/Users/joel.arambur/Desktop/RL_demo/"
MODEL_SAVE_PATH = os.path.join(LOCAL_PROJECT_ROOT, "models", "ppo_mountain_car.zip")
LOG_PATH = os.path.join(LOCAL_PROJECT_ROOT, "logs")

ENV_ID = "MountainCar-v0"
TOTAL_TIMESTEPS = 200000  # More timesteps for better learning
N_EVAL_EPISODES = 10

# Create directories if they don't exist
os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
os.makedirs(LOG_PATH, exist_ok=True)

# ============== 2. DEVICE DETECTION ==============
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple Silicon GPU (MPS) for PyTorch.")
else:
    device = torch.device("cpu")
    print("MPS not available, using CPU for PyTorch.")

# ============== 3. CREATE VECTORIZED ENVIRONMENT ==============
env = make_vec_env(ENV_ID, n_envs=1)
print(f"Created vectorized environment: {ENV_ID}")

# ============== 4. TRAIN THE AGENT ==============
print(f"\nTraining PPO agent on {ENV_ID}...")
print(f"Total timesteps: {TOTAL_TIMESTEPS}\n")

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    device=device,
    tensorboard_log=LOG_PATH,
    learning_rate=0.0005,  # Lower learning rate for stability
    n_steps=4096,  # Collect more steps before updating (more exploration)
    ent_coef=0.05,  # Higher entropy = more exploration
    gamma=0.99,  # Discount factor
)

model.learn(total_timesteps=TOTAL_TIMESTEPS)

# ============== 5. SAVE THE MODEL ==============
model.save(MODEL_SAVE_PATH)
print(f"\nModel saved to: {MODEL_SAVE_PATH}")

# ============== 6. EVALUATE THE TRAINED MODEL ==============
print(f"\nEvaluating trained model on {N_EVAL_EPISODES} episodes...")

eval_env = gym.make(ENV_ID)
episode_rewards = []

for episode in range(N_EVAL_EPISODES):
    obs, info = eval_env.reset()
    done = False
    truncated = False
    episode_reward = 0
    
    while not (done or truncated):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = eval_env.step(action)
        episode_reward += reward
    
    episode_rewards.append(episode_reward)
    print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}")

eval_env.close()

# ============== 7. RESULTS ==============
mean_reward = sum(episode_rewards) / len(episode_rewards)
std_reward = (sum((x - mean_reward) ** 2 for x in episode_rewards) / len(episode_rewards)) ** 0.5

print(f"\nResults:")
print(f"Mean Reward: {mean_reward:.2f} +/- {std_reward:.2f}")
print(f"Max Reward: {max(episode_rewards):.2f}")
print(f"Min Reward: {min(episode_rewards):.2f}")

print("\nTraining complete!")
