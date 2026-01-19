# ============== VISUALIZE TRAINED MOUNTAIN CAR ==============
import gymnasium as gym
from stable_baselines3 import PPO
import os
import time

# ============== 1. PATHS ==============
LOCAL_PROJECT_ROOT = "/Users/joel.arambur/Desktop/RL_demo/"
MODEL_LOAD_PATH = os.path.join(LOCAL_PROJECT_ROOT, "models", "ppo_mountain_car.zip")

ENV_ID = "MountainCar-v0"
N_EVAL_EPISODES = 5

# ============== 2. LOAD THE TRAINED MODEL ==============
print(f"Loading trained model from: {MODEL_LOAD_PATH}")
try:
    model = PPO.load(MODEL_LOAD_PATH)
    print("Model loaded successfully!")
except FileNotFoundError:
    print(f"Error: Model file not found at {MODEL_LOAD_PATH}")
    print("Please run train_mountain_car.py first to train the model.")
    exit()

# ============== 3. CREATE RENDERING ENVIRONMENT ==============
render_env = gym.make(ENV_ID, render_mode="human")
print(f"Created environment '{ENV_ID}' for rendering.\n")

# ============== 4. VISUALIZE THE TRAINED AGENT ==============
print(f"Rendering trained agent performance for {N_EVAL_EPISODES} episodes...\n")

episode_rewards = []

for episode in range(N_EVAL_EPISODES):
    obs, info = render_env.reset()
    done = False
    truncated = False
    episode_reward = 0
    steps = 0
    
    print(f"Episode {episode + 1}:")
    
    while not (done or truncated):
        # Use the trained model to predict actions
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = render_env.step(action)
        episode_reward += reward
        steps += 1
        time.sleep(0.03)
    
    episode_rewards.append(episode_reward)
    print(f"  Reward: {episode_reward:.2f} | Steps: {steps}\n")

render_env.close()

# ============== 5. RESULTS ==============
mean_reward = sum(episode_rewards) / len(episode_rewards)
print(f"Mean Reward: {mean_reward:.2f}")
print(f"Best Episode: {max(episode_rewards):.2f}")
print(f"Worst Episode: {min(episode_rewards):.2f}")
print("\nVisualization complete!")
