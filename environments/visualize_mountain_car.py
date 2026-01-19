# ============== VISUALIZE MOUNTAIN CAR ==============
import gymnasium as gym
import time

ENV_ID = "MountainCar-v0"
N_EPISODES = 2

# Create the environment with rendering enabled
print(f"Creating {ENV_ID}...")
env = gym.make(ENV_ID, render_mode="human")

print(f"Rendering {ENV_ID} with RANDOM actions (no training)...\n")
print("Note: With random actions, the car will roll back and forth.")
print("A trained agent would learn to build momentum and drive up the hill.\n")

for episode in range(N_EPISODES):
    obs, info = env.reset()
    done = False
    truncated = False
    episode_reward = 0
    steps = 0
    
    print(f"Episode {episode + 1}:")
    
    while not (done or truncated):
        # Take a RANDOM action (3 actions: accelerate left, do nothing, accelerate right)
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        episode_reward += reward
        steps += 1
        time.sleep(0.03)
    
    print(f"  Episode reward: {episode_reward:.2f} | Steps: {steps}\n")

env.close()
print("Done!")
