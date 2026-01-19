# ============== VISUALIZE RAW CARTPOLE ==============
import gymnasium as gym
import time

ENV_ID = "CartPole-v1"
N_EPISODES = 3

# Create the environment with rendering enabled
env = gym.make(ENV_ID, render_mode="human")

print(f"Rendering {ENV_ID} with RANDOM actions (no training)...\n")

for episode in range(N_EPISODES):
    obs, info = env.reset()
    done = False
    truncated = False
    episode_reward = 0
    steps = 0
    
    print(f"Episode {episode + 1}:")
    
    while not (done or truncated):
        # Take a RANDOM action instead of using a trained policy
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        episode_reward += reward
        steps += 1
        time.sleep(0.05)  # Slow down so you can see it better
    
    print(f"  Episode reward: {episode_reward} | Steps: {steps}\n")

env.close()
print("Done!")
