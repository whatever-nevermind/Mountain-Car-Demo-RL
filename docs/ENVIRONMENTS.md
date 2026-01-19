# Environments

## Gymnasium Environments Overview

### ✅ Working Environments (Recommended)

#### CartPole-v1
- **Task**: Balance a pole on a moving cart
- **Observation**: Cart position, velocity, pole angle, pole angular velocity
- **Actions**: Push left or right (2 discrete actions)
- **Reward**: +1 per step balanced (max 500)
- **Difficulty**: Easy
- **Best PPO Performance**: ~500 reward

```bash
python environments/visualize_raw.py
```

#### MountainCar-v0
- **Task**: Drive a car up a hill with insufficient power
- **Observation**: Car position, velocity
- **Actions**: Accelerate left, neutral, accelerate right (3 discrete)
- **Reward**: -1 per step (goal is to minimize steps)
- **Difficulty**: Hard
- **Best PPO Performance**: -120 to -150

```bash
python scripts/visualize_trained_mountain_car.py
```

#### LunarLander-v3
- **Task**: Land a spacecraft gently on the moon
- **Observation**: Position, velocity, angle, angular velocity, leg contacts
- **Actions**: 4 discrete (no thrust, left engine, main engine, right engine)
- **Reward**: +100 for landing, -1 per step, penalties for crashes
- **Difficulty**: Medium
- **Best PPO Performance**: ~200+

```bash
python environments/visualize_lunar.py
```

#### Acrobot-v1
- **Task**: Swing up and balance a double pendulum
- **Observation**: Angles and angular velocities
- **Actions**: 3 discrete (left torque, no torque, right torque)
- **Reward**: -1 per step
- **Difficulty**: Medium
- **Best PPO Performance**: -80 to -100

```bash
python environments/visualize_space_invaders.py
```

#### Pendulum-v1
- **Task**: Swing and balance a pendulum upright
- **Observation**: Position, velocity
- **Actions**: Continuous torque [-2, 2]
- **Reward**: Negative (cosine-based penalty)
- **Difficulty**: Medium
- **Best PPO Performance**: -150 to -200

### ⚠️ Problematic on macOS

#### BipedalWalker-v3
- **Issue**: Requires Box2D physics library
- **Error**: SWIG compilation fails on macOS
- **Fix**: Would need `brew install swig`
- **Status**: Not recommended

#### Atari Games (SpaceInvaders, Breakout, etc.)
- **Issue**: Requires ROM files (licensing grey area)
- **Setup**: Complex, not straightforward
- **Status**: Not recommended for macOS

#### Super Mario Bros
- **Issue**: Same compilation issues as Atari
- **Status**: Not recommended

### 🎮 Discrete vs Continuous Actions

**Discrete Actions** (easier to start):
- CartPole, MountainCar, LunarLander, Acrobot, Atari

**Continuous Actions** (more realistic):
- Pendulum, BipedalWalker, most robotics tasks

## Choosing an Environment

| Goal | Environment | Difficulty |
|------|-------------|-----------|
| Learn basics | CartPole-v1 | Easy ⭐ |
| Hard exploration problem | MountainCar-v0 | Hard ⭐⭐⭐ |
| Practical landing task | LunarLander-v3 | Medium ⭐⭐ |
| Physics simulation | Acrobot-v1 | Medium ⭐⭐ |
| Continuous control | Pendulum-v1 | Medium ⭐⭐ |

## Running Untrained Agents

See random performance baseline:

```bash
python environments/visualize_mountain_car.py
```

This shows what random actions look like—agents trained via RL should do much better!

## Creating Custom Environments

Gymnasium environments inherit from `gym.Env`:

```python
import gymnasium as gym

class MyEnv(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(low=-1, high=1, shape=(4,))
    
    def reset(self):
        return self._get_obs(), {}
    
    def step(self, action):
        # Process action, return (obs, reward, done, truncated, info)
        return obs, reward, False, False, {}
```

See [Gymnasium Docs](https://gymnasium.farama.org/) for more details.
