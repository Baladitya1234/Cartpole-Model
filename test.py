import gymnasium as gym
from stable_baselines3 import DQN

# Create environment with rendering
env = gym.make("CartPole-v1", render_mode="human")

# Load the trained model
model = DQN.load("models/cartpole_model")

# Reset environment
obs, info = env.reset()

while True:
    # Predict the best action
    action, _ = model.predict(obs, deterministic=True)

    # Take action
    obs, reward, terminated, truncated, info = env.step(action)

    # If episode ends, restart
    if terminated or truncated:
        print("Episode Finished! Restarting...")
        obs, info = env.reset()