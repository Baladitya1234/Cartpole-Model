import gymnasium as gym
from stable_baselines3 import DQN

# Create CartPole environment
env = gym.make("CartPole-v1")

# Create DQN model
model = DQN(
    "MlpPolicy",
    env,
    learning_rate=0.001,
    buffer_size=10000,
    learning_starts=1000,
    batch_size=64,
    gamma=0.99,
    verbose=1
)

print("Training started...")

# Train the model
model.learn(total_timesteps=50000)

# Save the trained model
model.save("models/cartpole_model")

print("Training completed!")
print("Model saved in models/cartpole_model.zip")