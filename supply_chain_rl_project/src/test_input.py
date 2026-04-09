import numpy as np
from stable_baselines3 import PPO
from env import SupplyChainEnv

# Load trained model
model = PPO.load("../ppo_supply_chain_model")

# Create environment
env = SupplyChainEnv(csv_path="../synthetic_supply_chain.csv", max_steps=30)

obs, _ = env.reset()
done = False

while not done:
    # Predict action
    action, _ = model.predict(obs)
    obs, reward, done, truncated, info = env.step(action)
    
    # Render current state
    env.render()
    print(f"Step reward: {reward}\n")
