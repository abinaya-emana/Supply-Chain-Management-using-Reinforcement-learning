import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from env import SupplyChainEnv

# Load trained model
model = PPO.load("../ppo_supply_chain_model")

# Create environment
env = DummyVecEnv([lambda: SupplyChainEnv(csv_path="../synthetic_supply_chain.csv", max_steps=30)])

# Reset
obs = env.reset()
done = False
total_profit = 0

while not done:
    action, _ = model.predict(obs)
    obs, reward, done, truncated, info = env.step(action)
    total_profit += reward

print("Total profit for simulation period:", total_profit)
