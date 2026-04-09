# src/train.py
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from env import SupplyChainEnv  # import from the same folder

def train_model():
    # Create environment
    env = DummyVecEnv([lambda: SupplyChainEnv(csv_path="synthetic_supply_chain.csv", max_steps=30)])

    # Initialize PPO agent
    model = PPO("MlpPolicy", env, verbose=1)

    # Train
    model.learn(total_timesteps=100_000)

    # Save model inside src folder
    model.save("ppo_supply_chain_model")
    print("Training complete. Model saved as ppo_supply_chain_model.zip")

if __name__ == "__main__":
    train_model()
