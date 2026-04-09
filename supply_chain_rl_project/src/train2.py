import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from env import SupplyChainEnv 
import os

# --- Configuration (Similar to PPO) ---
TOTAL_TIMESTEPS = 100 # Same as PPO for fair comparison
LOG_DIR = "./sac_models/"
MODEL_NAME = "sac_supply_chain_model"

def train_sac_model():
    """Trains the Soft Actor-Critic (SAC) model for the Supply Chain environment."""
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # 1. Create Environment (DummyVecEnv required for SAC)
    # SAC is highly effective on continuous action spaces like yours.
    env = DummyVecEnv([lambda: SupplyChainEnv(csv_path="synthetic_supply_chain.csv", max_steps=30)])

    # 2. Initialize SAC agent
    # SAC inherently uses Clipped Double Q-Learning for stability (bias mitigation).
    model = SAC(
        "MlpPolicy", 
        env, 
        verbose=1,
        learning_rate=0.0003,
        gamma=0.99,
        # SAC specific: High entropy promotes better exploration
        ent_coef='auto',
        train_freq=1, 
        gradient_steps=1,
        device="cpu" 
    )

    # 3. Train
    print("🔹 Training Soft Actor-Critic (SAC) agent on multi-SKU environment...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS, log_interval=4)

    # 4. Save model
    model.save(os.path.join(LOG_DIR, MODEL_NAME))
    print(f"✅ Training complete. Model saved as {LOG_DIR}{MODEL_NAME}.zip")

if __name__ == "__main__":
    # Ensure the synthetic dataset exists for the environment to load
    # (assuming generate_dataset.py has been run)
    train_sac_model()