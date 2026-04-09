# evaluate_sac.py
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from env import SupplyChainEnv
import os

MODEL_PATH = "./sac_models/sac_supply_chain_model.zip"
CSV_PATH = "synthetic_supply_chain.csv"
MAX_STEPS = 30

def evaluate_sac_model():
    # --- Load trained model ---
    print(f"✅ Loaded model from {MODEL_PATH}")
    model = SAC.load(MODEL_PATH)

    # --- Create environment ---
    env = DummyVecEnv([lambda: SupplyChainEnv(csv_path=CSV_PATH, max_steps=MAX_STEPS)])

    obs = env.reset()[0]
    total_rewards = []
    total_profits = []
    inventories = []

    # --- Evaluation Loop ---
    for step in range(MAX_STEPS):
        action, _ = model.predict(obs, deterministic=True)

        # ✅ FIX: Ensure action is always a NumPy array (even if scalar)
        action = np.array(action, dtype=np.float32).flatten()

        # ✅ Expand to match environment’s expected number of SKUs if needed
        env_action_space = env.envs[0].action_space.shape[0] if len(env.envs[0].action_space.shape) > 0 else 1
        if action.size < env_action_space:
            action = np.repeat(action, env_action_space)

        obs, reward, done, _, info = env.step(action)

        total_rewards.append(float(reward))
        if isinstance(info, list) and len(info) > 0 and "profit" in info[0]:
            total_profits.append(info[0]["profit"])
        else:
            total_profits.append(float(reward))

        # Track average inventory
        state = env.envs[0].state
        avg_inv = np.mean([s[0] for s in state])
        inventories.append(avg_inv)

        if done:
            break

    # --- Display Summary ---
    print("\n📊 Evaluation Summary:")
    print(f"Average Reward: {np.mean(total_rewards):.2f}")
    print(f"Total Profit: {np.sum(total_profits):.2f}")
    print(f"Average Inventory Level: {np.mean(inventories):.2f}")

    # --- Plot Profit ---
    plt.figure(figsize=(8, 4))
    plt.plot(total_profits, label="Profit per Step", color='green')
    plt.xlabel("Step")
    plt.ylabel("Profit")
    plt.title("Profit Over Time (SAC Evaluation)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("sac_profit_plot.png")
    plt.close()

    # --- Plot Inventory ---
    plt.figure(figsize=(8, 4))
    plt.plot(inventories, label="Average Inventory", color='blue')
    plt.xlabel("Step")
    plt.ylabel("Inventory Level")
    plt.title("Inventory Levels Over Time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("sac_inventory_plot.png")
    plt.close()

    print("\n✅ Saved plots: 'sac_profit_plot.png' and 'sac_inventory_plot.png'")

if __name__ == "__main__":
    evaluate_sac_model()
