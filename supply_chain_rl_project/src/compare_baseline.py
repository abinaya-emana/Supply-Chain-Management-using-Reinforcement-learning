from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from env import SupplyChainEnv
import numpy as np
import matplotlib.pyplot as plt
import json
import os

# --- Configuration ---
OPTIMIZED_MODEL_PATH = "models/ppo_supplychain"
UNSTABLE_MODEL_PATH = "models/ppo_unstable"
NUM_EPISODES = 50
COLORS = ['tomato', 'seagreen']  # Unstable (Red), Optimized (Green)

def run_policy(model_path, episodes=NUM_EPISODES):
    """Loads and runs a trained PPO model for evaluation."""
    try:
        model = PPO.load(model_path)
    except Exception as e:
        print(f"❌ Error loading model from {model_path}. Did you train it? Error: {e}")
        return 0, 0, 0, 0

    # Use flattened observation environment
    env = DummyVecEnv([lambda: SupplyChainEnv(flatten_obs=True)])

    total_costs, total_profits = [], []

    for _ in range(episodes):
        obs = env.reset()
        episode_cost, episode_profit = 0, 0
        done = False

        while not done:
            # Observation already flat (25-D)
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)

            episode_cost += info[0].get("total_cost", 0)
            episode_profit += info[0].get("profit", reward[0])

        total_costs.append(episode_cost)
        total_profits.append(episode_profit)

    return (np.mean(total_costs), np.mean(total_profits),
            np.std(total_costs), np.std(total_profits))


def compare_models_for_report():
    os.makedirs("static", exist_ok=True)

    print("🔹 Evaluating Optimized PPO (Method 1)...")
    opt_cost, opt_profit, opt_cost_std, opt_profit_std = run_policy(OPTIMIZED_MODEL_PATH)

    print("🔹 Evaluating Unstable PPO (Method 2)...")
    unstable_cost, unstable_profit, unstable_cost_std, unstable_profit_std = run_policy(UNSTABLE_MODEL_PATH)

    profit_increase = ((opt_profit - unstable_profit) / max(unstable_profit, 1e-6)) * 100
    std_profit_reduction = unstable_profit_std - opt_profit_std

    results = {
        "PPO_Optimized (Method 1)": {
            "avg_profit": round(float(opt_profit), 2),
            "std_profit": round(float(opt_profit_std), 2),
            "avg_cost": round(float(opt_cost), 2),
            "std_cost": round(float(opt_cost_std), 2),
        },
        "PPO_Unstable (Method 2)": {
            "avg_profit": round(float(unstable_profit), 2),
            "std_profit": round(float(unstable_profit_std), 2),
            "avg_cost": round(float(unstable_cost), 2),
            "std_cost": round(float(unstable_cost_std), 2),
        },
        "Performance_Difference": {
            "profit_increase_over_M2(%)": round(float(profit_increase), 2),
            "std_profit_reduction (M2 - M1)": round(float(std_profit_reduction), 2)
        }
    }

    with open("static/comparison_ppo_vs_unstable.json", "w") as f:
        json.dump(results, f, indent=4)

    labels = ["Unstable PPO (M2)", "Optimized PPO (M1)"]
    profits = [unstable_profit, opt_profit]
    profit_err = [unstable_profit_std, opt_profit_std]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.bar(x, profits, width, yerr=profit_err,
            label=r'Avg Profit ($\pm$ $\sigma$)',
            color=COLORS, capsize=5)

    ax1.set_ylabel('Average Cumulative Profit')
    ax1.set_title('PPO Stability Comparison (Method 1 vs. Method 2)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.legend()

    plt.tight_layout()
    plt.savefig("static/comparison_ppo_vs_unstable_table.png")

    print("\n✅ Comparison complete. Results saved to:")
    print("  • static/comparison_ppo_vs_unstable.json")
    print("  • static/comparison_ppo_vs_unstable_table.png\n")
    print(json.dumps(results, indent=4))


if __name__ == "__main__":
    compare_models_for_report()
