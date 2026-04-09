import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from env import SupplyChainEnv 
import os

# --- Configuration ---
PPO_MODEL_PATH = "../src/ppo_supply_chain_model.zip"
SAC_MODEL_PATH = "./sac_models/sac_supply_chain_model.zip" 
CSV_PATH = "../src/synthetic_supply_chain.csv"
NUM_EPISODES = 50 
NUM_STEPS = 30

def evaluate_model(model_class, model_path, episodes, steps):
    """Runs a model against the environment and returns average metrics."""
    env = DummyVecEnv([lambda: SupplyChainEnv(csv_path=CSV_PATH, max_steps=steps)])
    model = model_class.load(model_path, env=env)
    
    total_profits, total_costs = [], []

    for _ in range(episodes):
        obs = env.reset()
        episode_cost, episode_profit = 0, 0
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            
            # Note: Info structure depends on the exact env.step return, 
            # assuming info[0]['total_cost'] for simplicity in DummyVecEnv wrapper.
            episode_cost += info[0].get("total_cost", 0)
            episode_profit += info[0].get("profit", reward[0]) # Use profit from info if available
            
        total_costs.append(episode_cost)
        total_profits.append(episode_profit)
        
    return np.mean(total_costs), np.mean(total_profits), np.std(total_costs), np.std(total_profits)

def comparative_analysis():
    """Performs comparative analysis of PPO and SAC."""
    os.makedirs("static", exist_ok=True)
    
    # 1. Evaluate PPO (Policy Gradient)
    print("🔹 Evaluating PPO (Proposed Method 1)...")
    ppo_cost, ppo_profit, ppo_cost_std, ppo_profit_std = evaluate_model(PPO, PPO_MODEL_PATH, NUM_EPISODES, NUM_STEPS)
    
    # 2. Evaluate SAC (Value-Based/Entropy-Regularized)
    print("🔹 Evaluating SAC (Alternate Model)...")
    sac_cost, sac_profit, sac_cost_std, sac_profit_std = evaluate_model(SAC, SAC_MODEL_PATH, NUM_EPISODES, NUM_STEPS)

    # 3. Compile Results
    results = {
        "PPO Agent (Policy Gradient)": {
            "Avg. Profit": round(float(ppo_profit), 2),
            "Std. Dev. Profit": round(float(ppo_profit_std), 2),
            "Avg. Cost": round(float(ppo_cost), 2),
        },
        "SAC Agent (Value-Based/Double-Q)": {
            "Avg. Profit": round(float(sac_profit), 2),
            "Std. Dev. Profit": round(float(sac_profit_std), 2),
            "Avg. Cost": round(float(sac_cost), 2),
        }
    }
    
    print("\n✅ Comparative Analysis Results:")
    print(results)
    
    # 4. Plot Comparison
    labels = ["PPO Agent", "SAC Agent"]
    profits = [ppo_profit, sac_profit]
    profit_err = [ppo_profit_std, sac_profit_std]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x, profits, width, yerr=profit_err, label='Avg Profit', color='teal', capsize=5)
    ax.set_ylabel('Cumulative Profit')
    ax.set_title('Profit and Stability: PPO vs. SAC')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    plt.tight_layout()
    plt.savefig("static/ppo_sac_comparison.png")
    
    print("\n📊 Comparison plot saved as 'static/ppo_sac_comparison.png'")

if __name__ == "__main__":
    # Note: Requires both PPO and SAC models to be trained and saved first.
    # The SAC model path should be updated once sac_model.py is executed.
    comparative_analysis()