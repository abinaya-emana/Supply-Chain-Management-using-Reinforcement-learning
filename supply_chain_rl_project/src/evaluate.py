# # from stable_baselines3 import PPO
# # from env import SupplyChainEnv
# # import matplotlib.pyplot as plt
# # import numpy as np
# # import json

# # def evaluate_model():
# #     model = PPO.load("ppo_supplychain")
# #     env = SupplyChainEnv()

# #     rewards = []
# #     costs = []
# #     profits = []
# #     supplier_count = [0, 0, 0]

# #     obs, _ = env.reset()
# #     for step in range(50):
# #         action, _ = model.predict(obs)
# #         obs, reward, done, _, info = env.step(action)

# #         rewards.append(reward)
# #         costs.append(info["total_cost"])
# #         profits.append(info["profit"])
# #         supplier_count[action] += 1

# #         if done:
# #             break

# #     # 📈 Reward Curve
# #     plt.figure()
# #     plt.plot(rewards)
# #     plt.title("Reward Curve")
# #     plt.xlabel("Steps")
# #     plt.ylabel("Reward")
# #     plt.savefig("static/reward_curve.png")

# #     # 📉 Cost Trend
# #     plt.figure()
# #     plt.plot(costs)
# #     plt.title("Total Cost per Step")
# #     plt.xlabel("Steps")
# #     plt.ylabel("Cost")
# #     plt.savefig("static/cost_trend.png")

# #     # 🚚 Supplier Choice Graph
# #     plt.figure()
# #     suppliers = ["Supplier 1", "Supplier 2", "Supplier 3"]
# #     plt.bar(suppliers, supplier_count)
# #     plt.title("Supplier Selection Frequency")
# #     plt.savefig("static/supplier_choices.png")

# #     avg_cost = np.mean(costs)
# #     avg_profit = np.mean(profits)

# #     results = {
# #         "avg_cost": round(float(avg_cost), 2),
# #         "avg_profit": round(float(avg_profit), 2),
# #         "supplier_usage": supplier_count
# #     }

# #     with open("static/results.json", "w") as f:
# #         json.dump(results, f)

# #     print("✅ Evaluation complete. Results and charts saved.")

# # if __name__ == "__main__":
# #     evaluate_model()

# from stable_baselines3 import PPO
# from env import SupplyChainEnv
# import matplotlib.pyplot as plt
# import numpy as np
# import os

# def evaluate_model():
#     model = PPO.load("models/ppo_supplychain")
#     env = SupplyChainEnv()

#     rewards, costs, profits = [], [], []
#     supplier_count = [0, 0, 0]

#     obs, _ = env.reset()
#     for step in range(env.max_steps):
#         action, _ = model.predict(obs, deterministic=True)
#         obs, reward, done, _, info = env.step(action)

#         rewards.append(reward)
#         costs.append(info["total_cost"])
#         profits.append(info["profit"])
#         supplier_count[action] += 1

#         if done:
#             break

#     os.makedirs("static", exist_ok=True)

#     # Reward curve
#     plt.figure()
#     plt.plot(rewards)
#     plt.title("Reward Curve")
#     plt.xlabel("Step")
#     plt.ylabel("Reward")
#     plt.savefig("static/reward_curve.png")

#     # Cost trend
#     plt.figure()
#     plt.plot(costs)
#     plt.title("Cost Trend Over Steps")
#     plt.xlabel("Step")
#     plt.ylabel("Total Cost")
#     plt.savefig("static/cost_trend.png")

#     # Supplier usage
#     plt.figure()
#     suppliers = ["S1", "S2", "S3"]
#     plt.bar(suppliers, supplier_count)
#     plt.title("Supplier Selection Frequency")
#     plt.ylabel("Count")
#     plt.savefig("static/supplier_choices.png")

#     avg_cost = np.mean(costs)
#     avg_profit = np.mean(profits)

#     print("\n✅ Evaluation Complete!")
#     print(f"Average Cost: {avg_cost:.2f}")
#     print(f"Average Profit: {avg_profit:.2f}")
#     print(f"Supplier Usage: {supplier_count}")

# if __name__ == "__main__":
#     evaluate_model()
# evaluate.py
# import numpy as np
# import matplotlib.pyplot as plt
# from stable_baselines3 import PPO
# from stable_baselines3.common.vec_env import DummyVecEnv
# from env import SupplyChainEnv

# # -----------------------------
# # CONFIG
# # -----------------------------
# model_path = "../ppo_supply_chain_model.zip"
# csv_path = "../synthetic_supply_chain.csv"
# num_steps = 30  # number of simulation steps

# # -----------------------------
# # CREATE ENVIRONMENT
# # -----------------------------
# env = DummyVecEnv([lambda: SupplyChainEnv(csv_path=csv_path, max_steps=num_steps)])

# # -----------------------------
# # LOAD TRAINED MODEL
# # -----------------------------
# model = PPO.load(model_path)

# # -----------------------------
# # EVALUATE MODEL
# # -----------------------------
# obs = env.reset()
# total_profit = 0
# inventory_history = []
# profit_history = []

# print("🔹 Evaluating trained PPO agent...\n")

# for step in range(num_steps):
#     action, _ = model.predict(obs)
#     obs, reward, done, info = env.step(action)  # <- classic Gym returns 4 values
#     total_profit += reward[0]

#     # Extract inventory and demand
#     inventory = obs[0][:env.envs[0].num_skus]
#     demand = obs[0][env.envs[0].num_skus:2*env.envs[0].num_skus]

#     inventory_history.append(inventory.copy())
#     profit_history.append(reward[0])

#     # Print step info
#     print(f"Step {step+1}")
#     for i, (inv, dem) in enumerate(zip(inventory, demand)):
#         print(f"  SKU_{i+1}: Inventory={inv:.1f}, Demand={dem:.1f}")
#     print(f"  Step reward: {reward[0]:.2f}\n")

#     if done:
#         break

# print(f"✅ Total profit for {num_steps} steps: {total_profit:.2f}")

# # -----------------------------
# # PLOT RESULTS
# # -----------------------------
# inventory_history = np.array(inventory_history)
# profit_history = np.array(profit_history)

# plt.figure(figsize=(12, 5))

# # Inventory over time
# for i in range(env.envs[0].num_skus):
#     plt.plot(inventory_history[:, i], label=f'SKU_{i+1} Inventory')
# plt.xlabel("Step")
# plt.ylabel("Inventory Level")
# plt.title("Inventory Levels per SKU over Time")
# plt.legend()
# plt.grid(True)
# plt.show()

# # Profit over time
# plt.figure(figsize=(8, 4))
# plt.plot(profit_history, marker='o')
# plt.xlabel("Step")
# plt.ylabel("Step Profit")
# plt.title("Profit per Step")
# plt.grid(True)
# plt.show()

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from env import SupplyChainEnv
import os

# -----------------------------
# CONFIG
# -----------------------------
model_path = "../src/ppo_supply_chain_model.zip"
csv_path = "../src/synthetic_supply_chain.csv"
num_steps = 30  # number of simulation steps

# -----------------------------
# CREATE ENVIRONMENT
# -----------------------------
env = DummyVecEnv([lambda: SupplyChainEnv(csv_path=csv_path, max_steps=num_steps)])

# -----------------------------
# LOAD TRAINED MODEL
# -----------------------------
model = PPO.load(model_path)

# -----------------------------
# EVALUATE MODEL
# -----------------------------
obs = env.reset()
total_profit = 0
inventory_history = []
profit_history = []

print("🔹 Evaluating trained PPO agent...\n")

for step in range(num_steps):
    action, _ = model.predict(obs)
    obs, reward, done, info = env.step(action)
    total_profit += reward[0]

    # Extract inventory and demand
    inventory = obs[0][:env.envs[0].num_skus]
    demand = obs[0][env.envs[0].num_skus:2*env.envs[0].num_skus]

    inventory_history.append(inventory.copy())
    profit_history.append(reward[0])

    # Print step info
    print(f"Step {step+1}")
    for i, (inv, dem) in enumerate(zip(inventory, demand)):
        print(f"  SKU_{i+1}: Inventory={inv:.1f}, Demand={dem:.1f}")
    print(f"  Step reward: {reward[0]:.2f}\n")

    if done:
        break

print(f"✅ Total profit for {num_steps} steps: {total_profit:.2f}")

# -----------------------------
# PLOT RESULTS
# -----------------------------
inventory_history = np.array(inventory_history)
profit_history = np.array(profit_history)

# 1️⃣ Inventory Plot
plt.figure(figsize=(12, 5))
for i in range(env.envs[0].num_skus):
    plt.plot(inventory_history[:, i], label=f'SKU_{i+1} Inventory')
plt.xlabel("Step")
plt.ylabel("Inventory Level")
plt.title("Inventory Levels per SKU over Time")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("inventory_plot.png")
plt.show()

# 2️⃣ Profit Plot
plt.figure(figsize=(8, 4))
plt.plot(profit_history, marker='o')
plt.xlabel("Step")
plt.ylabel("Step Profit")
plt.title("Profit per Step")
plt.grid(True)
plt.tight_layout()
plt.savefig("profit_plot.png")
plt.show()

print("\n📊 Plots saved successfully as 'inventory_plot.png' and 'profit_plot.png'")
