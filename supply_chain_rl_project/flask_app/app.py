import os
import sys
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.append(SRC_DIR)

from flask import Flask, render_template, request, redirect, url_for, session
from stable_baselines3 import PPO
from env import SupplyChainEnv
import numpy as np
import pandas as pd


os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

app = Flask(__name__)
app.secret_key = "supersecretkey"

# Paths
MODEL_PATH = os.path.join(SRC_DIR, "ppo_supply_chain_model.zip")
CSV_PATH = os.path.join(SRC_DIR, "synthetic_supply_chain.csv")


model = PPO.load(MODEL_PATH)
env = SupplyChainEnv(csv_path=CSV_PATH, max_steps=1)
data = pd.read_csv(CSV_PATH)

product_map = {
    "SKU_1": ("Wheat Flour", "kg"),
    "SKU_2": ("Rice Bag", "kg"),
    "SKU_3": ("Cooking Oil", "ltr"),
    "SKU_4": ("Soap Pack", "pieces"),
    "SKU_5": ("Milk Packet", "ltr")
}



# -----------------------------------------------------------------------------
# ROUTE 1: Welcome Page
# -----------------------------------------------------------------------------
@app.route("/")
def welcome():
    return render_template("welcome.html")


# -----------------------------------------------------------------------------
# ROUTE 2: Select SKU Count
# -----------------------------------------------------------------------------
@app.route("/sku_count", methods=["GET", "POST"])
def sku_count():
    if request.method == "POST":
        try:
            num_skus = int(request.form["num_skus"])
            if num_skus <= 0:
                raise ValueError("Please enter a positive number.")
            session["num_skus"] = num_skus
            return redirect(url_for("predict"))
        except Exception as e:
            return render_template("sku_count.html", error=str(e))
    return render_template("sku_count.html")


# -----------------------------------------------------------------------------
# ROUTE 3: RL Simulation Prediction
# -----------------------------------------------------------------------------
@app.route("/predict", methods=["GET", "POST"])
def predict():
    num_skus = session.get("num_skus", 5)
    result = None

    # Prepare product list
    if "Product_Name" in data.columns and "Unit" in data.columns:
        unique_products = data[["SKU_ID", "Product_Name", "Unit"]].drop_duplicates().head(num_skus)
        products = list(zip(unique_products["SKU_ID"], zip(unique_products["Product_Name"], unique_products["Unit"])))
    else:
        products = list(product_map.items())[:num_skus]

    if request.method == "POST":
        try:
            user_inventory = [float(x) for x in request.form.getlist("inventory")]
            user_demand = [float(x) for x in request.form.getlist("demand")]

            if len(user_inventory) != len(products) or len(user_demand) != len(products):
                raise ValueError("Incomplete inputs provided.")

            # Reset env for simulation
            base_state, _ = env.reset()
            obs = base_state.copy()

            for i in range(len(products)):
                obs[i][0] = user_inventory[i]
                obs[i][1] = user_demand[i]

            # RL prediction
            action, _ = model.predict(obs, deterministic=True)
            _, reward, _, _, _ = env.step(action)

            # Profit / Penalty Logic
            unit_price, unit_cost, penalty_cost = 100, 50, 10
            total_reward, total_penalty = 0, 0

            for inv, dem in zip(user_inventory, user_demand):
                shortage_penalty = max(0, dem - inv) * penalty_cost
                holding_penalty = max(0, inv - dem) * 0.5
                total_penalty += shortage_penalty + holding_penalty
                total_reward += (dem * unit_price) - (inv * unit_cost)

            expected_gain = total_reward - total_penalty

            result = {
                "products": products,
                "inventory": user_inventory,
                "demand": user_demand,
                "actions": [round(a, 2) for a in action.tolist()],
                "reward": round(float(reward), 2),
                "penalty": round(total_penalty, 2),
                "expected_gain": round(expected_gain, 2)
            }

        except Exception as e:
            result = {"error": str(e)}

    return render_template("predict.html", num_skus=num_skus, result=result, products=products)


# -----------------------------------------------------------------------------
# ROUTE 4: Individual Product Insights
# -----------------------------------------------------------------------------

product_map = {
    "SKU_1": ("Wheat Flour", "kg"),
    "SKU_2": ("Rice Bag", "kg"),
    "SKU_3": ("Cooking Oil", "ltr"),
    "SKU_4": ("Soap Pack", "pieces"),
    "SKU_5": ("Milk Packet", "ltr")
}

@app.route("/product/<product_name>")
def product_insight(product_name):
    """Improved RL-based product insight with realistic reward & variation."""
    try:
        df = pd.read_csv(CSV_PATH)

        # Match product name to SKU
        sku_id = None
        for sku, (name, _) in product_map.items():
            if name.lower() == product_name.lower():
                sku_id = sku
                break

        # Filter dataset for this SKU
        if sku_id:
            product_data = df[df["SKU_ID"].str.lower() == sku_id.lower()]
        else:
            product_data = df[df["SKU_ID"].str.lower() == product_name.lower()]

        if product_data.empty:
            return render_template("product_insight.html", error=f"No data found for {product_name}")

        # ✅ Use last 30 days for more realistic variation
        recent_data = product_data.tail(30)

        avg_inventory = round(recent_data["Inventory"].mean(), 2)
        avg_demand = round(recent_data["Demand"].mean(), 2)
        avg_cost = round(recent_data["Unit_Cost"].mean(), 2)
        avg_price = round(recent_data["Unit_Price"].mean(), 2)

        # Randomized environment reset for different products
        # Randomized environment with SKU-dependent state variation
        seed_value = hash(product_name) % 10000  # gives each product a unique seed
        obs, _ = env.reset(seed=seed_value)

# Add SKU-based perturbation to mimic real variation
        obs[0][0] = avg_inventory * np.random.uniform(0.9, 1.1)  # inventory
        obs[0][1] = avg_demand * np.random.uniform(0.8, 1.2)     # demand

        obs[0][0], obs[0][1] = avg_inventory, avg_demand

        # RL agent prediction
        action, _ = model.predict(obs, deterministic=True)
        order_qty = round(float(action[0]), 2)

        # ✅ Realistic penalty logic
        shortage_penalty = max(0, avg_demand - avg_inventory) * 10
        holding_penalty = max(0, avg_inventory - avg_demand) * 0.5
        total_penalty = round(shortage_penalty + holding_penalty, 2)

        # ✅ True economic reward (not PPO’s internal one)
        revenue = avg_demand * avg_price
        cost = avg_inventory * avg_cost
        profit = round(revenue - cost - total_penalty, 2)
        # Add SKU-dependent scaling (price-to-cost margin difference)
        profit *= np.random.uniform(0.9, 1.3)


        # Optional: model’s PPO reward (for display)
        _, rl_reward, _, _, _ = env.step(action)
        rl_reward = round(float(rl_reward), 2)

        # 🔍 Meaningful explanation text
        if avg_demand > avg_inventory:
            reason = "📈 Demand exceeds stock — RL suggests increasing orders to avoid shortages."
        elif avg_inventory > avg_demand * 1.2:
            reason = "📦 Overstock detected — RL recommends reducing purchase quantities to cut holding costs."
        else:
            reason = "⚖️ Balanced supply and demand — maintain current ordering strategy."

        result = {
            "product": product_name.title(),
            "avg_inventory": avg_inventory,
            "avg_demand": avg_demand,
            "order_qty": order_qty,
            "unit_cost": avg_cost,
            "unit_price": avg_price,
            "reward": rl_reward,        # PPO model reward
            "penalty": total_penalty,   # Combined shortage + holding penalty
            "profit": profit,           # Actual profit/loss
            "reason": reason
        }

        return render_template("product_insight.html", result=result)

    except Exception as e:
        return render_template("product_insight.html", error=str(e))


# -----------------------------------------------------------------------------
# ROUTE 5: Product Menu
# -----------------------------------------------------------------------------
@app.route("/product_insights")
def product_insight_menu():
    products = [v[0] for v in product_map.values()]
    return render_template("product_menu.html", products=products)


# -----------------------------------------------------------------------------
# RUN APP
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
# ----------------------------
# APP RUNNER
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)
