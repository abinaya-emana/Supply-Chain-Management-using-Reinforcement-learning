import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Config
num_skus = 5
num_days = 365
start_date = datetime(2025, 1, 1)

sku_ids = [f'SKU_{i+1}' for i in range(num_skus)]
rows = []

np.random.seed(42)  # for reproducibility

for day in range(num_days):
    date = start_date + timedelta(days=day)
    for sku in sku_ids:
        inventory = np.random.randint(20, 100)
        demand = np.random.randint(5, 30)
        lead_time = np.random.randint(1, 5)
        unit_cost = np.random.randint(5, 15)
        unit_price = unit_cost + np.random.randint(5, 10)
        rows.append([date.strftime("%Y-%m-%d"), sku, inventory, demand, lead_time, unit_cost, unit_price])

# Create DataFrame
df = pd.DataFrame(rows, columns=['Date', 'SKU_ID', 'Inventory', 'Demand', 'Lead_Time', 'Unit_Cost', 'Unit_Price'])

# Save CSV
df.to_csv('../synthetic_supply_chain.csv', index=False)
print("Synthetic dataset created: synthetic_supply_chain.csv")
