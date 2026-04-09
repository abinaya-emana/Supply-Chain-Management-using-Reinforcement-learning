import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


class SupplyChainEnv(gym.Env):
    """Custom Environment for multi-SKU supply chain using simplified dataset."""

    metadata = {"render.modes": ["human"]}

    def __init__(self, csv_path="synthetic_supply_chain.csv", max_steps=30):
        super(SupplyChainEnv, self).__init__()
        self.data = pd.read_csv(csv_path)
        self.skus = self.data['SKU_ID'].unique()
        self.num_skus = len(self.skus)
        self.max_steps = max_steps

        # Action space: choose supplier quantity for each SKU
        self.action_space = spaces.Box(low=0, high=50, shape=(self.num_skus,), dtype=np.float32)

        # Observation space: inventory, demand, lead_time, unit_cost, unit_price for each SKU
        self.observation_space = spaces.Box(
            low=0, high=1000, shape=(self.num_skus, 5), dtype=np.float32
        )

        self.current_step = 0
        self.reset()

    def reset(self, **kwargs):
        self.current_step = 0
        # Initialize state: inventory, demand, lead_time, unit_cost, unit_price
        self.state = []
        for sku in self.skus:
            sku_data = self.data[self.data['SKU_ID'] == sku].iloc[0]
            self.state.append([
                sku_data['Inventory'],
                sku_data['Demand'],
                sku_data['Lead_Time'],
                sku_data['Unit_Cost'],
                sku_data['Unit_Price'],
            ])
        self.state = np.array(self.state, dtype=np.float32)
        return self.state, {}

    def step(self, action):
        """
        Perform one step in the environment.
        Fix: handle both scalar and vector 'action' inputs from SAC or VecEnv.
        """
        reward = 0
        self.current_step += 1
        action = np.array(action).flatten()
        action = np.clip(action, 0, 50)
        for i in range(len(self.skus)):
            inventory = self.state[i][0]
            demand = self.state[i][1]
            lead_time, unit_cost, unit_price = self.state[i][2], self.state[i][3], self.state[i][4]
            sales = min(inventory, demand)
            inventory -= sales
            reward += sales * unit_price - inventory * 0.1  # small holding cost
            # Safely handle actions for multiple SKUs
            order_qty = action[i] if i < len(action) else action[-1]
            inventory += order_qty
            self.state[i] = [inventory, demand, lead_time, unit_cost, unit_price]
        done = self.current_step >= self.max_steps
        return self._get_obs(), float(reward), done, False, {}
    def _get_obs(self):
        """Return observation in same format as state."""
        return np.array(self.state, dtype=np.float32)
    def render(self, mode="human"):
        for i, sku in enumerate(self.skus):
            print(f"{sku}: Inventory={self.state[i][0]:.1f}, Demand={self.state[i][1]:.1f}")
    def reset_custom(self, inventory, demand):
        """Manual reset for evaluation or testing."""
        self.current_step = 0
        self.inventory = np.array(inventory, dtype=np.float32)
        self.demand = np.array(demand, dtype=np.float32)
        return self._get_obs()
