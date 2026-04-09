# Supply Chain Optimization using Reinforcement Learning

## Overview
This project develops an intelligent supply chain optimization system using Reinforcement Learning (RL) to handle dynamic and uncertain environments.

It models a multi-SKU supply chain and trains RL agents to optimize:
- Inventory replenishment
- Ordering strategies
- Cost efficiency

The system adapts to demand variability, supplier delays, and cost fluctuations to maximize profit and maintain inventory stability.

---

## Problem Statement
Traditional supply chain systems:
- Fail under uncertain demand and supply variability
- Rely on static rules and manual decisions
- Lack adaptability and scalability

This project introduces a data-driven RL-based solution for autonomous decision-making.

---

## Objectives
- Build a custom RL environment simulating real-world supply chain dynamics
- Train and compare PPO and A2C algorithms
- Optimize profit, inventory balance, and demand satisfaction
- Analyze performance using visualizations and metrics

---

## System Architecture
As shown in the architecture diagram (see presentation page 12) :contentReference[oaicite:0]{index=0}:

Pipeline:
1. Synthetic Dataset (demand, cost, lead time simulation)
2. Custom Gym Environment (SupplyChainEnv)
3. RL Agent (PPO / A2C)
4. Training & Policy Optimization
5. Evaluation & Visualization

---

## Dataset
- Type: Synthetic (self-generated)
- Features:
  - Demand (multi-SKU)
  - Inventory levels
  - Lead time
  - Ordering, holding, and penalty costs

This allows controlled experimentation under stochastic conditions.

---

## Models Used

### 1. Proximal Policy Optimization (PPO)
- Stable policy updates using clipping
- Handles continuous decision spaces effectively
- Better convergence and stability

### 2. Advantage Actor-Critic (A2C)
- Faster training baseline
- Balances exploration and exploitation

---

## Reward Function
Reward = Revenue
- Ordering Cost
- Holding Cost
- Shortage Penalty
- Transport Cost

---

## Results

### Key Findings (from final evaluation) :contentReference[oaicite:1]{index=1}:

- **PPO Total Profit ≈ 9516**
- **A2C Total Profit ≈ 8714**
- PPO shows:
  - Higher profit
  - Better inventory stability
  - Smoother learning curve

### Observations:
- From the profit graph (page 14), PPO stabilizes faster
- From comparison charts (page 15):
  - Higher average reward
  - Lower inventory variance
  - Slightly better execution efficiency

---

## Evaluation Metrics
- Total Profit
- Average Reward per Step
- Inventory Variance
- Execution Time
- Demand Satisfaction

---

## Tech Stack
- Python 3.10+
- stable-baselines3
- Gymnasium
- NumPy
- Matplotlib
