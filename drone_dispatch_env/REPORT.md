### 3. Role C: Model-Based Planning (Dyna-Q) for Charging and Repositioning

#### 3.1. Design Philosophy & Action-Centric Context
The primary challenge in the drone dispatch simulation is the extreme state-space explosion (Curse of Dimensionality) if the positions and battery levels of all 8 drones and all orders are tracked globally. To create an efficient and trainable Dyna-Q agent, I designed a hybrid Action-Centric Context approach.

Instead of mapping the entire global state, the agent extracts a highly compressed context specific to the evaluated action. Furthermore, to adhere to the role specification (Role C focuses on charging/repositioning), I utilized a heuristic filter: the agent only evaluates the closest available order (using Manhattan distance) alongside the "charge" and "noop" actions.

The Q-table states were discretized into three core features:
* **Battery Level:** Binned into Low (<20%), Medium (<60%), and High.
* **Distance:** Binned into Close, Medium, and Far.
* **Urgency (Order Age):** Binned into Relaxed, Medium, and Critical.

By adding "Urgency" to the context, the agent learned to balance the risk of battery depletion against the severe penalty of order timeouts.

#### 3.2. Learning Stability (Multi-Seed Evaluation)
To ensure the agent's performance was not the result of a single lucky seed, the model was trained across three distinct random seeds (42, 1337, 2026) for 1500 episodes each.

![Learning Curve](logs/learning_curve.png)

**Curve Analysis:** The graph displays the moving average of the total reward, complete with a shaded region representing +/- 1 standard deviation. In the initial exploration phase (high epsilon), the agent incurs heavy penalties due to frequent battery depletion events (-50 penalty) and dropped orders. However, as the Q-table matures, the variance strictly narrows, and the agent converges to a stable, highly profitable policy across all parallel universes (seeds), proving the robustness of the state-space representation.

#### 3.3. Ablation Study: Impact of Dyna Planning Steps ($n$)
To isolate the impact of model-based acceleration on learning efficiency, an ablation study was conducted on the Dyna-Q planning steps parameter ($n$). The agent was trained under three isolated conditions: $n=0$ (pure model-free Q-learning), $n=5$, and $n=10$.

![Ablation Curve](logs/ablation_curve.png)

**Analysis:** The pure Q-learning baseline ($n=0$) struggles to escape the negative reward zone due to sample inefficiency; it only learns when it directly interacts with the environment. Conversely, as $n$ increases, learning speed dramatically improves. The $n=10$ model leverages the learned transition model to simulate 10 background experiences for every physical step taken. This effectively prevents catastrophic battery depletions much earlier in the training lifecycle, demonstrating the necessity of model-based planning in highly penalized stochastic environments.

#### 3.4. Final Evaluation vs. Baselines
The fully trained Dyna-Q agent ($n=10$) was evaluated on unseen test seeds (0, 1, 2) against the provided built-in baseline.

| Metric | Role C: Dyna-Q Agent | Baseline: Greedy Nearest |
| :--- | :--- | :--- |
| **Cost per Order** | 1.0435 | 4.5700 |
| **Success Rate** | 0.9529 (95.3%) | 0.8549 (85.5%) |
| **Depletion Events** | 0.0000 | 4.0000 |

**Conclusion:** The Dyna-Q agent achieved a superior `cost_per_order` metric. By delegating routing to a heuristic and strictly using RL for charging/repositioning, the agent eliminated all depletion events (0 crashes) while significantly increasing the delivery success rate to over 95%.