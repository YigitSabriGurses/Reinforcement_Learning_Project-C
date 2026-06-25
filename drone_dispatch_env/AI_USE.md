# AI Usage Declaration

In accordance with academic integrity guidelines, we declare the use of AI assistants (Google Gemini) during the development of this project. AI was used as a supplementary tool, strictly guided by our architectural decisions.

**How AI was utilized:**
1. **Algorithmic Brainstorming:** Used to discuss the mathematical implications of the "Curse of Dimensionality" in Q-Learning and formulating the "Action-Centric Context" state representation.
2. **Data Manipulation:** Assisted in writing boilerplate code for saving/loading `.npz` and `.csv` files for the Offline RL dataset generation, ensuring strict adherence to the MDP tuple structure (State, Action, Reward, Next State, Done).
3. **Visualization:** Used to generate `matplotlib` code for plotting learning curves with rolling moving averages and standard deviation shading (as required for the $\ge3$ seeds requirement).

**What AI did NOT do:**
* AI was not used to blindly write the core logic; the hybrid heuristic+RL architecture was fundamentally designed by the team based on the Simulator Specification Document.
* AI did not run the simulations or gather the data; all training loops, hyperparameter tuning, and metric evaluations were executed manually on our local machines.