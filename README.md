# Reinforcement Learning for Autonomous Mobile Robots & Deep RL

**EE5130 – Artificial Intelligence and Machine Learning**
Department of Electrical and Electronic Engineering, University of Peradeniya

A hands-on comparison of **model-based planning** (Value Iteration, Policy Iteration) and **model-free learning** (tabular Q-Learning, Deep Q-Network) on the same stochastic robot-navigation task. The repository includes a fully worked Jupyter notebook, interactive browser demos that step through each algorithm line by line, a 38-page theory guide, and the presentation slides.

![Value iteration: optimal values, policy and convergence](assets/value_iteration.png)

---

## Contents

| Path | What it is |
|---|---|
| [`notebooks/RL_Autonomous_Mobile_Robots_and_DQN.ipynb`](notebooks/RL_Autonomous_Mobile_Robots_and_DQN.ipynb) | Main notebook: environment, all algorithms, evaluation and results |
| [`demos/`](demos/) | Interactive HTML walkthroughs (no install, open in any browser) |
| [`docs/RL_Theory_Guide_EE5130.pdf`](docs/RL_Theory_Guide_EE5130.pdf) | Theory guide: MDPs, Bellman equations, DP, Q-learning, DQN, evaluation, sim-to-real, exercises with solved problems |
| [`docs/Presentation.pdf`](docs/Presentation.pdf) | Slide deck summarising each part, plus a TurtleBot3 / ROS 2 / Gazebo DQN example |
| [`assets/`](assets/) | Figures exported from the notebook |
| `requirements.txt` | Python dependencies |

---

## The problem: GridRobot

A robot on a **6 × 6 grid** must drive from the start **S = (0,0)** to the goal **G = (5,5)** while avoiding **7 obstacle cells**.

<img src="assets/environment.png" width="340" alt="GridRobot environment">

| Property | Value |
|---|---|
| States | 36 grid cells (index `s = 6·y + x`) |
| Actions | 4 — Up ↑, Right →, Down ↓, Left ← |
| Wheel slip | With probability 0.1 the robot executes a random action instead of the one commanded |
| Episode limit | 50 steps |
| Discount γ | 0.95 |

| Event | Reward | Effect |
|---|---:|---|
| Reach the goal | **+10** | Episode ends |
| Normal step | **−1** | Encourages short paths |
| Bump into an obstacle | **−10** | Robot stays in place, episode continues |

**Reward-design note:** collisions are deliberately *non-terminal*. If a crash ended the episode, a struggling agent would learn to crash on purpose (≈ −11) rather than wander for 50 steps (≈ −50) — a classic case of reward hacking. The notebook also separates genuine **termination** (goal reached → no bootstrapping) from **truncation** (time limit → keep bootstrapping).

---

## Methods

| Part | Method | Needs the model P(s′\|s,a)? | Implemented with |
|---|---|---|---|
| 1 | GridRobot environment with a Gymnasium-style `reset()` / `step()` API | – | NumPy |
| 2.1 | **Value Iteration** — repeated Bellman optimality backups until Δ < 1e-6 | Yes | NumPy |
| 2.2 | **Policy Iteration** — policy evaluation ↔ greedy improvement until the policy is stable | Yes | NumPy |
| 3 | **Q-Learning** — tabular, ε-greedy (1.0 → 0.05), α = 0.2, 3000 episodes | No | NumPy |
| 4 | **Deep Q-Network** — 6 → 64 → 64 → 4 MLP, replay buffer (20k), target network (sync every 200 steps), Huber loss, Adam (lr 1e-3), 500 episodes | No | PyTorch |
| 5 | **Stable-Baselines3 DQN** on the same environment wrapped as a `gymnasium.Env` | No | Gymnasium, SB3 |
| 6 | **Evaluation** — 200 episodes per policy, 3 random seeds for Q-Learning and DQN | – | NumPy, pandas, Matplotlib |

All methods are different ways of solving the Bellman optimality equation:

$$V^*(s) = \max_a \sum_{s'} P(s' \mid s,a)\left[R(s,a,s') + \gamma V^*(s')\right]$$

Dynamic programming solves it exactly using the known model; Q-learning approximates it from sampled experience; DQN does the same with a neural network instead of a table. The DQN receives a 6-value "sensor" feature vector — normalised (x, y) position plus four binary *neighbour-is-blocked* flags — so what it learns in one cell generalises to similar cells.

---

## Results

Each final greedy policy was evaluated over 200 stochastic episodes (slip = 0.1). Q-Learning and DQN are mean ± std over 3 training seeds.

| Method | Mean reward ↑ | Success rate ↑ | Path length ↓ | Collisions / ep ↓ | Train time (s) |
|---|---:|---:|---:|---:|---:|
| Random policy (baseline) | −135.55 | 0.025 | 34.20 | 9.58 | – |
| Value Iteration (DP) | **−1.32** | **1.000** | **10.97** | **0.150** | 0.03 |
| Policy Iteration (DP) | **−1.32** | **1.000** | **10.97** | **0.150** | – |
| Q-Learning (3 seeds) | −2.08 ± 0.18 | 1.000 ± 0.000 | 11.25 ± 0.06 | 0.203 ± 0.025 | 0.64 |
| DQN, PyTorch (3 seeds) | −2.13 ± 0.21 | 1.000 ± 0.000 | 11.17 ± 0.04 | 0.218 ± 0.022 | 17.9 |
| Stable-Baselines3 DQN | −1.46 | 1.000 | 11.06 | 0.155 | 60.1 |

![Success rate before vs after training](assets/success_rate.png)

**Key observations**

- Value Iteration converges in **30 sweeps**; Policy Iteration reaches the **same optimal policy** in **5 improvement steps**.
- Every trained method reaches the goal in **100 %** of evaluation episodes, against **2.5 %** for a random policy.
- The DP policy is the optimal reference. Q-Learning, custom DQN and SB3 DQN all come close to it, with slightly longer paths and a few more collisions.
- Model-free methods pay for not knowing the model: Q-Learning needs thousands of episodes, and DQN needs far more compute per episode.

> Exact numbers can vary slightly between machines and library versions. Results are saved to `data/rl_comparison_results.csv` when the notebook runs.

| Q-Learning | DQN |
|---|---|
| ![Q-learning policy and learning curve](assets/q_learning.png) | ![DQN policy, reward and loss](assets/dqn.png) |

---

## Interactive demos

The `demos/` folder contains self-contained HTML pages that re-implement each algorithm in JavaScript and run it **one line of code at a time**. The current line is highlighted, the grid updates live, and you can see the numbers behind every update.

| Demo | What you can watch |
|---|---|
| [`value_iteration.html`](demos/value_iteration.html) | Bellman backup per state, Q(s,a) bars, δ per sweep, final greedy path |
| [`policy_iteration.html`](demos/policy_iteration.html) | Policy evaluation sweeps, which cells change on improvement, effect of γ on convergence |
| [`q_learning.html`](demos/q_learning.html) | ε-greedy choice, wheel slip, TD target and Q-table update, learning curve |
| [`dqn.html`](demos/dqn.html) | A real 6→64→64→4 network trained in the browser: replay buffer, minibatch targets, loss, target-network sync, live activations |

Open any file directly in a browser, or enable **GitHub Pages** (Settings → Pages → deploy from `main`) and visit `https://<username>.github.io/<repo>/demos/dqn.html`.

> The browser DQN uses a simplified position-based feature vector, so its numbers differ slightly from the notebook's DQN.

---

## Getting started

```bash
git clone https://github.com/<username>/<repo>.git
cd <repo>
pip install -r requirements.txt
jupyter notebook notebooks/RL_Autonomous_Mobile_Robots_and_DQN.ipynb
```

Or open the notebook in **Google Colab**. The first cell installs `gymnasium` and `stable-baselines3` automatically if they are missing.

Training runs on a CPU: Q-Learning takes under a second, the custom DQN about 20 s, and SB3 DQN about 1 minute. The full multi-seed evaluation takes a few minutes.

---

## From grid world to a real robot

The slides end with a **TurtleBot3 example** (ROS 2 Humble + Gazebo) that applies the same DQN workflow to a simulated robot with LiDAR sensing, following the [ROBOTIS TurtleBot3 Machine Learning guide](https://docs.robotis.com/docs/systems/turtlebot3/machine_learning/). The recommended workflow:

**grid world / Gazebo → define states, actions and rewards → train in simulation → evaluate over several seeds → transfer to the physical robot with safety checks.**

Real deployment must account for sensor noise, wheel slip, actuator limits and differences between simulation and reality.

---

## Exercises

1. **More uncertainty:** set `slip = 0.3`. How does the optimal policy change to reduce collision risk?
2. **Obstacle-proximity cost:** add −0.5 for being next to an obstacle and compare the resulting paths.
3. **PPO:** train a Stable-Baselines3 PPO agent and compare it with DQN.
4. **Robustness:** evaluate each method across more seeds and compare reward, success rate, path length and collisions.

Guidance and theory for each exercise are in Section 9 of the [theory guide](docs/RL_Theory_Guide_EE5130.pdf).

---

## Summary

| | Dynamic Programming | Q-Learning | DQN |
|---|---|---|---|
| Needs transition model? | **Yes** | No | No |
| State space | Small, discrete | Small, discrete (table) | Large or continuous (neural network) |
| Data needed | None (uses the model) | Many episodes | Replay buffer and target network for stability |
| Optimality | Optimal for a correct model | Converges under suitable conditions | No general guarantee; sensitive to seeds and hyperparameters |

---

## References

- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- [Gymnasium](https://gymnasium.farama.org/) · [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) · [PyTorch](https://pytorch.org/)

---

## Authors

Prepared for **EE5130 – Artificial Intelligence and Machine Learning**, University of Peradeniya.
<!-- Add your names / registration numbers here -->

## License

<!-- Choose a license (e.g. MIT for code, CC BY 4.0 for the guide and slides) and add a LICENSE file. -->
