<p float="left">
    <img src="data/img/icon_kit.png" width="10%" hspace="20"/>
</p>

[![Python](https://img.shields.io/badge/Python-3.9.18-blue?logo=python)](https://www.python.org/downloads/release/python-3918/)
[![License](https://img.shields.io/badge/License-MIT-green?logo=opensource)](./LICENSE)
[![Code Style](https://img.shields.io/badge/Code%20Style-black-000000.svg?logo=python)](https://github.com/psf/black)
[![DOI](https://img.shields.io/badge/DOI-10.1145%2F3777518.3777526-orange?logo=doi)](https://doi.org/10.1145/3777518.3777526)

<h1 align="center">Multi-Objective Reinforcement Learning with Shielding for Control and Safety in Power Grids</h1>

**⚠️ Note**: _Last update on 04.12.2026_

This repository contains the Python implementation of our paper: **Multi-Objective
Reinforcement Learning with Shielding for Control and Safety in Power Grids**.
It simulates a low-voltage grid that includes the control of photovoltaic (PV) inverters,
battery energy storage system (BES) inverters, battery electric vehicle (BEV) chargers,
and heat pumps (HP). Several generation and load profiles as well as dynamic EPEX spot
market prices are included.

## 1. Introduction

<details>
  <summary>Click to expand/collapse</summary>

### **1.1 Description**

The environment is developed using the
**[Gymnasium](https://github.com/Farama-Foundation/Gymnasium)** library, and integrates
the **[stable-baselines3](https://github.com/DLR-RM/stable-baselines3)** and
**[stable-baselines3-contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)**
libraries for reinforcement learning. Multi-objective environments are built with
**[MO-Gymnasium](https://github.com/Farama-Foundation/MO-Gymnasium)**, using MORL
algorithms from **[MORL-Baselines](https://github.com/LucasAlegre/morl-baselines)**
library.

The following environments (problem settings) are available:

- **eGridLV-household-economic-v0**: Single household scenario including PV, BES, EV,
  and HP with dynamic market prices. Optimizing for economic cost and BEV charge
  flexibility.
- **eGridLV-feeder-economic-v0**: Multi-household feeder grid with bus nodes, each
  including different PV, BES, EV, and HP components. Optimizing for economic cost and
  BEV charge flexibility.
- **eGridLV-feeder-voltage-v0**: Multi-household feeder grid with bus nodes, each
  including different PV, BES, EV, and HP components. Optimizing for voltage stability
  through reactive power control.
- **eGridLV-feeder-v0**: Multi-household feeder grid with bus nodes, each including
  different PV, BES, EV, and HP components. Optimizing for economic cost, BEV
  flexibility, voltage stability, and transformer/line loading.
- All environments are also available in **"mo-eGridLV-[...]"** version, which
  implements the mo-Gym interface for multi-objective RL (MORL) optimization, returning
  a vector of rewards.

<p align="center">
  <img src="data/img/egridlvgym_environment.png" width="30%">
</p>
<p align="center"><strong>Fig. 1:</strong> Visualization of the eGridLVGym with single- and multi-objective environment versions.</p>

#### Key Features

- **Partially Observable Environment**: The agent cannot fully observe the grid state
  but instead receives partial information through noisy sensors (i.e., measurements).
  These include noisy short-term predictions for PV generation, static loads, and market
  prices.
- **Multi-Objective Optimization**: The agent optimizes for several conflicting
  objectives simultaneously to balance trade-offs between cost minimization, grid
  stability, and efficiency, while also incorporating penalties for soft constraint
  violations. These objectives are combined into a single reward function for
  single-objective (SORL) environments, or returned as a vector for multi-objective
  (MORL) environments. Since December 2026 the voltage term of `feeder-combined` is
  weighted by 5 (`voltage_scaling`) and the heat pump penalty by 20 (`hp_penalty_scaling`),
  so that both have about the mean size of the loading term; `voltage_scaling=1` and
  `hp_penalty_scaling=1` give the original reward.
- **Power Flow Calculation**: The environment contains a power flow simulation
  (PandaPower) to model the grid's electrical behavior, including voltage, component
  loading, and line losses. This allows detailed analysis of grid constraints and
  stability.
- **Customizable Observation and Action Spaces**: The environment provides different
  observation and action spaces for each use case. The action space contains active
  power (P) and reactive power (Q) control setpoints of DERs, with a total dimension
  that depends on the number and type of controllable devices (e.g., energy storage, EV
  charging, or PV control).
- **Reinforcement Learning Algorithms**: The environment supports a wide variety of
  advanced reinforcement learning algorithms, supporting MORL and SORL to explore
  optimal control strategies in this complex, multi-objective, partially observable
  setting. Additional rule-based controllers are available as a baseline comparison.

</details>

## **2. Installation and Environment Setup**

<details>
<summary>Click to expand/collapse</summary>

1. **Clone this repository**:

   ```bash
   git clone https://github.com/KIT-IAI/eGridLVGym
   ```

   Set up either a SORL or MORL environment, depending on your use case:

   ##### SORL Setup:

   ```bash
   python3.9 -m venv SORL_ENV
   source SORL_ENV/bin/activate
   pip install --upgrade pip
   ```

   ```bash
   cd ~/eGridLVGym
   pip install -r requirements_sorl.txt
   pip uninstall egridlv-gym -y
   pip install -e .
   ```

   ##### MORL Setup:

   ```bash
   python3.9 -m venv MORL_ENV
   source MORL_ENV/bin/activate
   pip install --upgrade pip
   ```

   ```bash
   cd eGridLVGym
   pip install -r requirements_morl.txt
   pip install ./egridlv_gym
   ```

   Depending on your CUDA version, you might need another version of PyTorch. During
   development the following version was used: `torch==2.5.1+cu121`, available at:

   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```

1. **Quick Start**:

   Train a model using **[stable-baselines3](https://github.com/DLR-RM/stable-baselines3)** on a
   vectorized environment:

   ```python
   from stable_baselines3.common.env_util import make_vec_env
   from stable_baselines3 import SAC

   import egridlv_gym

   env = make_vec_env(
       "egridlv_gym:eGridLV-household-economic-v0",
       n_envs=4,
       seed=0,
       env_kwargs={"render_mode": None},
   )

   model = SAC(
       "MlpPolicy",
       env,
       verbose=1,
       stats_window_size=10,
       learning_starts=96,
       use_sde=True,
   )

   # Train the model for 1000 episodes (this may take a while)
   model.learn(total_timesteps=672 * 1000)

   model.save("sac_eGridLV-household-economic-v0")

   # Runs the trained model for one episode, this will produce no output
   vec_env = model.get_env()
   obs = vec_env.reset()
   for i in range(672):
       action, _state = model.predict(obs, deterministic=True)
       obs, reward, done, info = vec_env.step(action)

   ```

   </details>

## **3. Command-line Arguments**

<details>
<summary>Click to expand/collapse</summary>

#### **3.1 Training Scripts**

To train a SORL algorithm, use the **[train.py](train.py)** script, with the following
arguments:

| Argument                | Type  | Default Value    | Choices                                                                      | Help                                                      |
| ----------------------- | ----- | ---------------- | ---------------------------------------------------------------------------- | --------------------------------------------------------- |
| `--algorithm`           | str   | `ppo`            | `ppo`, `ppo_tuned`, `sac`, `ddpg`, `td3`, `a2c`, `tqc`, `trpo`, `recurrent_ppo` | The RL algorithm (from stable_baselines3 or sb3_contrib). |
| `--episodes`            | int   | `10`             | integer                                                                      | Number of episodes to train for (8000 in the paper).      |
| `--num-envs`            | int   | `4`              | integer                                                                      | Number of environments to run in parallel.                |
| `--usecase`             | str   | `household-economic` | `household-economic`, `feeder-economic`, `feeder-voltage`, `feeder-combined` | The use case to train on.                             |
| `--seed`                | int   | required         | `0`–`inf`                                                                    | Run seed: algorithm and training environments (seed + env index). |
| `--eval-freq`           | int   | `500`            |                                                                              | Validation interval in episodes; each validation runs the 30 validation episodes without exploration and keeps `best_model` (highest mean reward) and `best_model_realprice` (score with the real price). |
| `--curtailment-scaling` | float | `1.0`            | Float                                                                        | Scaling factor for the curtailment reward.                |
| `--reward-variant`      | str   | `default`        | `default`, `qu`, `band`, `band_q`, `default_q`, `default_qu`, `default_qut`, `l1_qu`, `bowl_qu`, `hinge_qu`, `step_qu`, `count_qu`, `bowl_qu_l10`, `l1_qu_l10`, `default_l10` | Reward variant: `default` is the original reward; `feeder-combined`: `qu` (voltage term only outside the Q(U) dead band 0.97-1.03 p.u., line term above 80 %, PV reactive power cost); `feeder-voltage`: `band`, `band_q`, `qu`, `default_q` (default voltage term + PV reactive power cost), `default_qu` (+ line term), `default_qut` (+ transformer term above 80 %) and the penalty shapes `l1_qu`, `bowl_qu`, `hinge_qu`, `step_qu`, `count_qu`; `*_l10`: line term weighted by 10. |
| `--pv-scaling`          | float | `1.0`            | Float                                                                        | Factor on all PV profiles for training and validation (e.g. `1.5`); the normalization of the PV observation is unchanged. |
| `--run-name`            | str   | use case         | string                                                                       | Folder name under `models/` and `results/`, so that runs with different settings do not overwrite each other. |

The monitor files of the training and of the periodic evaluation (`<run>/train_env_logs/`, `<run>/eval_env_logs/`)
contain one row per episode with the episode reward and, since November 2026, physical quantities of the episode:
energy cost at the transformer, steps with transformer or line loading above 100 %, steps outside the voltage band,
extreme values, the state of charge of the vehicles at departure and the sums of the reward terms
(`utils/episode_kpi_wrapper.py`).

##### **3.1a Example Training - Using Command Line**:

```bash
python train.py --algorithm sac --episodes 8000 --num-envs 4 --usecase feeder-combined --seed 42
```

##### **3.1b Example Training - Using SLURM**:

```bash
chmod +x slurm_scripts/run_training.sh
sbatch ./slurm_scripts/run_training.sh sac 8000 4 feeder-combined
```

#### **3.2 Evaluation Scripts**:

To evaluate a trained model, use the **[evaluation.py](evaluation.py)** script, with the
following arguments:

| Argument                         | Type | Default Value                                  | Choices                                                                                                                     | Help                                                                                   |
| -------------------------------- | ---- | ---------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `--algorithm`                    | str  | `ppo`                                          | `ppo`, `ppo_tuned`, `sac`, `td3`, `ddpg`, `a2c`, `tqc`, `trpo`, `recurrent_ppo`, `sac_curtailment_scaled`, `td3_curtailment_scaled`, `tqc_curtailment_scaled`, `baseline`, `baseline_price_window`, `baseline_voltage` | RL algorithm to evaluate (from stable_baselines3, sb3_contrib, or rule-based control). |
| `--envs`                         | int  | `4`                                            | `1`,`2`,`3`,`4`                                                                                                             | Not used any more: the evaluation runs one environment. |
| `--no-normalization`             | bool | `False`                                        | `True`, `False`                                                                                                             | Disable environment normalization (useful for rule-based controllers).                 |
| `--usecase`                      | str  | `feeder-combined`                              | `household-economic`, `feeder-economic`, `feeder-voltage`, `feeder-combined`                                                | The use case to evaluate.                                                              |
| `--obs-space`                    | str  | `box`                                          | `box`, `dict`                                                                                                               | Observation space: `box` (default) or `dict` (e.g., for RBC).                          |
| `--folder`                       | str  | `./models/feeder-combined/best_a2c/best_model` | `Path`                                                                                                                      | Optional path to the model folder.                                                     |
| `--seed`                         | int  | `58`                                           | `0`–`inf`                                                                                                                   | Base seed: test episode e (0 to 29) uses seed + e. |
| `--enable_shielding`             | bool | `False`                                        | `True`, `False`                                                                                                             | Enable reactive power control (shielding).                                             |
| `--enforce_hard_grid_constraint` | bool | `False`                                        | `True`, `False`                                                                                                             | Enforce critical grid constraints (e.g., transformer load).                            |

##### **3.2a Evaluation Scripts - Using Command Line**:

```bash
python evaluation.py --algorithm ddpg --envs 4 --usecase feeder-combined --folder ./models/feeder-combined/best_ddpg/best_model.zip --seed 64
python evaluation.py --algorithm ddpg --envs 4 --usecase feeder-combined --folder ./models/feeder-combined/best_ddpg/best_model.zip --enforce_hard_grid_constraint --seed 64
python evaluation.py --algorithm ddpg --envs 4 --usecase feeder-combined --folder ./models/feeder-economic/best_ddpg/best_model.zip  --enable_shielding --seed 64
python evaluation.py --algorithm ddpg --envs 4 --usecase feeder-combined --folder ./models/feeder-economic/best_ddpg/best_model.zip  --enable_shielding --enforce_hard_grid_constraint --seed 64
```

##### **3.2b Evaluation Scripts - Using SLURM**:

```bash
chmod +x slurm_scripts/run_evaluation.sh
slurm_scripts/run_evaluation.sh a2c 4 feeder-combined
```

#### **Multi-Objective Training and Evaluation**:

For multi-objective training and evaluation, use the **[train_mo.py](train_mo.py)** and
**[evaluation_mo.py](evaluation_mo.py)** scripts, respectively. As morl-baselines
currently does not support parallel environments, the number of environments is set to
1\. The logging follows a different format; logging to wandb is optional (`--wandb_log`, requires a wandb
account). If you want to use it with the SLURM scripts, please edit `slurm_scripts/run_mo_training.sh` and
`slurm_scripts/run_mo_evaluation.sh` accordingly with your API key. Currently only CAPQL
is supported for multi-objective training; to add other models edit the `train_mo.py`
script.

</details>

<h2>Citation &#128221;</h2>
<p>
If you use this framework in your research, please consider citing our paper &#128221; and giving the repository a star &#11088;:
</p>

```bibtex
@article{demirel2025,
    author = {Gökhan Demirel and Simon Grafenhorst and Jakob Ohm and Benjamin Schäfer and Kevin Förderer and Veit Hagenmeyer},
    title = {Multi-Objective Reinforcement Learning with Shielding for Control and Safety in Power Grids},
    year = {2025},
    issue_date = {September 2025},
    publisher = {Association for Computing Machinery},
    address = {New York, NY, USA},
    volume = {5},
    number = {3},
    url = {https://doi.org/10.1145/3777518.3777526},
    doi = {10.1145/3777518.3777526},
    journal = {SIGENERGY Energy Inform. Rev.},
    month = dec,
    pages = {93–104},
    numpages = {12},
    keywords = {multi-objective reinforcement learning, energy management, voltage control}
}
```

## License

This code is licensed under the [MIT License](LICENSE).
