"""
evaluation.py
This script evaluates a trained model on the evaluation episodes of the environment.
The number of parallel environments needs to match the number of environments the model was trained on.
"""

import sys
import os
import logging
from datetime import datetime

import egridlv_gym  # noqa: F401  (registers the eGridLV environments)
import pandas as pd
import argparse
import numpy as np

from stable_baselines3 import PPO, SAC, DDPG, TD3, A2C
from sb3_contrib import TQC, TRPO, RecurrentPPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from rule_based_controller import (
    RuleBasedController,
)
from utils.seed_wrapper import get_seeded_env_fn
from utils import run_protocol
from egridlv_gym.envs import splits

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger(__name__)
# Output root, default ./results (e.g. EGRIDLV_RESULTS_ROOT=results/run_a keeps evaluations of different runs apart)
RESULTS_ROOT = os.environ.get("EGRIDLV_RESULTS_ROOT", "./results")
start_time = datetime.now()
logger.info(f"Starting evaluation script at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")


def get_battery_p_action_indices(env_name, seed):
    # Dummy instance with seed (without VecEnv)
    dummy_env = get_seeded_env_fn(env_name, seed)()
    storages, _, _, _ = dummy_env.get_controllers_count()
    dummy_env.close()
    return list(range(storages))


def run_experiment(
    algorithm,
    num_envs=4,
    normalize=True,
    usecase="household-economic",
    obs_space="box",
    seed=58,
    enable_shielding=False,
    folder="./models/feeder-combined/best_trpo/best_model.zip",
    enforce_hard_grid_constraint=False,
    per_week_seed=False,
    pv_scaling=1.0,
):
    if folder is None:
        folder = f"./models/{usecase}/{algorithm}"

    if enable_shielding:
        logging.info("[INFO] VDE Shielding enabled")
        if enforce_hard_grid_constraint:
            logging.info("[INFO] Shielding and transformer hard constraint enforced.")
            output_path = f"{RESULTS_ROOT}/{usecase}/evaluations/hard_vde-shielding/eval_{algorithm}.csv"
        else:
            output_path = (
                f"{RESULTS_ROOT}/{usecase}/evaluations/vde-shielding/eval_{algorithm}.csv"
            )
    else:
        if enforce_hard_grid_constraint:
            logging.info("[INFO] Transformer hard constraint enforced.")
            output_path = f"{RESULTS_ROOT}/{usecase}/evaluations/hard/eval_{algorithm}.csv"
        else:
            output_path = f"{RESULTS_ROOT}/{usecase}/evaluations/eval_{algorithm}.csv"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    logger.info(f"Output path: {output_path}")

    rule_based_voltage = False
    recurrent = False
    logger.info(f"Loading model from: {folder}")

    # Load the corresponding RL or rule-based model
    if algorithm == "ppo":
        model = PPO.load(folder, verbose=1)
    elif algorithm == "ppo_tuned":
        model = PPO.load(folder, verbose=1)
    elif algorithm == "sac":
        model = SAC.load(folder, verbose=1)
    elif algorithm == "sac_curtailment_scaled":
        model = SAC.load(folder, verbose=1)
    elif algorithm == "ddpg":
        model = DDPG.load(folder, verbose=1)
    elif algorithm == "td3":
        model = TD3.load(folder, verbose=1)
    elif algorithm == "td3_curtailment_scaled":
        model = TD3.load(folder, verbose=1)
    elif algorithm == "tqc":
        model = TQC.load(folder, verbose=1)
    elif algorithm == "tqc_curtailment_scaled":
        model = TQC.load(folder, verbose=1)
    elif algorithm == "a2c":
        model = A2C.load(folder, verbose=1)
    elif algorithm == "trpo":
        model = TRPO.load(folder, verbose=1)
    elif algorithm == "recurrent_ppo":
        model = RecurrentPPO.load(folder, verbose=1)
        recurrent = True
    elif algorithm == "baseline":
        model = RuleBasedController(mode="baseline")
    elif algorithm == "baseline_price_window":
        model = RuleBasedController(mode="price_window")
    elif algorithm == "baseline_price_forecast":
        model = RuleBasedController(mode="price_forecast")
    elif algorithm == "baseline_price_forecast_avg":
        model = RuleBasedController(mode="price_forecast_avg")
    elif algorithm == "baseline_voltage":
        model = RuleBasedController(mode="baseline")
        rule_based_voltage = True
    else:
        raise ValueError("Invalid algorithm")

    # Select the appropriate environment
    if usecase == "household-economic":
        env_name = "eGridLV-household-economic-v0"
    elif usecase == "feeder-economic":
        env_name = "eGridLV-feeder-economic-v0"
    elif usecase == "feeder-voltage":
        env_name = "eGridLV-feeder-voltage-v0"
    elif usecase == "feeder-combined":
        env_name = "eGridLV-feeder-combined-v0"
    else:
        raise ValueError("Invalid usecase")

    # One environment; the 30 test episodes (10 test weeks x 3 price years, egridlv_gym/envs/splits.py) run in order,
    # episode e with the fixed seed splits.episode_seed("test", e, base=seed) = seed + e (58 ... 87 by default), the
    # same for every policy and the rule-based controllers. --per-week-seed is kept as a no-op for old run lists.
    env = make_vec_env(
        env_name,
        n_envs=1,
        env_kwargs={
            "num_days": 7,
            "render_mode": None,
            "normalize": normalize,
            "observation_space": obs_space,
            "training": False,
            "split": "test",
            "rule_based_voltage": rule_based_voltage,
            "enable_shielding": enable_shielding,
            "enforce_trafo_limit": enforce_hard_grid_constraint,
            "transformer_threshold": 84.5,
            "pv_scaling": pv_scaling,
        },
        vec_env_cls=DummyVecEnv,
    )
    n_episodes = len(splits.episodes("test"))

    logger.info("*** evaluation.py started ***")
    logger.info(f"usecase: {usecase}")
    logger.info(f"algorithm: {algorithm}")
    logger.info(f"model path: {folder}")
    logger.info(f"seed: {seed}")
    logger.info(f"enable_shielding: {enable_shielding}")
    logger.info(f"enforce_hard_grid_constraint: {enforce_hard_grid_constraint}")

    # Setup logging path for environment metrics
    log_path = f"{RESULTS_ROOT}/{usecase}/final_eval_env_logs/"
    log_path += "vde-shielding/" if enable_shielding else ""
    log_path += algorithm
    env = VecMonitor(env, filename=log_path)
    logger.info(f"Logging VecMonitor to: {log_path}")

    if not hasattr(model, "n_envs"):   # SB3 models predict with one environment; set_env would require the n_envs of
        model.set_env(env)                # training (rule-based controllers need it)
    run_protocol.write(
        f"{RESULTS_ROOT}/{usecase}/run_protocol/eval_{'shield_' if enable_shielding else ''}"
        f"{'hard_' if enforce_hard_grid_constraint else ''}{algorithm}{f'_pv{pv_scaling:g}' if pv_scaling != 1.0 else ''}.json",
        script="evaluation.py", model_path=folder, algorithm=algorithm, usecase=usecase,
        enable_shielding=enable_shielding, enforce_trafo_limit=enforce_hard_grid_constraint, pv_scaling=pv_scaling,
        test_episodes=[{"episode": e, "week": w, "price_year": y, "seed": splits.episode_seed("test", e, base=seed)}
                       for e, (w, y) in enumerate(splits.episodes("test"))],
    )
    global_result = []
    observation = env.reset()
    episode_starts = np.ones(env.num_envs, dtype=bool)
    lstm_states = None

    # Evaluate model
    for iteration in range(n_episodes):
        logger.info(f"Episode {iteration}/{n_episodes}")
        result = []
        cumulative_reward = 0
        truncated = False
        #        observation = env.reset(seed=seed)
        env.set_options([{"episode": iteration, "seed": splits.episode_seed("test", iteration, base=seed)}])
        observation = env.reset()

        lstm_states = None
        episode_starts = np.ones(env.num_envs, dtype=bool)

        while not truncated:
            if recurrent:
                action, lstm_states = model.predict(
                    observation,
                    deterministic=True,
                    state=lstm_states,
                    episode_start=episode_starts,
                )
            else:
                action, _states = model.predict(observation, deterministic=True)
            observation, rewards, done, info = env.step(action)  # was "obs, ...": the policy saw the reset observation all week

            # Record episode results
            episode_starts = done
            info = info[0]
            flattened_info = {}
            for key, value in info.items():
                if isinstance(value, np.ndarray):
                    for i in range(len(value)):
                        flattened_info[f"{key}_{i}"] = value[i]
                else:
                    flattened_info[key] = value

            for key, value in flattened_info.items():
                if isinstance(value, np.ndarray) and len(value) == 1:
                    flattened_info[key] = value[0]

            cumulative_reward += rewards.flat[0]
            # Map actions for logging based on usecase
            actions = {}
            if usecase == "household-economic":
                actions = {
                    "action_bes_0": action.flat[0],
                    "action_ev_0": action.flat[1],
                    "action_hp_0": action.flat[2],
                }
            else:   # feeder use cases: every entry of the action vector
                actions = {f"action_{i}": v for i, v in enumerate(np.asarray(action).ravel())}
            if True in done:
                truncated = True
            # Append results to the global result list
            result.append(
                {
                    **flattened_info,
                    **actions,
                    "reward": rewards.flat[0],
                    "cumulative_reward": cumulative_reward,
                    "seed": seed,
                    "iteration": iteration,
                }
            )
        global_result.extend(result)
    logger.info(f"Finished episode {iteration}")
    # Save evaluation result to CSV
    eval_episode_data = pd.DataFrame(global_result)
    # set the output path for the evaluation results
    if enable_shielding:
        if enforce_hard_grid_constraint:
            logging.info("[INFO] Shielding and transformer hard constraint enforced.")
            output_path = f"{RESULTS_ROOT}/{usecase}/evaluations/vde-shielding/hard_eval_{algorithm}.csv"
        else:
            logging.info("[INFO] VDE Shielding enabled")
            output_path = (
                f"{RESULTS_ROOT}/{usecase}/evaluations/vde-shielding/eval_{algorithm}.csv"
            )
    else:
        if enforce_hard_grid_constraint:
            logging.info("[INFO] Transformer hard constraint enforced.")
            output_path = f"{RESULTS_ROOT}/{usecase}/evaluations/hard_eval_{algorithm}.csv"
        else:
            output_path = f"{RESULTS_ROOT}/{usecase}/evaluations/eval_{algorithm}.csv"
    if pv_scaling != 1.0:   # scaled evaluations do not overwrite the normal ones
        output_path = output_path.replace(".csv", f"_pv{pv_scaling:g}.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # Save the DataFrame to a CSV file
    eval_episode_data.to_csv(output_path)
    logging.info(
        f"Evaluation results saved to: {' with vde-shielding' if enable_shielding else ''} saved to: {output_path}"
    )
    logging.info(
        f"[FLAG] enable_shielding: {enable_shielding} | enforce_hard_grid_constraint: {enforce_hard_grid_constraint}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluation script.")
    # Add arguments
    parser.add_argument(
        "--algorithm",
        type=str,
        default="ppo",
        help="RL algorithm to evaluate (from stable_baselines3, sb3_contrib, or rule-based control).",
    )
    parser.add_argument(
        "--envs",
        type=int,
        default=4,
        help="Number of parallel environments to run. Must match the training setup.",
    )
    parser.add_argument(
        "--no-normalization",
        default=False,
        action="store_true",
        help="Disable environment normalization (useful for rule-based controllers).",
    )
    parser.add_argument(
        "--usecase",
        type=str,
        default="feeder-combined",
        help="The use case to evaluate.",
    )
    parser.add_argument(
        "--obs-space",
        type=str,
        default="box",
        help="Observation space: 'box' (default) or 'dict' (e.g., for RBC).",
    )
    parser.add_argument(
        "--folder",
        type=str,
        default="./models/feeder-combined/best_a2c/best_model",
        help="Optional path to model folder.",
    )
    parser.add_argument(
        "--seed", type=int, default=58, help="Random seed for environment."
    )
    parser.add_argument(
        "--enable_shielding",
        default=False,
        action="store_true",
        help="Enable reactive power control (shielding).",
    )
    parser.add_argument(
        "--per-week-seed",
        default=False,
        action="store_true",
        help="One environment, test week set explicitly and seed + week per week (reproducible per week, independent of the order).",
    )
    parser.add_argument(
        "--pv-scaling", type=float, default=1.0,
        help="Factor on all PV profiles (e.g. 1.5); the output file gets the suffix _pv<factor>.",
    )
    parser.add_argument(
        "--enforce_hard_grid_constraint",
        default=False,
        action="store_true",
        help="Enforce critical grid constraints (e.g., transformer load).",
    )

    # Parse arguments
    args = parser.parse_args()
    # Log all arguments in a clean and structured way
    logger.info("Evaluation configuration:")
    for arg, value in vars(args).items():
        logger.info(f"  {arg}: {value}")

    run_experiment(
        algorithm=args.algorithm,
        num_envs=args.envs,
        normalize=not args.no_normalization,
        usecase=args.usecase,
        obs_space=args.obs_space,
        seed=args.seed,
        enable_shielding=args.enable_shielding,
        folder=args.folder,
        enforce_hard_grid_constraint=args.enforce_hard_grid_constraint,
        per_week_seed=args.per_week_seed,
        pv_scaling=args.pv_scaling,
    )
    end_time = datetime.now()
    duration = end_time - start_time
    logger.info(f"Evaluation ended at {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Total duration: {duration}")
