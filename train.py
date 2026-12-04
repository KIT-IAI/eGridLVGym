"""
train.py - Trains a single-objective RL agent on eGridLV environments.
The script sets up the selected use case, initializes the RL algorithm,
and trains the agent using SB3.
Results, logs, and models are saved for reproducibility and evaluation.
"""

import os
import sys
import logging
from datetime import datetime
import argparse
import torch.nn as nn
import egridlv_gym
from stable_baselines3 import PPO, TD3, SAC, DDPG, A2C
from sb3_contrib import TQC, TRPO, RecurrentPPO

# from stable_baselines3.common.logger import configure
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

# , DummyVecEnv
from utils.seed_wrapper import get_seeded_env_fn
from utils.episode_kpi_wrapper import EpisodeKpiWrapper, KPI_KEYS
from utils.validation import ValidationCallback, make_validation_env
from utils import run_protocol
from egridlv_gym.envs import splits

# Output roots, defaults ./models and ./results (e.g. EGRIDLV_MODELS_ROOT=models/run_a,
# EGRIDLV_TRAIN_ROOT=results/run_a)
MODELS_ROOT = os.environ.get("EGRIDLV_MODELS_ROOT", "models")
TRAIN_ROOT = os.environ.get("EGRIDLV_TRAIN_ROOT", "results")


# Logging configuration
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
logger.debug(f"sys.argv: {sys.argv}")


def select_model(algorithm, env, seed=None):
    """
    Returns a preconfigured RL model based on the selected algorithm and environment.

    Parameters:
        algorithm (str): Name of the RL algorithm ('ppo', 'sac', 'td3', etc.).
        env (gym.Env): Environment for training.
        seed (int): Seed of the algorithm (torch, numpy, action space); the same as the training environments.

    Returns:
        BaseAlgorithm: Initialized RL model instance.

    Raises:
        ValueError: If the algorithm name is invalid.
    """
    logger.debug(f"Selecting model for algorithm: {algorithm}")
    if algorithm == "ppo":
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            stats_window_size=10,
            use_sde=True,
            n_steps=96 * 7,   # one episode per environment; batch_size: library default 64
            seed=seed,
        )
    elif algorithm == "sac":
        model = SAC(
            "MlpPolicy",
            env,
            verbose=1,
            stats_window_size=10,
            learning_starts=96 * 7 * env.num_envs,   # one week per environment (num_timesteps counts all envs)
            seed=seed,
            use_sde=True,
        )
    elif algorithm == "ddpg":
        model = DDPG(
            "MlpPolicy",
            env,
            verbose=1,
            learning_starts=96 * 7 * env.num_envs,   # one week per environment (num_timesteps counts all envs)
            seed=seed,
        )
    elif algorithm == "td3":
        model = TD3(
            "MlpPolicy",
            env,
            verbose=1,
            stats_window_size=10,
            learning_starts=96 * 7 * env.num_envs,   # one week per environment (num_timesteps counts all envs)
            seed=seed,
        )
    elif algorithm == "a2c":
        model = A2C(
            "MlpPolicy",
            env,
            verbose=1,
            use_sde=True,
            stats_window_size=10,
            seed=seed,
        )
    elif algorithm == "tqc":
        model = TQC(
            "MlpPolicy",
            env,
            verbose=1,
            stats_window_size=10,
            use_sde=True,
            learning_starts=96 * 7 * env.num_envs,   # one week per environment (num_timesteps counts all envs)
            seed=seed,
        )
    elif algorithm == "trpo":
        model = TRPO(
            "MlpPolicy",
            env,
            verbose=1,
            stats_window_size=10,
            use_sde=True,
            n_steps=96 * 7,   # one episode per environment; batch_size: library default 128
            seed=seed,
        )
    elif algorithm == "recurrent_ppo":
        model = RecurrentPPO(
            "MlpLstmPolicy",
            env,
            verbose=1,
            stats_window_size=10,   # n_steps and batch_size: library defaults 128 / 128
            seed=seed,
        )
    elif algorithm == "ppo_tuned":
        policy_kwargs = dict(
            net_arch=dict(pi=[64, 64], vf=[64, 64]),
            log_std_init=-0.6746674797556187,
            activation_fn=nn.ReLU,
        )
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            stats_window_size=10,
            use_sde=True,
            n_steps=32,
            batch_size=64,
            gamma=0.98,
            learning_rate=0.0023362940487925365,
            ent_coef=0.01065453864731708,
            clip_range=0.1,
            n_epochs=1,
            gae_lambda=0.95,
            max_grad_norm=0.9,
            vf_coef=0.2546142404500582,
            sde_sample_freq=8,
            policy_kwargs=policy_kwargs,
            seed=seed,
        )
    else:
        logger.error(f"Invalid algorithm name: {algorithm}")
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return model


if __name__ == "__main__":
    """Parse CLI arguments and run training for selected algorithms."""

    parser = argparse.ArgumentParser(description="Training script.")
    parser.add_argument(
        "--algorithm", type=str, default="ppo", help="The algorithm to train"
    )
    parser.add_argument(
        "--episodes", type=int, default=10, help="The number of episodes to train."
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=4,
        help="The number of environments to train on in parallel.",
    )
    parser.add_argument(
        "--usecase",
        type=str,
        default="household-economic",
        help="The use case to train on.",
    )
    parser.add_argument(
        "--seed", type=int, required=True,
        help="Run seed: algorithm (torch, numpy, action space) and training environments (seed + env index).",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=500,
        help="The evaluation frequency (number of episodes).",
    )
    parser.add_argument(
        "--curtailment-scaling",
        type=float,
        default=1.0,
        help="The scaling factor for the curtailment reward.",
    )
    parser.add_argument(
        "--reward-variant",
        type=str,
        default="default",
        choices=["default", "qu", "band", "band_q", "default_q", "default_qu", "default_qut", "l1_qu", "bowl_qu", "hinge_qu", "step_qu", "count_qu", "bowl_qu_l10", "l1_qu_l10", "default_l10"],
        help="Reward variant: default (original reward); combined use case: qu (dead-band voltage term, line term "
        "above 80 %, PV reactive power cost); voltage use case: band, band_q, qu, l1_qu, bowl_qu, hinge_qu, step_qu, "
        "count_qu, default_q (default voltage term + PV reactive power cost), default_qu (+ line term above 80 %), "
        "default_qut (+ transformer term above 80 %) and "
        "*_l10 (line term weighted by 10).",
    )
    parser.add_argument(
        "--pv-scaling",
        type=float,
        default=1.0,
        help="Factor on all PV profiles for training and validation (e.g. 1.5); observation normalization unchanged.",
    )
    parser.add_argument(
        "--eval-at-start",
        action="store_true",
        help="Also validate the untrained policy at timestep 0 (first point of the learning curve).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Folder name for models and logs (default: the use case), e.g. feeder-combined-pf-s42, so that runs "
        "with different settings do not overwrite each other.",
    )
    args = parser.parse_args()
    logger.debug(f"Parsed arguments: {args}")
    run_dir = args.run_name or args.usecase

    algorithm = args.algorithm
    time_steps = args.episodes * 96 * 7
    eval_freq = args.eval_freq * 96 * 7

    # Map usecase to environment name
    if args.usecase == "household-economic":
        env_name = "eGridLV-household-economic-v0"
    elif args.usecase == "feeder-economic":
        env_name = "eGridLV-feeder-economic-v0"
    elif args.usecase == "feeder-voltage":
        env_name = "eGridLV-feeder-voltage-v0"
    elif args.usecase == "feeder-combined":
        env_name = "eGridLV-feeder-combined-v0"
    else:
        logger.error(f"Invalid use case: {args.usecase}")
        raise ValueError(f"Invalid use case: {args.usecase}")

    # Training and env configuration
    logger.info(
        f"\nSelected Use Case     : {args.usecase} (Env: {env_name})\n"
        f"Training Configuration:\n"
        f"  Algorithm            : {algorithm}\n"
        f"  Episodes             : {args.episodes} (Total Timesteps: {time_steps})\n"
        f"  Evaluation Frequency : Every {args.eval_freq} episodes ({eval_freq} timesteps)\n"
        f"  Parallel Envs        : {args.num_envs}\n"
        f"  Curtailment Scaling  : {args.curtailment_scaling}\n"
        f"  Seed                 : {args.seed}\n"
    )

    # Start training
    start_time = datetime.now()
    logger.info(f"Training start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    # Training environments setup
    train_env = make_vec_env(
        env_name,
        n_envs=args.num_envs,
        env_kwargs={
            "curtailment_cost_scaling": args.curtailment_scaling,
            "render_mode": None,
            "reward_variant": args.reward_variant,
            "pv_scaling": args.pv_scaling,
        },
        vec_env_cls=SubprocVecEnv,
        seed=args.seed,
        wrapper_class=EpisodeKpiWrapper,   # physical quantities per episode in the monitor file
    )

    # Distinguish model name if curtailment scaling != 1.0
    if args.curtailment_scaling != 1.0:
        algorithm_name = f"{algorithm}_curtailment_scaled"
    else:
        algorithm_name = algorithm

    # Wrap environment for logging/monitoring
    train_env = VecMonitor(
        train_env,
        filename=f"{TRAIN_ROOT}/{run_dir}/train_env_logs/{args.num_envs}_{algorithm_name}_{args.seed}",
        info_keywords=KPI_KEYS,
    )  # /train_{args.num_envs}_{algorithm_name}_{args.seed}

    # Select model based on algorithm
    model = select_model(algorithm, train_env, seed=args.seed)

    # Validation: every --eval-freq episodes on the 30 validation episodes (10 weeks x 3 price years), deterministic,
    # fixed seed per episode, in separate processes (utils/validation.py)
    val_env = make_validation_env(
        env_name,
        n_envs=args.num_envs,
        env_kwargs={"curtailment_cost_scaling": args.curtailment_scaling, "reward_variant": args.reward_variant,
                    "pv_scaling": args.pv_scaling},
    )
    eval_callback = ValidationCallback(
        val_env,
        eval_freq=max(eval_freq // args.num_envs, 1),
        save_dir=f"{MODELS_ROOT}/{run_dir}/best_{algorithm_name}/",
        log_csv=f"{TRAIN_ROOT}/{run_dir}/eval_logs/{args.num_envs}_{algorithm_name}_{args.seed}_validation.csv",
        recurrent=algorithm == "recurrent_ppo",
        eval_at_start=getattr(args, "eval_at_start", False),
    )
    run_protocol.write(
        f"{TRAIN_ROOT}/{run_dir}/run_protocol/{algorithm_name}_{args.seed}.json",
        script="train.py", args=vars(args), env_name=env_name, run_seed=args.seed,
        train_env_seeds=[args.seed + i for i in range(args.num_envs)],
        validation_episode_seeds=[splits.episode_seed("validation", e) for e in range(30)],
        validation_interval_episodes=args.eval_freq, validation_episodes=30,
        model_kwargs={k: getattr(model, k, None) for k in ("learning_rate", "gamma", "batch_size", "n_steps",
                      "learning_starts", "buffer_size", "use_sde", "seed")},
        policy_kwargs=str(getattr(model, "policy_kwargs", None)),
        activation_fn=str(getattr(model.policy, "activation_fn", None)),
        reward_weights={"voltage_scaling": val_env.get_attr("voltage_cost_scaling")[0],
                        "hp_penalty_scaling": val_env.get_attr("hp_penalty_scaling")[0],
                        "reward_variant": args.reward_variant, "pv_scaling": args.pv_scaling},
    )

    logger.info(f"Starting '{algorithm}' training for {args.episodes} episodes.")

    # Training Model
    model.learn(
        total_timesteps=time_steps,
        progress_bar=False,
        log_interval=1,
        reset_num_timesteps=True,
        callback=eval_callback,
    )

    # Saving Model
    model_save_path = f"{MODELS_ROOT}/{run_dir}/{algorithm_name}"
    model.save(model_save_path)

    # Log training end time, duration, and save location
    end_time = datetime.now()
    elapsed = end_time - start_time

    logger.info(f"Training completed at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Total training duration: {elapsed}")
    logger.info(f"Model saved to: {model_save_path}")
