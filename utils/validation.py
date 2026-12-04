"""Model selection on the fixed validation episodes (10 validation weeks x 3 price years = 30 episodes).

Every `eval_freq` training episodes the current policy is run on all 30 validation episodes without exploration
(deterministic action), each episode with its own fixed seed (splits.episode_seed). The validation runs in separate
environment processes, so the random state of the training environments is not touched. Two scores per episode:

    reward        sum of the training reward (clipped price, as in training)
    reward_real   the same with the price term computed from the real (unclipped) price

`best_model` is the model with the highest mean `reward` (used for the results); `best_model_realprice` the one with
the highest mean `reward_real` (for comparison only). Both scores of every validation are written to a CSV file.
"""
import csv
import os

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from egridlv_gym.envs import splits

STEPS_PER_EPISODE = 96 * 7


def make_validation_env(env_name, n_envs, env_kwargs=None):
    kwargs = {"training": False, "split": "validation", "render_mode": None, **(env_kwargs or {})}
    return make_vec_env(env_name, n_envs=n_envs, env_kwargs=kwargs, vec_env_cls=SubprocVecEnv)


def run_validation(model, env, recurrent=False, split="validation"):
    """Run all episodes of `split` once; returns arrays (reward, reward_real) per episode, in episode order."""
    episodes = splits.episodes(split)
    n = env.num_envs
    rewards, rewards_real = np.zeros(len(episodes)), np.zeros(len(episodes))
    for first in range(0, len(episodes), n):
        idx = [min(first + i, len(episodes) - 1) for i in range(n)]   # last round: extra workers repeat an episode
        env.set_options([{"episode": e, "seed": splits.episode_seed(split, e)} for e in idx])
        obs = env.reset()
        state, starts = None, np.ones(n, dtype=bool)
        ret, ret_real = np.zeros(n), np.zeros(n)
        for _ in range(STEPS_PER_EPISODE):
            if recurrent:
                action, state = model.predict(obs, state=state, episode_start=starts, deterministic=True)
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, infos = env.step(action)
            starts = done
            ret += reward
            ret_real += reward + np.array([i.get("reward_price_real", 0.0) - i.get("reward_price", 0.0) for i in infos])
        assert done.all(), "validation episodes must end together after one week"
        for i, e in enumerate(idx):
            rewards[e], rewards_real[e] = ret[i], ret_real[i]
    return rewards, rewards_real


class ValidationCallback(BaseCallback):
    def __init__(self, env, eval_freq, save_dir, log_csv, recurrent=False, eval_at_start=False, verbose=1):
        super().__init__(verbose)
        self.env, self.eval_freq, self.save_dir, self.log_csv = env, eval_freq, save_dir, log_csv
        self.recurrent, self.eval_at_start = recurrent, eval_at_start
        self.best, self.best_real = -np.inf, -np.inf

    def _on_training_start(self):
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.log_csv) or ".", exist_ok=True)
        with open(self.log_csv, "w", newline="") as f:
            csv.writer(f).writerow(["timesteps", "episodes", "mean_reward", "mean_reward_real", "best", "best_real"]
                                   + [f"reward_{e}" for e in range(30)] + [f"reward_real_{e}" for e in range(30)])
        if self.eval_at_start:
            self._validate()

    def _on_step(self):
        if self.n_calls % self.eval_freq == 0:
            self._validate()
        return True

    def _validate(self):
        r, rr = run_validation(self.model, self.env, self.recurrent)
        m, mr = float(r.mean()), float(rr.mean())
        new, new_real = m > self.best, mr > self.best_real
        if new:
            self.best = m
            self.model.save(os.path.join(self.save_dir, "best_model"))
        if new_real:
            self.best_real = mr
            self.model.save(os.path.join(self.save_dir, "best_model_realprice"))
        with open(self.log_csv, "a", newline="") as f:
            csv.writer(f).writerow([self.num_timesteps, self.num_timesteps // STEPS_PER_EPISODE, m, mr, int(new),
                                    int(new_real)] + list(r) + list(rr))
        self.logger.record("validation/mean_reward", m)
        self.logger.record("validation/mean_reward_real", mr)
        if self.verbose:
            print(f"validation @ {self.num_timesteps} steps: mean reward {m:.2f}{' (best)' if new else ''}, "
                  f"real price {mr:.2f}{' (best)' if new_real else ''}", flush=True)
