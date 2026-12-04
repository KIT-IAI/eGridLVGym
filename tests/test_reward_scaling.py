"""Reward weights: voltage term x5 in the combined use case, heat pump penalty x20 (all use cases); info stays unweighted."""
import gymnasium as gym
import numpy as np
import pytest

import egridlv_gym  # noqa: F401

STEPS = 48


def run(env_id, **kwargs):
    env = gym.make(env_id, training=False, **kwargs).unwrapped
    env.reset(seed=58)
    rng = np.random.default_rng(3)
    out = []
    for _ in range(STEPS):
        _, reward, _, _, info = env.step(rng.uniform(-1, 1, env.action_space.shape))
        out.append((reward, info))
    return env, out


@pytest.mark.parametrize("env_id", ["eGridLV-feeder-combined-v0", "eGridLV-feeder-economic-v0",
                                    "eGridLV-household-economic-v0"])
def test_reward_is_terms_minus_weighted_penalties(env_id):
    env, out = run(env_id)
    assert env.hp_penalty_scaling == 20.0
    for reward, info in out:
        terms = sum(v for k, v in info.items() if k.startswith("reward_") and k != "reward_price_real")
        penalties = info["battery_penalty"] + info["charger_penalty"] + info["pv_penalty"] + 20.0 * info["hp_penalty"]
        assert reward == pytest.approx(terms - 2 * penalties)


def test_combined_voltage_term_weighted_by_five():
    env5, out5 = run("eGridLV-feeder-combined-v0")
    env1, out1 = run("eGridLV-feeder-combined-v0", voltage_scaling=1)
    assert env5.voltage_cost_scaling == 5 and env1.voltage_cost_scaling == 1
    for (_, i5), (_, i1) in zip(out5, out1):   # same actions and seed -> same physics, voltage term x5
        assert i5["reward_voltage"] == pytest.approx(5 * i1["reward_voltage"])
        assert i5["reward_loading"] == pytest.approx(i1["reward_loading"])


def test_voltage_use_case_keeps_scale_one():
    env = gym.make("eGridLV-feeder-voltage-v0").unwrapped
    assert env.voltage_cost_scaling == 1


def test_original_weights_reproduce_old_reward():
    env, out = run("eGridLV-feeder-economic-v0", hp_penalty_scaling=1.0)
    for reward, info in out:
        terms = info["reward_price"] + info["reward_ev_flexibility"]
        penalties = info["battery_penalty"] + info["charger_penalty"] + info["pv_penalty"] + info["hp_penalty"]
        assert reward == pytest.approx(terms - 2 * penalties)
