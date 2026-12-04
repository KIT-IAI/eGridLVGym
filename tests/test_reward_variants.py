"""Voltage reward variants default_q and default_qu: default voltage term plus PV reactive power cost (and line term)."""
import gymnasium as gym
import numpy as np
import pytest

import egridlv_gym  # noqa: F401


def make(variant):
    env = gym.make("eGridLV-feeder-voltage-v0", reward_variant=variant, training=False).unwrapped
    env.reset(seed=58)
    return env


@pytest.mark.parametrize("steps", [48])
def test_default_q_and_qu_add_the_terms(steps):
    envs = {v: make(v) for v in ("default", "default_q", "default_qu")}
    rng = np.random.default_rng(1)
    for _ in range(steps):
        action = rng.uniform(-1, 1, envs["default"].action_space.shape)
        infos = {v: e.step(action)[4] for v, e in envs.items()}
        base = envs["default"]
        q_cost, line = base._get_pv_reactive_power_cost(), base._get_line_overload_reward()
        assert infos["default"]["reward_voltage"] == pytest.approx(base._get_voltage_reward())
        assert infos["default_q"]["reward_voltage"] == pytest.approx(infos["default"]["reward_voltage"] + q_cost)
        assert infos["default_qu"]["reward_voltage"] == pytest.approx(infos["default_q"]["reward_voltage"] + line)


def test_line_term_enters_default_qu():
    env = make("default_qu")
    env.gridMgr.grid.res_line["loading_percent"] = 110.0   # every line above 80 %: (110 - 80) / 20 = 1.5 each
    line = env._get_line_overload_reward()
    assert line == pytest.approx(-1.5 * len(env.gridMgr.grid.line))
    rewards = env._get_rewards()
    assert rewards["voltage"] == pytest.approx(env._get_voltage_reward() + env._get_pv_reactive_power_cost() + line)


def test_unknown_variant_is_refused():
    with pytest.raises(ValueError):
        gym.make("eGridLV-feeder-voltage-v0", reward_variant="default_x").unwrapped
