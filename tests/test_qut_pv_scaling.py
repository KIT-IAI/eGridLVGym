"""Variant default_qut (default_qu + transformer term above 80 %) and the pv_scaling option."""
import gymnasium as gym
import numpy as np
import pytest

import egridlv_gym  # noqa: F401

VARIANTS = ("default", "default_q", "default_qu", "qu", "l1_qu", "bowl_qu", "hinge_qu", "step_qu", "count_qu")


def make(variant="default", **kw):
    env = gym.make("eGridLV-feeder-voltage-v0", reward_variant=variant, training=False, **kw).unwrapped
    env.reset(seed=58)
    return env


def test_qut_adds_only_the_transformer_term():
    qu, qut = make("default_qu"), make("default_qut")
    rng = np.random.default_rng(5)
    for _ in range(24):
        a = rng.uniform(-1, 1, qu.action_space.shape)
        i_qu, i_qut = qu.step(a)[4], qut.step(a)[4]
        trafo = qut._get_trafo_overload_reward()
        assert i_qut["reward_voltage"] == pytest.approx(i_qu["reward_voltage"] + trafo)


def test_trafo_term_form():
    env = make("default_qut")
    env.gridMgr.grid.res_trafo["loading_percent"] = 95.0    # (95 - 80) / 20 = 0.75, own summand
    assert env._get_trafo_overload_reward() == pytest.approx(-0.75)
    env.gridMgr.grid.res_trafo["loading_percent"] = 70.0
    assert env._get_trafo_overload_reward() == 0.0


@pytest.mark.parametrize("variant", VARIANTS)
def test_other_variants_unchanged_by_qut(variant):
    """The transformer term enters default_qut only: every other variant gives the same reward as the sum of its terms."""
    env = make(variant)
    env.gridMgr.grid.res_trafo["loading_percent"] = 120.0
    env.gridMgr.grid.res_line["loading_percent"] = 50.0      # line term zero, so a stray transformer term would show
    r = env._get_rewards()["voltage"]
    base = {"default": env._get_voltage_reward(),
            "default_q": env._get_voltage_reward() + env._get_pv_reactive_power_cost(),
            "default_qu": env._get_voltage_reward() + env._get_pv_reactive_power_cost(),
            "qu": env._get_voltage_band_reward() + env._get_pv_reactive_power_cost()}
    if variant in base:
        assert r == pytest.approx(base[variant])
    else:
        shape = variant[:-3]
        assert r == pytest.approx(env._get_voltage_shape_reward(shape) + env._get_pv_reactive_power_cost())


def test_pv_scaling_scales_profiles_not_normalization():
    e1, e15 = make(), make(pv_scaling=1.5)
    np.testing.assert_allclose(e15.gridMgr.sgen_profiles.to_numpy(), 1.5 * e1.gridMgr.sgen_profiles.to_numpy())
    assert e15.gridMgr.max_sgen == e1.gridMgr.max_sgen
    assert e15.pv_scaling == 1.5 and e1.pv_scaling == 1.0
