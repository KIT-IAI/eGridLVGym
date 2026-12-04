from gymnasium.envs.registration import register
import gymnasium

register(
    id="eGridLV-household-economic-v0",
    entry_point="egridlv_gym.envs:BaseElectricGym",
    max_episode_steps=96 * 7,
    # was grid="toy", which BaseElectricGym.create_grid does not know -> it built the whole single feeder (identical to
    # feeder-economic). Fixed 2026-11-17 to the single household, as in mo-eGridLV-household-economic-v0 (CAPQL).
    kwargs={"grid": "household", "use_case": "economic"},
)

register(
    id="eGridLV-feeder-economic-v0",
    entry_point="egridlv_gym.envs:BaseElectricGym",
    max_episode_steps=96 * 7,
    kwargs={"grid": "single_feeder", "use_case": "economic"},
)

register(
    id="eGridLV-feeder-voltage-v0",
    entry_point="egridlv_gym.envs:BaseElectricGym",
    max_episode_steps=96 * 7,
    kwargs={"grid": "single_feeder", "use_case": "voltage"},
)

register(
    id="eGridLV-feeder-combined-v0",
    entry_point="egridlv_gym.envs:BaseElectricGym",
    max_episode_steps=96 * 7,
    # voltage term weighted by 5 (2026-12-04): same mean size as the loading term, and the default voltage term gets the
    # scale of the voltage reward shapes, f(0.1) = 5; voltage_scaling=1 gives the original reward
    kwargs={"use_case": "combined", "grid": "single_feeder", "voltage_scaling": 5},
)

register(
    id="mo-eGridLV-feeder-combined-v0",
    entry_point="egridlv_gym.envs:BaseElectricGym",
    max_episode_steps=96 * 7,
    kwargs={"mo": True, "use_case": "combined", "grid": "single_feeder", "voltage_scaling": 5},
)

register(
    id="mo-eGridLV-feeder-voltage-v0",
    entry_point="egridlv_gym.envs:BaseElectricGym",
    max_episode_steps=96 * 7,
    kwargs={"mo": True, "use_case": "voltage", "grid": "single_feeder"},
)

register(
    id="mo-eGridLV-household-economic-v0",
    entry_point="egridlv_gym.envs:BaseElectricGym",
    max_episode_steps=96 * 7,
    kwargs={"mo": True, "use_case": "economic", "grid": "household"},
)

register(
    id="mo-eGridLV-household-economic-pen-v0",
    entry_point="egridlv_gym.envs:BaseElectricGym",
    max_episode_steps=96 * 7,
    # household economic with a third objective -2 x device penalties (added 2026-11-17; the SORL reward is the sum of
    # the three objectives, i.e. the scalarisation with equal weights)
    kwargs={"mo": True, "use_case": "economic", "grid": "household", "mo_penalty_objective": True},
)
