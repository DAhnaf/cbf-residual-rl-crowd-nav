"""
Classical baselines. Kept clearly separate from the six main architectures
(L1/L2/L1_CBF/L1_RL/L1_RL_CBF/L2_CBF): these exist only as external reference
points in the results tables/figures, never as another "architecture".

The ORCA baseline here is the RECIPROCAL one (responsibility 0.5): the robot
plans as if pedestrians shared the avoidance effort, which they do not, since
they cannot see it. Study 2B's crowd-aware nominal (mode O1) is the same
reciprocal ORCA with the goal-seeking command as its preferred velocity, and is
evaluated as an architecture (with and without the CBF), not here.
"""
import math
import numpy as np
import pandas as pd

from crowd_env2 import CrowdNavCBFEnv, EnvConfig
from orca import orca_velocity
from cbf import CBF_EPISODE_KEYS


def straight_line_action(env: CrowdNavCBFEnv, v_max=None):
    """Ignore every pedestrian; go straight at the goal. The weakest possible
    reference point -- purely geometric, no reactivity at all."""
    v_max = env.cfg.v_max if v_max is None else v_max
    e = env.robot_goal - env.robot_pos
    d = float(np.linalg.norm(e))
    if d < 1e-6:
        return np.zeros(2)
    return e / d * min(v_max, d / env.cfg.time_step)


def orca_robot_action(env: CrowdNavCBFEnv, v_max=None, sigma=0.0, rng=None, responsibility=0.5):
    """Treat the robot itself as an ORCA agent among the pedestrians (i.e. the
    'robot is visible and reciprocal' classical baseline), optionally with
    Gaussian action noise `sigma` to show a degraded-ORCA operating point."""
    v_max = env.cfg.v_max if v_max is None else v_max
    e = env.robot_goal - env.robot_pos
    d = float(np.linalg.norm(e))
    pref = tuple(e / d * min(v_max, d / env.cfg.time_step)) if d > 1e-6 else (0.0, 0.0)
    neighbours = [(tuple(env.human_pos[i]), tuple(env.human_vel[i]), float(env.human_radius[i]))
                  for i in range(env.cfg.n_humans)]
    u = np.asarray(orca_velocity(pos=tuple(env.robot_pos), vel=tuple(env.robot_vel), radius=env.robot_radius,
                                  pref_vel=pref, max_speed=v_max, neighbours=neighbours,
                                  time_horizon=env.cfg.orca_time_horizon, time_step=env.cfg.time_step,
                                  neighbour_dist=env.cfg.orca_neighbour_dist,
                                  responsibility=responsibility))
    if sigma > 0:
        rng = rng or np.random.default_rng()
        u = u + rng.normal(0, sigma, size=2)
        n = np.linalg.norm(u)
        if n > v_max:
            u = u / n * v_max
    return u


def run_baseline(action_fn, env_cfg: EnvConfig, seeds, **fn_kwargs):
    """Roll out a classical, policy-free `action_fn(env, **fn_kwargs)` over a
    fixed seed list. Returns a per-episode DataFrame with the SAME schema as
    `rl_utils2.evaluate_fixed` (minus the CBF-only columns, which are filled
    with 0 since no CBF runs here) so it drops straight into the same
    tables/figures code."""
    rows = []
    env = CrowdNavCBFEnv(env_cfg)
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        ep_return = 0.0
        while True:
            u = action_fn(env, **fn_kwargs)
            obs, r, term, trunc, info = env.step(u)
            ep_return += r
            if term or trunc:
                m = dict(info["episode_metrics"])
                for k in CBF_EPISODE_KEYS + ("mean_residual_magnitude", "mean_residual_ratio",
                                             "mean_shaping_penalty"):
                    m[k] = 0.0
                m["scenario_seed"] = int(s)
                m["ep_return"] = float(ep_return)
                rows.append(m)
                break
    return pd.DataFrame(rows)
