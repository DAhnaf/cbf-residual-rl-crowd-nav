"""
Full per-step trace of one episode for a given architecture -- used only for
the illustrative figures (trajectories, fig 2; nominal/residual/CBF command
timeline, fig 16). The bulk evaluation in rl_utils2.evaluate_fixed() only
keeps EPISODE-level aggregates for speed; this module keeps every step.
"""
import numpy as np
import dataclasses

from crowd_env2 import CrowdNavCBFEnv, EnvConfig, DIFFICULTY_PRESETS
from control import compute_control, ArchitectureWrapper, USES_RL, USES_RESIDUAL_FUSION, USES_CBF


def record_trajectory_episode(mode, pcfg, seed, difficulty="medium", model=None):
    env_cfg = dataclasses.replace(pcfg.env, difficulty=difficulty, record_trajectory=True,
                                   **DIFFICULTY_PRESETS[difficulty])
    arch = pcfg.arch_config(mode)
    env = CrowdNavCBFEnv(env_cfg)
    if arch.nominal_cfg.kind != "goal":
        env.set_nominal(arch.nominal_cfg)   # observation must report the nominal this arm uses
    obs, _ = env.reset(seed=seed)

    trace = {"robot_pos": [env.robot_pos.copy()], "human_pos": [env.human_pos.copy()],
             "human_radius": env.human_radius.copy(), "goal": env.robot_goal.copy(),
             "robot_radius": env.robot_radius, "u_nom": [], "delta_u": [], "u_input": [], "u_safe": [],
             "cbf_intervention": []}

    steps = 0
    while True:
        state = dict(robot_pos=env.robot_pos, robot_vel=env.robot_vel, robot_radius=env.robot_radius,
                     goal_pos=env.robot_goal, peds_pos=env.human_pos, peds_vel=env.human_vel,
                     peds_radius=env.human_radius)
        u_final, info = compute_control(mode, state, arch, rl_model=model,
                                         obs=obs if USES_RL[mode] else None, deterministic=True)
        trace["u_nom"].append(info.get("u_nom", np.zeros(2)).copy() if "u_nom" in info else np.full(2, np.nan))
        trace["delta_u"].append(info.get("delta_u", np.zeros(2)).copy() if "delta_u" in info else np.full(2, np.nan))
        trace["u_input"].append(info["u_input"].copy())
        trace["u_safe"].append(info["u_final"].copy())
        trace["cbf_intervention"].append(bool(info["cbf"].intervention) if info["used_cbf"] else False)

        obs, r, term, trunc, base_info = env.step(u_final)
        trace["robot_pos"].append(env.robot_pos.copy())
        trace["human_pos"].append(env.human_pos.copy())
        steps += 1
        if term or trunc:
            trace["metrics"] = base_info.get("episode_metrics", {})
            trace["terminated"] = term
            break
    for k in ("robot_pos", "human_pos", "u_nom", "delta_u", "u_input", "u_safe"):
        trace[k] = np.array(trace[k])
    return trace


def record_all_modes(pcfg, seed, difficulty, models: dict):
    """models: {"L2": sb3_model_or_None, "L1_RL": ..., "L1_RL_CBF": ...}"""
    from config import EXPERIMENT_MODES
    out = {}
    for mode in EXPERIMENT_MODES:
        m = models.get(mode)
        try:
            out[mode] = record_trajectory_episode(mode, pcfg, seed, difficulty, model=m)
        except Exception as e:
            out[mode] = {"error": str(e)}
    return out
