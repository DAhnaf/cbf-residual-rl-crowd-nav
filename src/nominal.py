"""
Layer 1 -- Nominal controller.

A deterministic, stateless, holonomic goal-directed controller. It knows
nothing about pedestrians, RL, or the CBF. Its only job is to produce a
world-frame velocity command u_nom that moves the robot toward the goal,
respecting the robot's maximum speed and slowing down near the goal so the
"success" termination doesn't get overshot.

    u_nom = v_cmd * e / ||e||          e = p_goal - p_robot

Kept intentionally simple: this is meant to be transparent, unit-testable in
isolation, and to provide the anchor command that residual RL corrects.

v6 adds a second, crowd-AWARE nominal controller (Study 2B): ORCA run for
the robot itself, with the goal-seeking command above as its preferred
velocity. The two controllers therefore want the same thing and differ ONLY
in whether they avoid pedestrians, which is the contrast Study 2B needs.

Responsibility is the ORCA share of avoidance effort the robot takes. Since
the pedestrians cannot see the robot, 1.0 (take it all) is the principled
choice on paper, and it does help ORCA on its own. It is the wrong choice
under the safety filter, which is how Study 2B uses the nominal. Measured on
120 tuning scenarios per difficulty, disjoint from every test and held-out
seed (seed base 7,000,000), success easy / medium / hard:

                        ORCA alone            ORCA + CBF        CBF slack rate (hard)
    responsibility 0.5  0.575 0.300 0.100     0.967 0.850 0.583     0.074
    responsibility 1.0  0.725 0.325 0.167     0.833 0.483 0.358     0.165

Full responsibility makes ORCA swerve harder, which drives the filtered system
into states where the CBF has no safe command twice as often. 0.5 is therefore
used: it is also the standard reciprocal ORCA already used as the classical
baseline. The ORCA time horizon made no consistent difference on the tuning
seeds (hard-difficulty stand-alone success 0.125-0.192 across 1-5 s), so it is
kept at the pedestrians' own 5 s rather than tuned.

`nominal_command(cfg, ...)` is the single entry point: it dispatches on
`cfg.kind` so every caller (the control layer, the environment's observation,
the trace recorder) is guaranteed to compute the same nominal command.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class NominalConfig:
    v_max: float = 1.2          # m/s, robot preferred / max speed.
                                # Set to 1.2 so the robot moves at roughly average human
                                # walking pace (1.2-1.4 m/s) rather than below it. At the
                                # previous 1.0 the robot was slower than a typical
                                # pedestrian and strictly slower than every pedestrian in
                                # the hard preset (human_v_pref_range=(1.0, 1.6)), so no
                                # policy could resolve a closing encounter by speed -- a
                                # structural performance ceiling affecting ALL five
                                # architectures, not a property of the crowd. The fastest
                                # pedestrians still outpace the robot, so hard difficulty
                                # remains genuinely hard.
    slow_radius: float = 0.6    # m, distance at which linear slow-down begins
    goal_tolerance: float = 0.3 # m, distance counted as "arrived"
    min_speed_frac: float = 0.05  # floor speed fraction inside slow_radius (avoids u_nom==0 deadlock)
    # --- which nominal controller (v6) -------------------------------------
    kind: str = "goal"            # "goal": goal-seeking only, blind to the crowd (L1* modes)
                                  # "orca": crowd-aware ORCA for the robot   (O1* modes)
    orca_responsibility: float = 0.5   # share of avoidance the robot takes; 0.5 chosen on
                                       # tuning seeds over 1.0 (see module docstring)
    orca_time_horizon: float = 5.0     # s, same horizon the pedestrians use
    orca_neighbour_dist: float = 10.0  # m, same as the pedestrians
    orca_max_neighbours: int = 10
    time_step: float = 0.25            # s, must equal EnvConfig.time_step


def nominal_controller(robot_pos: np.ndarray, goal_pos: np.ndarray,
                        cfg: NominalConfig) -> np.ndarray:
    """Deterministic proportional goal-seeking controller.

    Parameters
    ----------
    robot_pos, goal_pos : (2,) world-frame positions
    cfg : NominalConfig

    Returns
    -------
    u_nom : (2,) world-frame velocity command, ||u_nom|| <= cfg.v_max
    """
    e = np.asarray(goal_pos, dtype=np.float64) - np.asarray(robot_pos, dtype=np.float64)
    dist = float(np.linalg.norm(e))

    if dist < 1e-9:
        return np.zeros(2, dtype=np.float64)

    direction = e / dist

    if dist < cfg.goal_tolerance:
        # Effectively arrived; still return a tiny command toward the goal
        # rather than exactly zero, so downstream code never divides by a
        # zero-norm vector unexpectedly.
        speed = cfg.v_max * cfg.min_speed_frac
    elif dist < cfg.slow_radius:
        # Linear ramp between min_speed_frac*v_max (at the goal) and v_max
        # (at slow_radius), i.e. simple braking profile.
        frac = max(cfg.min_speed_frac, dist / cfg.slow_radius)
        speed = cfg.v_max * frac
    else:
        speed = cfg.v_max

    return direction * speed


NOMINAL_KINDS = ("goal", "orca")


def orca_nominal_controller(robot_pos, robot_vel, robot_radius, goal_pos,
                            peds_pos, peds_vel, peds_radius, cfg: NominalConfig) -> np.ndarray:
    """Crowd-aware nominal: one ORCA solve for the robot.

    Preferred velocity is exactly the goal-seeking command, so the ORCA
    nominal differs from the goal nominal only through collision avoidance.
    Deterministic and stateless given the state, like the goal controller.
    """
    from orca import orca_velocity
    pref = nominal_controller(robot_pos, goal_pos, cfg)
    peds_pos = np.asarray(peds_pos, dtype=np.float64).reshape(-1, 2)
    peds_vel = np.asarray(peds_vel, dtype=np.float64).reshape(-1, 2)
    peds_radius = np.asarray(peds_radius, dtype=np.float64).reshape(-1)
    neighbours = [(tuple(peds_pos[i]), tuple(peds_vel[i]), float(peds_radius[i]))
                  for i in range(len(peds_pos))]
    u = orca_velocity(pos=tuple(np.asarray(robot_pos, dtype=np.float64)),
                      vel=tuple(np.asarray(robot_vel, dtype=np.float64)),
                      radius=float(robot_radius), pref_vel=tuple(pref), max_speed=cfg.v_max,
                      neighbours=neighbours, time_horizon=cfg.orca_time_horizon,
                      time_step=cfg.time_step, neighbour_dist=cfg.orca_neighbour_dist,
                      max_neighbours=cfg.orca_max_neighbours,
                      responsibility=cfg.orca_responsibility)
    u = np.asarray(u, dtype=np.float64)
    n = float(np.linalg.norm(u))
    if n > cfg.v_max:                     # ORCA's LP bounds it already; guard roundoff
        u = u * (cfg.v_max / n)
    return u


def nominal_command(cfg: NominalConfig, robot_pos, goal_pos, robot_vel=None, robot_radius=None,
                    peds_pos=None, peds_vel=None, peds_radius=None) -> np.ndarray:
    """Single entry point for the nominal command, dispatching on cfg.kind."""
    if cfg.kind == "goal":
        return nominal_controller(robot_pos, goal_pos, cfg)
    if cfg.kind == "orca":
        assert robot_vel is not None and peds_pos is not None, \
            "the ORCA nominal needs the robot velocity and the pedestrian state"
        return orca_nominal_controller(robot_pos, robot_vel, robot_radius, goal_pos,
                                       peds_pos, peds_vel, peds_radius, cfg)
    raise ValueError(f"unknown nominal kind {cfg.kind!r}, expected one of {NOMINAL_KINDS}")


def nominal_command_from_state(cfg: NominalConfig, state: dict) -> np.ndarray:
    """Same, taking the control layer's state dict."""
    return nominal_command(cfg, state["robot_pos"], state["goal_pos"], state["robot_vel"],
                           state["robot_radius"], state["peds_pos"], state["peds_vel"],
                           state["peds_radius"])


# --------------------------------------------------------------------------- #
#  Self-test (TEST 11: L1 must be deterministic)
# --------------------------------------------------------------------------- #
def _selftest():
    cfg = NominalConfig(v_max=1.0, slow_radius=0.6, goal_tolerance=0.3)
    p, g = np.array([0.0, -4.0]), np.array([0.0, 4.0])
    u1 = nominal_controller(p, g, cfg)
    u2 = nominal_controller(p, g, cfg)
    assert np.allclose(u1, u2), "nominal_controller is not deterministic"
    assert np.linalg.norm(u1) <= cfg.v_max + 1e-9
    # far away -> full speed toward goal
    assert np.allclose(u1, np.array([0.0, 1.0]), atol=1e-6)
    # near goal -> slowed down, still pointing at goal
    p_near = np.array([0.0, 3.8])
    u_near = nominal_controller(p_near, g, cfg)
    assert 0.0 < np.linalg.norm(u_near) < cfg.v_max
    assert np.allclose(u_near / np.linalg.norm(u_near), np.array([0.0, 1.0]), atol=1e-6)
    # dispatcher: the goal kind must reproduce nominal_controller exactly
    assert np.array_equal(nominal_command(cfg, p, g), u1)
    # ORCA nominal: free space -> same as the goal nominal; blocked -> deviates, stays bounded
    ocfg = NominalConfig(kind="orca")
    far = nominal_command(ocfg, p, g, np.zeros(2), 0.3, np.array([[20.0, 20.0]]),
                          np.zeros((1, 2)), np.array([0.3]))
    assert np.allclose(far, nominal_controller(p, g, ocfg), atol=1e-6), "ORCA nominal must equal goal nominal in free space"
    blocked = nominal_command(ocfg, p, g, np.array([0.0, 1.2]), 0.3, np.array([[0.0, -2.5]]),
                              np.array([[0.0, -1.0]]), np.array([0.3]))
    assert np.linalg.norm(blocked) <= ocfg.v_max + 1e-9
    assert not np.allclose(blocked, nominal_controller(p, g, ocfg)), "ORCA nominal ignored a head-on pedestrian"
    print("nominal.py self-test OK")


if __name__ == "__main__":
    _selftest()
