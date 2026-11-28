"""
The control architecture layer.

This module is the ONLY place where "which layers are active" is decided.
Nothing in crowd_env2.py knows about PPO, CBF, or experiment modes -- the
base environment only ever receives a final world-frame velocity command and
advances physics. That separation is what makes it possible to unit-test L1
and the CBF independently (see tests.py) and to guarantee, structurally,
that e.g. "L1_CBF" can never accidentally call the RL policy (TEST 15).

Six architectures in the main study:

    "L1"        u_final = u_nom
    "L2"        u_final = pi_theta(s)                         (pure RL)
    "L1_CBF"    u_final = CBF(u_nom)
    "L1_RL"     u_final = u_nom + pi_theta(s)                 (residual, unfiltered)
    "L1_RL_CBF" u_final = CBF(u_nom + pi_theta(s))             (shielded residual)
    "L2_CBF"    u_final = CBF(pi_theta(s))                     (shielded pure RL)

plus three for Study 2B (v6), identical to their L1 counterparts except that
u_nom comes from the crowd-aware ORCA nominal instead of the goal-seeking one:

    "O1"        u_final = u_nom_orca
    "O1_CBF"    u_final = CBF(u_nom_orca)
    "O1_RL_CBF" u_final = CBF(u_nom_orca + pi_theta(s))

Study 2A (v6) needs no new mode: it is L1_RL_CBF with a residual bound that
differs per axis of the goal frame (ArchConfig.residual_limit_axes).
"""
from dataclasses import dataclass, field
from typing import Optional, Callable
import numpy as np
import gymnasium as gym

from nominal import nominal_controller, nominal_command_from_state, NominalConfig
from cbf import cbf_filter, CBFConfig, CBFResult, summarise_cbf_log

MODES = ("L1", "L2", "L1_CBF", "L1_RL", "L1_RL_CBF", "L2_CBF", "O1", "O1_CBF", "O1_RL_CBF")

# L2_CBF completes the (architecture x filter) design. Without it the study
# has no cell in which the safety filter is applied to an END-TO-END policy,
# so "the filter helps" and "the filter compensates for a residual that lacks
# the authority to avoid triggering it" cannot be told apart. L1_RL_CBF's
# residual runs at 72-83% of its maximum magnitude on average while the CBF's
# own corrections at hard difficulty average 0.694 and peak at 1.678 -- the
# safety layer routinely applies larger changes than the learner is permitted
# to make, which is reason enough not to attribute the gap to the filter.
USES_RL = {"L1": False, "L2": True, "L1_CBF": False, "L1_RL": True, "L1_RL_CBF": True, "L2_CBF": True,
           "O1": False, "O1_CBF": False, "O1_RL_CBF": True}
USES_CBF = {"L1": False, "L2": False, "L1_CBF": True, "L1_RL": False, "L1_RL_CBF": True, "L2_CBF": True,
            "O1": False, "O1_CBF": True, "O1_RL_CBF": True}
USES_RESIDUAL_FUSION = {"L1": False, "L2": False, "L1_CBF": False, "L1_RL": True, "L1_RL_CBF": True, "L2_CBF": False,
                        "O1": False, "O1_CBF": False, "O1_RL_CBF": True}
# Which nominal controller a mode uses (None = no nominal at all). Checked in
# ArchConfig.__post_init__ so an O1 mode can never silently run on the goal
# nominal, or an L1 mode on ORCA.
NOMINAL_KIND = {"L1": "goal", "L1_CBF": "goal", "L1_RL": "goal", "L1_RL_CBF": "goal",
                "L2": None, "L2_CBF": None, "O1": "orca", "O1_CBF": "orca", "O1_RL_CBF": "orca"}


@dataclass
class ArchConfig:
    mode: str
    residual_limit: float = 0.5
    action_frame: str = "goal_aligned"   # "goal_aligned" | "world". Must match the
                                         # frame the observation is expressed in
                                         # (see goal_frame_rotation above). "world"
                                         # is retained only to reproduce the
                                         # pre-5.3 behaviour for the record.     # m/s, bound on ||delta_u|| for residual modes
    cbf_intervention_penalty: float = 0.0    # -lambda_C * ||u_safe - u_input||^2 added to reward
    residual_magnitude_penalty: float = 0.0  # -lambda_R * ||delta_u||^2 added to reward
    personal_space_penalty: float = 0.0      # -w_space * max(0, comfort_dist - min_clearance), continuous proximity shaping
    personal_space_comfort: float = 1.2      # m, matches DRL-VO's d_m comfort-distance convention
    ttc_penalty: float = 0.0                 # -w_ttc * (1 - ttc/horizon) for any pedestrian closing within horizon
    ttc_horizon: float = 3.0                 # s, forecast window (matches the FSRL-style predictive term)
    nominal_cfg: NominalConfig = field(default_factory=NominalConfig)
    cbf_cfg: CBFConfig = field(default_factory=CBFConfig)
    # v6 (Study 2A): per-axis residual bound in the GOAL frame, as
    # (r_back, r_fwd, r_lat): the correction along the goal direction may range
    # over [-r_back, +r_fwd] and sideways over [-r_lat, +r_lat]. None keeps the
    # original symmetric box [-residual_limit, +residual_limit]^2. With the goal
    # nominal at full speed, the slowest proposable forward speed is
    # v_max - r_back, so r_back is the robot's authority to slow down or stop and
    # r_lat its authority to steer around people.
    residual_limit_axes: Optional[tuple] = None

    def __post_init__(self):
        assert self.mode in MODES, f"unknown architecture mode {self.mode!r}, expected one of {MODES}"
        want = NOMINAL_KIND[self.mode]
        if want is not None:
            assert self.nominal_cfg.kind == want, (
                f"{self.mode} must use the {want!r} nominal controller, got {self.nominal_cfg.kind!r} "
                f"-- build ArchConfig through ProjectConfig.arch_config(), which selects it")
        if self.residual_limit_axes is not None:
            assert USES_RESIDUAL_FUSION[self.mode], "residual_limit_axes only applies to residual modes"
            assert self.action_frame == "goal_aligned", "per-axis bounds are defined in the goal frame"
            assert len(self.residual_limit_axes) == 3 and min(self.residual_limit_axes) >= 0, \
                "residual_limit_axes must be (r_back, r_fwd, r_lat), all >= 0"

    def residual_bounds(self) -> tuple:
        """(r_back, r_fwd, r_lat) actually in force for this architecture."""
        if self.residual_limit_axes is not None:
            return tuple(float(x) for x in self.residual_limit_axes)
        r = float(self.residual_limit)
        return (r, r, r)


# --------------------------------------------------------------------------- #
#  Layer functions (each independently testable / importable)
# --------------------------------------------------------------------------- #
def get_rl_action(model, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
    """Raw policy output in [-1, 1]^2 (SB3 Box action space)."""
    action, _ = model.predict(obs, deterministic=deterministic)
    return np.asarray(action, dtype=np.float64).reshape(2)


def goal_frame_rotation(robot_pos, goal_pos) -> np.ndarray:
    """Rotation taking a GOAL-ALIGNED egocentric vector back into world frame.

    CrowdNavCBFEnv._observe() rotates the world so the goal lies along +x, which
    makes the observation exactly invariant to a global rotation of the scene.
    Actions must therefore be interpreted in that SAME frame. Through v5.2 they
    were not: the policy's output was used directly as a world-frame velocity,
    so two scenes differing only by a global rotation produced byte-identical
    observations while requiring opposite world-frame commands. The
    observation-to-correct-action mapping was not a function, and no policy
    could represent it -- the best available behaviour is to average over goal
    bearings, which is exactly the weak, goal-agnostic motion observed.

    This is the reason L1_RL was statistically indistinguishable from L1
    (p = 1.0000): the residual was unlearnable noise, not a weak signal.
    """
    d = np.asarray(goal_pos, dtype=np.float64) - np.asarray(robot_pos, dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return np.eye(2)
    ca, sa = d[0] / n, d[1] / n
    return np.array([[ca, -sa], [sa, ca]])


def compute_residual_action(rl_raw_action: np.ndarray, residual_limit: float,
                            axes: Optional[tuple] = None) -> np.ndarray:
    """Delta_u (goal frame) = policy output (in [-1,1]^2) scaled to the residual bound.

    axes=None: symmetric box, a * residual_limit (bit-identical to v5.4.1).
    axes=(r_back, r_fwd, r_lat): forward component a_x * r_fwd if a_x >= 0 else
    a_x * r_back; lateral component a_y * r_lat. The action space is unchanged,
    so the policy network is the same shape in every Study 2A arm.
    """
    a = np.clip(np.asarray(rl_raw_action, dtype=np.float64).reshape(2), -1.0, 1.0)
    if axes is None:
        return a * residual_limit
    r_back, r_fwd, r_lat = axes
    return np.array([a[0] * (r_fwd if a[0] >= 0.0 else r_back), a[1] * r_lat])


def _proximity_shaping(state: dict, arch: "ArchConfig") -> float:
    """Dense personal-space + time-to-collision shaping, computed from the
    same pedestrian state the CBF constraints use. Returns a (non-positive)
    reward contribution.

    Personal space: a continuous penalty proportional to how far inside the
    comfort radius the nearest pedestrian is -- a graded "too close" signal,
    not just the binary terminal collision event.

        r_space = -w_space * max(0, comfort_dist - min_clearance)

    Time-to-collision: an anticipatory penalty for closing on ANY pedestrian
    within a forecast window, using the closed-form time-to-closest-approach
    for two agents moving at constant relative velocity. This gives a
    "before it happens" signal, complementing personal space's "how close
    right now" signal.

        ttc = -(rel_pos . rel_vel) / ||rel_vel||^2   (time to closest approach, if closing)
        r_ttc = -w_ttc * (1 - ttc / horizon)          for 0 <= ttc <= horizon
    """
    robot_pos, peds_pos = state["robot_pos"], state["peds_pos"]
    robot_vel, peds_vel = state["robot_vel"], state["peds_vel"]
    robot_radius, peds_radius = state["robot_radius"], state["peds_radius"]
    if len(peds_pos) == 0:
        return 0.0

    rel_pos = peds_pos - robot_pos          # (n, 2)
    rel_vel = peds_vel - robot_vel          # (n, 2)
    dist = np.linalg.norm(rel_pos, axis=1)
    clearance = dist - robot_radius - peds_radius

    penalty = 0.0
    if arch.personal_space_penalty > 0:
        intrusion = np.maximum(0.0, arch.personal_space_comfort - clearance)
        penalty -= arch.personal_space_penalty * float(np.max(intrusion))

    if arch.ttc_penalty > 0:
        speed_sq = np.sum(rel_vel ** 2, axis=1)
        closing = np.sum(rel_pos * rel_vel, axis=1) < 0    # negative dot product = closing distance
        with np.errstate(divide="ignore", invalid="ignore"):
            ttc = np.where(speed_sq > 1e-6, -np.sum(rel_pos * rel_vel, axis=1) / np.maximum(speed_sq, 1e-6), np.inf)
        eligible = closing & (ttc >= 0) & (ttc <= arch.ttc_horizon)
        if np.any(eligible):
            worst_ttc = float(np.min(ttc[eligible]))
            penalty -= arch.ttc_penalty * (1.0 - worst_ttc / arch.ttc_horizon)

    return penalty


def fuse_control(u_nom: np.ndarray, delta_u: np.ndarray) -> np.ndarray:
    """u_input = u_nom + delta_u  (TEST 13)."""
    return u_nom + delta_u


def apply_cbf(u_input: np.ndarray, robot_pos, robot_vel, robot_radius,
              peds_pos, peds_vel, peds_radius, cfg: CBFConfig) -> CBFResult:
    return cbf_filter(u_input, robot_pos, robot_vel, robot_radius,
                       peds_pos, peds_vel, peds_radius, cfg)


def compute_control(mode: str, state: dict, arch: ArchConfig,
                     rl_model=None, obs: Optional[np.ndarray] = None,
                     deterministic: bool = True) -> tuple[np.ndarray, dict]:
    """Central dispatcher. `state` must supply the raw physical quantities
    needed by L1/CBF (positions/velocities/radii); `obs` is the RL policy's
    (possibly normalised, goal-aligned) observation vector.

    Returns (u_final, info) where info records exactly which layers ran and
    every intermediate command, so it is impossible to silently mix up
    control architectures (TESTs 12, 14, 15).
    """
    assert mode in MODES
    info = {"mode": mode, "used_rl": False, "used_cbf": False}

    u_nom = None
    if NOMINAL_KIND[mode] is not None:
        u_nom = nominal_command_from_state(arch.nominal_cfg, state)
        info["u_nom"] = u_nom.copy()

    delta_u = None
    if USES_RL[mode]:
        assert rl_model is not None and obs is not None, f"{mode} requires an RL model + observation"
        raw = get_rl_action(rl_model, obs, deterministic=deterministic)
        info["used_rl"] = True
        info["rl_raw_action"] = raw.copy()
        R = (goal_frame_rotation(state["robot_pos"], state["goal_pos"])
             if arch.action_frame == "goal_aligned" else np.eye(2))
        if USES_RESIDUAL_FUSION[mode]:
            delta_u = R @ compute_residual_action(raw, arch.residual_limit, arch.residual_limit_axes)
            info["delta_u"] = delta_u.copy()
        else:
            # Pure RL (L2): the policy output IS the final command (scaled to v_max).
            u_pure = R @ (np.clip(raw, -1.0, 1.0) * arch.nominal_cfg.v_max)

    if mode in ("L1", "O1"):
        u_input = u_nom
    elif mode == "L2":
        u_input = u_pure
    elif mode in ("L1_CBF", "O1_CBF"):
        u_input = u_nom
    elif mode == "L1_RL":
        u_input = fuse_control(u_nom, delta_u)
    elif mode in ("L1_RL_CBF", "O1_RL_CBF"):
        u_input = fuse_control(u_nom, delta_u)
    elif mode == "L2_CBF":
        # Same proposed command as L2; the CBF is applied below via USES_CBF.
        # Its absence here raised UnboundLocalError on u_input, which only
        # surfaced in trace.py (the figure path) because evaluate_fixed drives
        # the env through ArchitectureWrapper, whose dispatch is separate. The
        # reported L2_CBF numbers are unaffected; the trajectory figure simply
        # lost its panel, because record_all_modes swallows per-mode exceptions
        # so one broken arm cannot abort the whole figure.
        u_input = u_pure
    else:
        raise ValueError(f"compute_control: no u_input rule for mode {mode!r}")
    info["u_input"] = u_input.copy()

    if USES_CBF[mode]:
        res = apply_cbf(u_input, state["robot_pos"], state["robot_vel"], state["robot_radius"],
                         state["peds_pos"], state["peds_vel"], state["peds_radius"], arch.cbf_cfg)
        info["used_cbf"] = True
        info["cbf"] = res
        u_final = res.u_safe
    else:
        u_final = u_input

    info["u_final"] = u_final.copy()
    return u_final, info


# --------------------------------------------------------------------------- #
#  Gym wrapper: applies the architecture BEFORE the base env's step().
#  This is what makes "shielded RL training" work -- the transition the base
#  env integrates is always u_final for the selected architecture, while the
#  base env itself (crowd_env2.CrowdNavCBFEnv) contains zero architecture
#  logic. Only used for RL-containing modes; L1 / L1_CBF are evaluated with
#  the plain `rollout_deterministic()` helper below since no policy exists yet.
# --------------------------------------------------------------------------- #
class ArchitectureWrapper(gym.Wrapper):
    def __init__(self, env, arch: ArchConfig, rl_model_getter: Optional[Callable] = None,
                 deterministic: bool = False):
        super().__init__(env)
        assert USES_RL[arch.mode], \
            "ArchitectureWrapper is only needed for RL-containing modes "\
            "(L2 / L1_RL / L1_RL_CBF / L2_CBF / O1_RL_CBF)"
        self.arch = arch
        # The observation carries the nominal command the residual corrects
        # (EnvConfig.include_nominal_action). For an ORCA-nominal arm the env
        # must therefore report the ORCA command, not the goal-seeking one;
        # otherwise the policy would be told one nominal and corrected against
        # another. Goal-nominal arms are left untouched, so their observations
        # stay bit-identical to v5.4.1.
        if arch.nominal_cfg.kind != "goal" and NOMINAL_KIND[arch.mode] is not None:
            env.unwrapped.set_nominal(arch.nominal_cfg)
        self._rl_model_getter = rl_model_getter    # lazy getter so self-play/PPO's own net can be used during training
        self.deterministic = deterministic
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = env.observation_space
        self._last_control_info = None
        self._cbf_episode_log = []
        self._rl_episode_log = []
        self._rho_episode_log = []
        self._penalty_episode_log = []

    def reset(self, **kwargs):
        self._cbf_episode_log = []
        self._rl_episode_log = []
        self._rho_episode_log = []
        self._penalty_episode_log = []
        return self.env.reset(**kwargs)

    def _state(self):
        e = self.env.unwrapped
        return dict(robot_pos=e.robot_pos, robot_vel=e.robot_vel, robot_radius=e.robot_radius,
                    goal_pos=e.robot_goal, peds_pos=e.human_pos, peds_vel=e.human_vel,
                    peds_radius=e.human_radius)

    def step(self, raw_action):
        # `raw_action` is the RL policy's raw [-1,1]^2 output (SB3 calls step
        # with the sampled action during training / model.predict during eval).
        state = self._state()
        u_nom = (nominal_command_from_state(self.arch.nominal_cfg, state)
                 if NOMINAL_KIND[self.arch.mode] is not None
                 else nominal_controller(state["robot_pos"], state["goal_pos"], self.arch.nominal_cfg))
        info = {"mode": self.arch.mode, "used_rl": True, "u_nom": u_nom.copy(),
                "rl_raw_action": np.asarray(raw_action, dtype=np.float64).copy()}

        R = (goal_frame_rotation(state["robot_pos"], state["goal_pos"])
             if self.arch.action_frame == "goal_aligned" else np.eye(2))
        if USES_RESIDUAL_FUSION[self.arch.mode]:
            delta_u = R @ compute_residual_action(raw_action, self.arch.residual_limit,
                                                  self.arch.residual_limit_axes)
            u_input = fuse_control(u_nom, delta_u)
            info["delta_u"] = delta_u.copy()
        else:
            u_input = R @ (np.clip(raw_action, -1.0, 1.0) * self.arch.nominal_cfg.v_max)
        info["u_input"] = u_input.copy()

        if USES_CBF[self.arch.mode]:
            res = apply_cbf(u_input, state["robot_pos"], state["robot_vel"], state["robot_radius"],
                             state["peds_pos"], state["peds_vel"], state["peds_radius"], self.arch.cbf_cfg)
            u_final = res.u_safe
            info["used_cbf"] = True
            info["cbf"] = res
        else:
            u_final = u_input
            info["used_cbf"] = False
        info["u_final"] = u_final.copy()
        self._last_control_info = info

        obs, reward, terminated, truncated, base_info = self.env.step(u_final)
        base_info["control_info"] = info

        # Reward shaping (CBF-RL credit assignment): without this, the reward only
        # ever sees the FINAL,
        # CBF-filtered command, so a residual that leans on the shield to
        # repair a bad u_input pays no cost for having proposed it. Two
        # optional penalty terms (both 0 by default -- see RLConfig/ArchConfig):
        #   - cbf_intervention_penalty: discourages proposing commands the
        #     CBF has to substantially correct
        #   - residual_magnitude_penalty: discourages the residual from just
        #     taking over rather than making a small correction
        extra_penalty = 0.0
        if info["used_cbf"]:
            extra_penalty -= self.arch.cbf_intervention_penalty * float(info["cbf"].intervention_magnitude) ** 2
        if "delta_u" in info:
            extra_penalty -= self.arch.residual_magnitude_penalty * float(np.sum(info["delta_u"] ** 2))

        # Dense proximity shaping (personal-space + time-to-collision), 0 by default.
        # Architectures with a CBF (L1_CBF, L1_RL_CBF) don't need this -- the filter is
        # a real, structural safety mechanism, so the reward doesn't have to also teach
        # collision-avoidance. L2 (pure RL) has no CBF and no nominal anchor, so the
        # reward is the ONLY thing that can teach it proximity-awareness at all; without
        # a dense per-step signal, the only pedestrian-related feedback it ever gets is
        # a sparse terminal -5 at the moment of collision, which is a poor foundation
        # for learning something as directional as "which way to step aside."
        if self.arch.personal_space_penalty > 0 or self.arch.ttc_penalty > 0:
            extra_penalty += _proximity_shaping(state, self.arch)
        reward = reward + extra_penalty

        # Per-step bookkeeping for CBF/RL layer diagnostics, aggregated into
        # the SAME episode_metrics dict the base env already produces at
        # episode end -- so evaluate_fixed()/train_one() can read one
        # uniform schema regardless of which architecture ran.
        if info["used_cbf"]:
            res: CBFResult = info["cbf"]
            self._cbf_episode_log.append(res)
        self._rl_episode_log.append(float(np.linalg.norm(info.get("delta_u", np.zeros(2)))))
        self._penalty_episode_log.append(extra_penalty)
        if "delta_u" in info:
            # rho = ||delta_u|| / (||u_nom|| + eps): is the residual a small correction
            # (rho << 1) or effectively overriding the nominal controller (rho ~ 1 or more)?
            self._rho_episode_log.append(float(np.linalg.norm(info["delta_u"])) /
                                          (float(np.linalg.norm(info["u_nom"])) + 1e-6))

        if (terminated or truncated) and base_info.get("episode_metrics") is not None:
            m = base_info["episode_metrics"]
            m.update(summarise_cbf_log(self._cbf_episode_log))
            if USES_RESIDUAL_FUSION[self.arch.mode] and self._rl_episode_log:
                m["mean_residual_magnitude"] = float(np.mean(self._rl_episode_log))
                m["mean_residual_ratio"] = float(np.mean(self._rho_episode_log))
            m["mean_shaping_penalty"] = float(np.mean(self._penalty_episode_log))
            self._cbf_episode_log = []
            self._rl_episode_log = []
            self._rho_episode_log = []
            self._penalty_episode_log = []

        return obs, reward, terminated, truncated, base_info


# --------------------------------------------------------------------------- #
#  Non-RL rollout (L1, L1_CBF -- no training needed, deterministic policies)
# --------------------------------------------------------------------------- #
def rollout_deterministic(env, mode: str, arch: ArchConfig, seed: int):
    """Roll out a policy-free architecture (L1, L1_CBF, O1, O1_CBF) for one episode."""
    assert not USES_RL[mode]
    obs, _ = env.reset(seed=seed)
    cbf_log = []
    while True:
        e = env.unwrapped
        state = dict(robot_pos=e.robot_pos, robot_vel=e.robot_vel, robot_radius=e.robot_radius,
                     goal_pos=e.robot_goal, peds_pos=e.human_pos, peds_vel=e.human_vel,
                     peds_radius=e.human_radius)
        u_final, info = compute_control(mode, state, arch)
        obs, reward, terminated, truncated, base_info = env.step(u_final)
        if info["used_cbf"]:
            cbf_log.append(log_control_metrics(info))
        if terminated or truncated:
            return base_info.get("episode_metrics", {}), cbf_log


def log_control_metrics(info: dict) -> dict:
    """Extract a flat, CSV-friendly record of one control step's CBF/RL layer
    behaviour. Kept separate from environment metrics (collision, success,
    ...) because "CBF intervention" and "safety violation" are DIFFERENT
    events (TEST 9, and see cbf.py docstring)."""
    rec = {"mode": info["mode"], "used_rl": info["used_rl"], "used_cbf": info["used_cbf"]}
    if info["used_cbf"]:
        res: CBFResult = info["cbf"]
        rec.update(cbf_status=res.status, cbf_solve_time=res.solve_time,
                   cbf_intervention=res.intervention,
                   cbf_intervention_magnitude=res.intervention_magnitude,
                   cbf_n_constraints=res.n_constraints, cbf_slack_used=res.slack_used,
                   cbf_slack_magnitude=res.slack_magnitude, cbf_min_h=res.min_h,
                   cbf_intervention_kind=res.intervention_kind)
    return rec
