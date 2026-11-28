"""
CrowdNavCBFEnv -- base Gymnasium environment for the crowd-navigation task.

step(u_final) receives a final WORLD-FRAME velocity command directly and
performs only dynamics integration, termination checks, reward computation,
and metric bookkeeping -- there is no goal-aligned action rotation, no
nominal-controller call, no RL inference, and no CBF solve inside this file.
The control architecture (L1 / L2 / L1_CBF / L1_RL / L1_RL_CBF) lives
entirely in control.py; this file has no notion of which architecture is
running.

A single reward function (goal arrival, potential-based progress shaping, a
per-step time penalty, an anti-dwelling penalty, the collision penalty, and a
control-effort smoothness term) is shared by every experiment that trains
(L2, L1_RL, L1_RL_CBF), so architecture is the only independent variable
across the comparison. Three difficulty levels (easy/medium/hard) control
crowd density, speed, and spawn geometry only -- never the physics engine.

`include_nominal_action`: optionally appends u_nom (rotated into the same
goal-aligned frame as the rest of the observation) to the observation
vector, for residual RL. This is a pure, deterministic function of
(robot_pos, goal_pos) -- it is NOT "the architecture", it never touches
the RL action or the CBF, so it does not violate the step() separation
rule above.

METRICS NOTE (jerk vs acceleration): acceleration a_t = (v_t - v_{t-1})/dt.
True jerk is j_t = (a_t - a_{t-1})/dt. These are two different physical
quantities and are reported separately and correctly labelled:
`mean_sq_accel` and `mean_sq_jerk`.
"""
from dataclasses import dataclass, field
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from orca import orca_velocity
from nominal import nominal_controller, nominal_command, NominalConfig

# --------------------------------------------------------------------------- #
#  Difficulty presets -- crowd-generation parameters only, never physics.
# --------------------------------------------------------------------------- #
def time_to_collision(rel_pos, rel_vel, combined_radius):
    """Time until two discs of combined radius `combined_radius` touch, given
    relative position and relative velocity, or +inf if they never do.

    Solves ||rel_pos + t*rel_vel||^2 = combined_radius^2 for the smallest
    t >= 0. Ported unchanged from the reward-shaping ablation study so the
    R4 term here is numerically identical to the one validated there.
    """
    c = rel_pos[0] ** 2 + rel_pos[1] ** 2 - combined_radius ** 2
    if c <= 0.0:
        return 0.0                      # already overlapping
    a = rel_vel[0] ** 2 + rel_vel[1] ** 2
    if a < 1e-12:
        return float("inf")             # no relative motion
    b = 2.0 * (rel_pos[0] * rel_vel[0] + rel_pos[1] * rel_vel[1])
    if b >= 0.0:
        return float("inf")             # separating
    disc = b * b - 4.0 * a * c
    if disc <= 0.0:
        return float("inf")             # miss
    t = (-b - disc ** 0.5) / (2.0 * a)
    return float(t) if t >= 0.0 else float("inf")


DIFFICULTY_PRESETS = {
    "easy":   dict(n_humans=3, circle_radius=4.0, position_noise=0.3,
                   human_v_pref_range=(0.6, 0.9)),
    "medium": dict(n_humans=5, circle_radius=4.0, position_noise=0.5,
                   human_v_pref_range=(0.8, 1.2)),
    "hard":   dict(n_humans=8, circle_radius=4.5, position_noise=0.7,
                   human_v_pref_range=(1.0, 1.6)),
}


@dataclass
class EnvConfig:
    # --- scenario -------------------------------------------------------
    difficulty: str = "medium"          # "easy" | "medium" | "hard" -- sets the fields below
    n_humans: int = 5
    circle_radius: float = 4.0
    position_noise: float = 0.5
    robot_radius: float = 0.3
    human_radius_range: tuple = (0.3, 0.4)
    v_max: float = 1.2                  # robot max speed (m/s) -- see NominalConfig.v_max
                                        # for why this is 1.2 and not 1.0.
    human_v_pref_range: tuple = (0.8, 1.2)
    robot_visible: bool = False          # invisible-robot setting (standard, harder)
    # v7: crowd layout. "circle" is the circle-crossing benchmark every run was
    # trained on (unchanged). "square_crossing": each pedestrian starts on the
    # left or right edge of a square of half-width circle_radius and walks to a
    # random point on the opposite edge, so traffic crosses the robot's path from
    # the sides instead of converging on one centre point. "random_goals": start
    # and goal drawn uniformly in the same square (goal >= half-width away).
    scenario: str = "circle"
    # v7: a pedestrian that cannot be placed validly (no overlap, clear of the
    # robot) within 100 tries makes the whole scenario be redrawn, up to this many
    # times. Through v6 it was placed anyway, overlapping: 19% of 20-pedestrian
    # scenarios were invalid. With <= 8 pedestrians no redraw is ever needed on the
    # test, held-out or tuning seeds, so those scenarios are bit-identical to v6.
    max_spawn_redraws: int = 200

    # --- time -------------------------------------------------------------
    time_step: float = 0.25
    time_limit: float = 25.0

    # --- ORCA (humans) ------------------------------------------------------
    orca_time_horizon: float = 5.0
    orca_neighbour_dist: float = 10.0
    human_goal_tolerance: float = 0.3

    # --- termination --------------------------------------------------------
    goal_tolerance: float = 0.3

    # --- reward coefficients (ONE reward, shared by every RL experiment) ----
    # ----- reward weights -------------------------------------------------
    # Rescaled in v5.1 to the specification validated by the companion
    # reward-shaping ablation study, which reached 96.7% +/- 2.1 success
    # (5 seeds, 0% timeout) on a scenario identical to this project's MEDIUM
    # preset. Every weight below is expressed on the same scale as that study
    # (terminal goal bonus = 1.0), because the ablation established that the
    # RATIOS between these terms, not their absolute size, determine whether
    # the policy learns to navigate at all.
    #
    # What that study found, and why each number is what it is:
    #   * Removing the jerk term alone (A5_no-jerk) collapsed success from
    #     96.7% to 12.9% with 87% timeouts, even with the full proximity
    #     reward present. Without an action-smoothness cost PPO converges on a
    #     high-frequency oscillating policy that burns the clock without
    #     displacing. It is the single most load-bearing shaping term.
    #   * Goal-only (B1_sparse-only) gave 0.0% success / 99.9% timeout, and
    #     goal+distance (B2) gave 0.04% / 99.8%. At least one proximity term
    #     is required on top of progress shaping.
    #   * Personal-space and TTC are individually near-redundant (94.7% with
    #     space removed, 95.0% with TTC removed) but jointly necessary.
    w_goal: float = 1.0                 # R1  terminal success bonus
    w_progress: float = 0.15            # R2  potential-based progress shaping
    w_space: float = 0.20               # R3  personal-space (proxemic) penalty
    w_ttc: float = 0.02                 # R4  time-to-collision penalty
    w_smooth: float = 0.02              # R5  action-smoothness (jerk) penalty
    w_time: float = 0.0                 # per-step time penalty; the validated
                                        # spec has none -- progress shaping plus
                                        # the jerk term already price delay, and
                                        # at the old 0.01 with w_goal=1.0 a full
                                        # 100-step episode accrued -1.0, i.e. it
                                        # cancelled the entire goal bonus.
    r_comfort: float = 0.5              # personal-space radius (surface distance, m)
    ttc_threshold: float = 3.0          # tau_min (s) below which R4 applies
    ttc_epsilon: float = 0.2            # softening constant in the 1/tau term
    r_collision: float = -0.25          # terminal collision penalty. Was -5.0,
                                        # i.e. 1.0x the goal bonus vs the
                                        # validated 0.25x. A collision penalty
                                        # that dominates the goal bonus makes
                                        # "never approach the crowd" the
                                        # rational policy, which is precisely
                                        # the degenerate behaviour observed.
    w_dwell: float = 0.01      # loitering penalty; rescaled with the rest (was 0.05 at w_goal=5.0)
                                # (reuses the SAME deadlock_disp_thresh/deadlock_speed_thresh/deadlock_window_s
                                # definition as the deadlock METRIC below, so "dwelling" means one thing
                                # everywhere in this codebase -- without an active cost for standing still,
                                # potential-based progress shaping alone does not discourage a policy from
                                # settling on "never approach the crowd" as a locally-safe, globally-useless optimum)
    gamma: float = 0.99        # discount used inside the potential-based shaping term

    # --- observation --------------------------------------------------------
    pos_scale: float = 6.0
    vel_scale: float = 1.5
    include_nominal_action: bool = True   # append rotated u_nom to the observation (residual RL hint)
    max_humans: int = 8    # fixed pedestrian observation-slot count (= hard preset's
                            # n_humans), independent of the scenario's actual n_humans. Needed so a
                            # single policy has one fixed obs_dim across easy/medium/hard -- required
                            # for curriculum training and for evaluating one trained
                            # model across all three difficulty levels. Slots
                            # beyond the real n_humans are padded with a far-away, zero-velocity,
                            # zero-radius dummy pedestrian (sorted last since it is always farthest).

    # --- deadlock detection ---------------------------------------------------
    deadlock_window_s: float = 4.0     # look-back window
    deadlock_disp_thresh: float = 0.15 # m, net displacement over the window counted as "stuck"
    deadlock_speed_thresh: float = 0.08  # m/s, mean speed over the window counted as "stuck"

    # --- safety metric definitions (independent of any CBF that may run) ----
    safety_violation_margin: float = 0.0   # clearance < this counts as a violation (0 = physical contact)

    # --- misc -----------------------------------------------------------------
    record_trajectory: bool = False

    def __post_init__(self):
        if self.difficulty in DIFFICULTY_PRESETS:
            for k, v in DIFFICULTY_PRESETS[self.difficulty].items():
                setattr(self, k, v)


def point_to_segment_dist(x1, y1, x2, y2, px, py):
    dx, dy = x2 - x1, y2 - y1
    denom = dx * dx + dy * dy
    if denom < 1e-12:
        return math.hypot(px - x1, py - y1)
    u = ((px - x1) * dx + (py - y1) * dy) / denom
    u = min(1.0, max(0.0, u))
    return math.hypot(px - (x1 + u * dx), py - (y1 + u * dy))


class CrowdNavCBFEnv(gym.Env):
    """Base environment. step() receives a FINAL world-frame velocity command
    and does ONLY: integrate dynamics, detect collision/success/timeout,
    compute reward, compute observation, record metrics. No controller, no
    RL, no CBF logic lives here -- see control.py."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, cfg: EnvConfig = None, render_mode=None):
        super().__init__()
        self.cfg = cfg if cfg is not None else EnvConfig()
        self.render_mode = render_mode
        c = self.cfg

        # max_humans is the number of OBSERVATION SLOTS, not a cap on crowd
        # size: _observe() keeps the nearest max_humans pedestrians and pads
        # only when there are fewer. n_humans > max_humans is therefore
        # well-defined (the policy sees its nearest neighbours) and is used
        # by the out-of-distribution evaluation.
        self.max_steps = int(round(c.time_limit / c.time_step))
        self._nominal_cfg = NominalConfig(v_max=c.v_max, goal_tolerance=c.goal_tolerance)
        self.obs_dim = 5 + 7 * c.max_humans + (2 if c.include_nominal_action else 0)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
        # Final world-frame velocity command; generous bound, physically clipped to v_max inside step().
        self.action_space = spaces.Box(low=-2.0 * c.v_max, high=2.0 * c.v_max, shape=(2,), dtype=np.float32)

        self._rng = np.random.default_rng(0)
        self.trajectory = []

    def set_nominal(self, nominal_cfg: NominalConfig):
        """Choose which nominal command the observation reports (v5.5).

        Only the observation uses this; the command actually executed is
        decided by the control layer. ArchitectureWrapper calls it for
        ORCA-nominal architectures so that the policy observes the same
        nominal command its residual is added to.
        """
        self._nominal_cfg = nominal_cfg

    # ---------------------------------------------------------------- reset --
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        c = self.cfg
        rng = self._rng
        R = c.circle_radius

        self.robot_pos = np.array([0.0, -R], dtype=np.float64)
        self.robot_goal = np.array([0.0, R], dtype=np.float64)
        self.robot_vel = np.zeros(2, dtype=np.float64)
        self.robot_radius = c.robot_radius

        redraws, valid = 0, self._draw_humans(rng)
        while not valid and redraws < c.max_spawn_redraws:
            redraws += 1
            valid = self._draw_humans(rng)
        self._spawn_redraws, self._spawn_valid = redraws, valid

        self.step_count = 0
        self.prev_dist_to_goal = float(np.linalg.norm(self.robot_pos - self.robot_goal))
        self.straight_line_dist = self.prev_dist_to_goal

        self._path_length = 0.0
        self._min_clearance = math.inf
        self._violation_steps = 0
        self._prev_vel = np.zeros(2)
        self._prev_accel = np.zeros(2)
        self._sq_accel_sum = 0.0
        self._sq_jerk_sum = 0.0
        self._prev_u_final = np.zeros(2)

        win = max(1, int(round(c.deadlock_window_s / c.time_step)))
        self._deadlock_win = win     # stored so step() can require a full window of REAL history
                                      # before ever flagging "dwelling" -- otherwise the pre-filled
                                      # history below (identical copies of the start position) would
                                      # spuriously read as "already stuck" on every episode's first
                                      # step, regardless of the action taken.
        self._pos_hist = [self.robot_pos.copy()] * win
        self._speed_hist = [0.0] * win
        self._deadlock_steps = 0

        self.trajectory = [self._snapshot()] if c.record_trajectory else []
        return self._observe(), {}

    # ----------------------------------------------------------------- step --
    def step(self, u_final):
        c = self.cfg
        dt = c.time_step
        u_final = np.asarray(u_final, dtype=np.float64).reshape(2)
        speed = float(np.linalg.norm(u_final))
        if speed > c.v_max + 1e-9:
            u_final = u_final / speed * c.v_max     # physical actuator limit (last line of defence)
            # Re-measure AFTER the clamp. `speed` feeds path_length and the
            # deadlock speed history below, both of which must describe the
            # motion the robot actually executed, not the command it was sent.
            # This matters asymmetrically across architectures and so biased a
            # reported metric: L1 and L1_CBF never exceed v_max (the nominal
            # controller and the QP both bound it), but L1_RL fuses an
            # unbounded-magnitude residual onto the nominal command and exceeds
            # it on roughly 60% of steps at medium difficulty, by about 1.22x.
            # path_length, and therefore path_length_ratio, was inflated for
            # exactly the arms whose efficiency the study compares.
            speed = float(np.linalg.norm(u_final))

        # ---- 1. humans act (ORCA) --------------------------------------------
        human_new_vel = self._orca_step()

        # ---- 2. collision / clearance over the whole timestep (swept) -------
        collision = False
        min_clear_step = math.inf
        for i in range(c.n_humans):
            rp = self.human_pos[i] - self.robot_pos
            rv = human_new_vel[i] - u_final
            d = point_to_segment_dist(rp[0], rp[1], rp[0] + rv[0] * dt, rp[1] + rv[1] * dt, 0.0, 0.0)
            clearance = d - (self.robot_radius + self.human_radius[i])
            min_clear_step = min(min_clear_step, clearance)
            if clearance < c.safety_violation_margin:
                collision = True
        self._min_clearance = min(self._min_clearance, min_clear_step)
        if min_clear_step < c.safety_violation_margin:
            self._violation_steps += 1

        # ---- 3. reward (unified, single formula for every RL experiment) ----
        # Dwelling check uses the TRAILING history as of the START of this step
        # (i.e. before this step's own outcome is appended below) -- penalizes
        # having already been stuck for deadlock_window_s, using the exact same
        # definition as the deadlock METRIC in step 6, just evaluated one step
        # earlier so it can feed into this step's reward.
        net_disp_pre = float(np.linalg.norm(self._pos_hist[-1] - self._pos_hist[0]))
        mean_speed_pre = float(np.mean(self._speed_hist))
        dwelling = (self.step_count >= self._deadlock_win
                    and net_disp_pre < c.deadlock_disp_thresh and mean_speed_pre < c.deadlock_speed_thresh)

        next_pos = self.robot_pos + u_final * dt
        reward, parts = self._compute_reward(u_final, next_pos, collision, dwelling,
                                             human_vel=human_new_vel)

        # ---- 4. integrate ------------------------------------------------------
        self.robot_pos = next_pos
        self.robot_vel = u_final
        self.human_pos = self.human_pos + human_new_vel * dt
        self.human_vel = human_new_vel
        self._respawn_human_goals()

        # ---- 5. smoothness bookkeeping: TRUE jerk vs mean-sq-accel -----------
        accel = (u_final - self._prev_vel) / dt
        jerk = (accel - self._prev_accel) / dt
        self._sq_accel_sum += float(np.sum(accel ** 2))
        self._sq_jerk_sum += float(np.sum(jerk ** 2))
        self._prev_vel = u_final.copy()
        self._prev_accel = accel.copy()
        self._path_length += speed * dt
        self._prev_u_final = u_final.copy()

        # ---- 6. deadlock detection (sliding window of displacement/speed) ---
        self._pos_hist.append(self.robot_pos.copy()); self._pos_hist.pop(0)
        self._speed_hist.append(speed); self._speed_hist.pop(0)
        net_disp = float(np.linalg.norm(self._pos_hist[-1] - self._pos_hist[0]))
        mean_speed = float(np.mean(self._speed_hist))
        is_deadlocked_now = (net_disp < c.deadlock_disp_thresh and mean_speed < c.deadlock_speed_thresh)
        if is_deadlocked_now:
            self._deadlock_steps += 1

        self.step_count += 1
        dist_to_goal = float(np.linalg.norm(self.robot_pos - self.robot_goal))
        self.prev_dist_to_goal = dist_to_goal

        # ---- 7. termination ----------------------------------------------------
        success = dist_to_goal < c.goal_tolerance
        terminated = bool(collision or success)
        truncated = bool((not terminated) and self.step_count >= self.max_steps)

        if success:
            reward += c.w_goal
            parts["goal"] = c.w_goal
        elif collision:
            reward += c.r_collision
            parts["collision"] = c.r_collision

        info = {"reward_parts": parts}
        if terminated or truncated:
            info["episode_metrics"] = self._episode_metrics(success, collision, truncated)
        if c.record_trajectory:
            self.trajectory.append(self._snapshot())
        return self._observe(), float(reward), terminated, truncated, info

    # --------------------------------------------------------------- reward --
    def _compute_reward(self, u_final, next_pos, collision, dwelling=False, human_vel=None):
        """The ONE reward function, used identically for L2, L1_RL and
        L1_RL_CBF training. Components:
          1. goal arrival        -- terminal bonus, added in step()
          2. progress            -- potential-based shaping (Ng et al. 1999),
                                     policy-invariant, does not reward "loitering"
          3. time efficiency     -- small constant per-step penalty
          4. collision/safety    -- terminal penalty, added in step()
          5. smoothness          -- control-effort penalty on this step's command
          6. dwelling            -- active penalty for standing off / not approaching
                                     (targets the "safe but useless" degenerate policy
                                     that pure potential-based progress shaping alone
                                     does not discourage -- it only rewards net
                                     displacement toward the goal, so a policy that
                                     never moves pays only the tiny per-step time
                                     penalty; this makes that strategy measurably worse
                                     once sustained for deadlock_window_s)
        """
        c = self.cfg
        parts = {"goal": 0.0, "progress": 0.0, "space": 0.0, "ttc": 0.0,
                 "time": 0.0, "smooth": 0.0, "collision": 0.0, "dwell": 0.0}

        # --- R2: potential-based progress shaping ----------------------------
        phi_s = -self.prev_dist_to_goal
        phi_s_next = -float(np.linalg.norm(next_pos - self.robot_goal))
        parts["progress"] = c.w_progress * (c.gamma * phi_s_next - phi_s)

        # --- R3/R4: personal-space and time-to-collision ---------------------
        # Applied to EVERY architecture. Through v5.0 these two terms existed
        # only as an L2-specific add-on in control.py, on the reasoning that
        # withholding them from the CBF-filtered arms isolated what the filter
        # contributes. In practice it confounded the comparison instead: the
        # residual had no dense signal about where pedestrians were, so it
        # could not learn avoidance and the filter necessarily carried the
        # whole burden. Whatever gap remains between L1_RL and L1_RL_CBF now
        # reflects the filter rather than an asymmetry we imposed ourselves.
        if (c.w_space > 0.0 or c.w_ttc > 0.0) and human_vel is not None:
            space_pen, ttc_pen = 0.0, 0.0
            for i in range(c.n_humans):
                rel_pos = self.human_pos[i] - self.robot_pos
                rel_vel = human_vel[i] - u_final
                comb_r = self.robot_radius + self.human_radius[i]
                d_surface = float(np.linalg.norm(rel_pos)) - comb_r

                if c.w_space > 0.0 and d_surface < c.r_comfort:
                    space_pen += (c.r_comfort - max(d_surface, 0.0)) ** 2

                if c.w_ttc > 0.0:
                    tau = time_to_collision(rel_pos, rel_vel, comb_r)
                    if tau < c.ttc_threshold:
                        ttc_pen += (1.0 / (tau + c.ttc_epsilon)
                                    - 1.0 / (c.ttc_threshold + c.ttc_epsilon))
            parts["space"] = -c.w_space * space_pen
            parts["ttc"] = -c.w_ttc * ttc_pen

        parts["time"] = -c.w_time

        # --- R5: action-smoothness (jerk) ------------------------------------
        parts["smooth"] = -c.w_smooth * float(np.sum((u_final - self._prev_u_final) ** 2))

        parts["dwell"] = -c.w_dwell if dwelling else 0.0

        return sum(parts.values()), parts

    # ----------------------------------------------------------------- ORCA --
    def _orca_step(self):
        c = self.cfg
        n = c.n_humans
        new_vel = np.zeros((n, 2))
        agents = [(tuple(self.human_pos[i]), tuple(self.human_vel[i]), float(self.human_radius[i]))
                  for i in range(n)]
        robot_agent = (tuple(self.robot_pos), tuple(self.robot_vel), self.robot_radius)
        for i in range(n):
            to_goal = self.human_goal[i] - self.human_pos[i]
            d = float(np.linalg.norm(to_goal))
            pref = tuple(to_goal / d * min(self.human_v_pref[i], d / c.time_step)) if d > 1e-6 else (0.0, 0.0)
            neighbours = [agents[j] for j in range(n) if j != i]
            if c.robot_visible:
                neighbours.append(robot_agent)
            new_vel[i] = orca_velocity(pos=agents[i][0], vel=agents[i][1], radius=agents[i][2],
                                        pref_vel=pref, max_speed=float(self.human_v_pref[i]),
                                        neighbours=neighbours, time_horizon=c.orca_time_horizon,
                                        time_step=c.time_step, neighbour_dist=c.orca_neighbour_dist)
        return new_vel

    def _valid_spawn(self, i, px, py):
        c = self.cfg
        for j in range(i):
            min_d = self.human_radius[i] + self.human_radius[j] + 0.3
            if math.hypot(px - self.human_pos[j, 0], py - self.human_pos[j, 1]) < min_d:
                return False
        d_rob = math.hypot(px - self.robot_pos[0], py - self.robot_pos[1])
        return d_rob >= self.human_radius[i] + self.robot_radius + 0.4

    def _draw_humans(self, rng) -> bool:
        """Place every pedestrian; return True only if all placements are valid.

        The circle branch consumes the random stream exactly as v6 did, so any
        scenario that v6 placed validly is reproduced bit for bit."""
        c = self.cfg
        n = c.n_humans
        R = c.circle_radius
        if c.scenario == "circle":
            base_angles = rng.uniform(0.0, 2.0 * math.pi, size=n)
        self.human_pos = np.zeros((n, 2))
        self.human_goal = np.zeros((n, 2))
        self.human_vel = np.zeros((n, 2))
        self.human_radius = rng.uniform(*c.human_radius_range, size=n)
        self.human_v_pref = rng.uniform(*c.human_v_pref_range, size=n)
        all_ok = True
        for i in range(n):
            ok = False
            if c.scenario == "circle":
                for _ in range(100):
                    ang = base_angles[i] + rng.uniform(-0.5, 0.5)
                    px = R * math.cos(ang) + rng.uniform(-c.position_noise, c.position_noise)
                    py = R * math.sin(ang) + rng.uniform(-c.position_noise, c.position_noise)
                    ok = self._valid_spawn(i, px, py)
                    if ok:
                        break
                self.human_pos[i] = (px, py)
                self.human_goal[i] = (-px, -py)
            elif c.scenario == "square_crossing":
                side = 1.0 if rng.uniform() < 0.5 else -1.0
                for _ in range(100):
                    px = side * R + rng.uniform(-c.position_noise, c.position_noise)
                    py = rng.uniform(-R, R)
                    ok = self._valid_spawn(i, px, py)
                    if ok:
                        break
                self.human_pos[i] = (px, py)
                self.human_goal[i] = (-side * R + rng.uniform(-c.position_noise, c.position_noise),
                                      rng.uniform(-R, R))
            elif c.scenario == "random_goals":
                for _ in range(100):
                    px, py = rng.uniform(-R, R), rng.uniform(-R, R)
                    ok = self._valid_spawn(i, px, py)
                    if ok:
                        break
                self.human_pos[i] = (px, py)
                self.human_goal[i] = self._random_goal_far_from(np.array([px, py]), rng)
            else:
                raise ValueError(f"unknown scenario {c.scenario!r}")
            all_ok = all_ok and ok
        return all_ok

    def _random_goal_far_from(self, p, rng):
        R = self.cfg.circle_radius
        for _ in range(100):
            g = rng.uniform(-R, R, size=2)
            if np.linalg.norm(g - p) >= R:
                return g
        return -p

    def _respawn_human_goals(self):
        c = self.cfg
        for i in range(c.n_humans):
            if np.linalg.norm(self.human_pos[i] - self.human_goal[i]) < c.human_goal_tolerance:
                if c.scenario == "circle":
                    self.human_goal[i] = -self.human_pos[i]          # v6 behaviour, unchanged
                elif c.scenario == "square_crossing":
                    s = -1.0 if self.human_pos[i, 0] > 0 else 1.0
                    self.human_goal[i] = (s * c.circle_radius, self._rng.uniform(-c.circle_radius, c.circle_radius))
                else:
                    self.human_goal[i] = self._random_goal_far_from(self.human_pos[i], self._rng)

    # ---------------------------------------------------------- observation --
    def _observe(self):
        c = self.cfg
        dgv = self.robot_goal - self.robot_pos
        dg = float(np.linalg.norm(dgv))
        ang = math.atan2(dgv[1], dgv[0])
        ca, sa = math.cos(-ang), math.sin(-ang)
        rot = np.array([[ca, -sa], [sa, ca]])

        vr = rot @ self.robot_vel
        obs = [dg / c.pos_scale, c.v_max / c.vel_scale, self.robot_radius, vr[0] / c.vel_scale, vr[1] / c.vel_scale]

        rows = []
        for i in range(c.n_humans):
            rel = rot @ (self.human_pos[i] - self.robot_pos)
            hv = rot @ self.human_vel[i]
            da = float(np.linalg.norm(self.human_pos[i] - self.robot_pos))
            rows.append((da, [rel[0] / c.pos_scale, rel[1] / c.pos_scale, hv[0] / c.vel_scale, hv[1] / c.vel_scale,
                               float(self.human_radius[i]), da / c.pos_scale,
                               (da - self.robot_radius - float(self.human_radius[i])) / c.pos_scale]))
        rows.sort(key=lambda r: r[0])
        # Keep only the nearest max_humans pedestrians. Inside the training
        # presets n_humans <= max_humans so this never binds, but it is what
        # makes the observation well-defined for ANY crowd size -- a
        # precondition for evaluating a trained checkpoint out of distribution
        # at densities above every preset, and a guard against a silent
        # obs_dim mismatch if n_humans ever exceeds the slot count.
        rows = rows[:c.max_humans]
        for _, r in rows:
            obs.extend(r)
        # Pad to a fixed max_humans slots (see EnvConfig.max_humans docstring above).
        n_pad = c.max_humans - min(c.n_humans, c.max_humans)
        if n_pad > 0:
            # Padding value is expressed in the SAME normalised units as the real
            # slots, which are already divided by pos_scale. Through v5.1 this
            # read `4.0 * c.pos_scale`, i.e. 24.0, while every real feature lies
            # in roughly [0, 1.5]. Because the number of padded slots varies with
            # difficulty (5 at easy, 3 at medium, 0 at hard), the network saw
            # input distributions whose magnitude differed by more than an order
            # of magnitude between curriculum stages -- max|obs| was 24.0 at easy
            # and 1.5 at hard. 4.0 here corresponds to 24 m, far beyond any
            # pedestrian in a 4.5 m spawn circle, while keeping every input on
            # one scale.
            pad_dist = 4.0
            obs.extend([pad_dist, 0.0, 0.0, 0.0, 0.0, pad_dist, pad_dist] * n_pad)

        if c.include_nominal_action:
            # nominal_command dispatches on the configured kind; for the default
            # goal nominal it is exactly nominal_controller (v5.4.1 behaviour).
            u_nom = nominal_command(self._nominal_cfg, self.robot_pos, self.robot_goal, self.robot_vel,
                                    self.robot_radius, self.human_pos, self.human_vel, self.human_radius)
            u_nom_rot = rot @ u_nom
            obs.extend([u_nom_rot[0] / c.vel_scale, u_nom_rot[1] / c.vel_scale])

        return np.asarray(obs, dtype=np.float32)

    # ---------------------------------------------------------- bookkeeping --
    def _snapshot(self):
        return {"robot": self.robot_pos.copy(), "humans": self.human_pos.copy(),
                "hr": self.human_radius.copy(), "goal": self.robot_goal.copy()}

    def _episode_metrics(self, success, collision, truncated):
        c = self.cfg
        T = max(self.step_count, 1)
        deadlocked = self._deadlock_steps >= max(1, int(round(c.deadlock_window_s / c.time_step)))
        return {
            "success": float(success),
            "collision": float(collision),
            "timeout": float(truncated),
            "safety_violation": float(self._violation_steps > 0),
            "safety_violation_rate": self._violation_steps / T,
            "min_clearance": float(self._min_clearance) if math.isfinite(self._min_clearance) else float("nan"),
            "deadlock": float(deadlocked),
            "deadlock_steps": float(self._deadlock_steps),
            "nav_time": self.step_count * c.time_step,
            "path_length": self._path_length,
            "path_length_ratio": self._path_length / max(self.straight_line_dist, 1e-6),
            "mean_sq_accel": self._sq_accel_sum / T,
            "mean_sq_jerk": self._sq_jerk_sum / T,
            "steps": T,
            "spawn_redraws": int(getattr(self, "_spawn_redraws", 0)),   # v7
            "spawn_valid": float(getattr(self, "_spawn_valid", True)),
        }
