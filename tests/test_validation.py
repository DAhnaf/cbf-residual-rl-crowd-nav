"""
Validation suite. Run this (Section 8 of the notebook) BEFORE launching any
training. Implements every test enumerated in the project spec, section 23.

Requires cvxpy or qpsolvers to be installed (see cbf.py) for the CBF tests;
the nominal/dispatcher/env tests have no such dependency.
"""
import numpy as np

from nominal import nominal_controller, NominalConfig
from cbf import cbf_filter, CBFConfig
from control import compute_control, ArchConfig, MODES, goal_frame_rotation
from crowd_env2 import CrowdNavCBFEnv, EnvConfig


def _mk_env(seed=0, **overrides):
    cfg = EnvConfig(difficulty="medium", **overrides)
    env = CrowdNavCBFEnv(cfg)
    env.reset(seed=seed)
    return env


def _state(env):
    return dict(robot_pos=env.robot_pos, robot_vel=env.robot_vel, robot_radius=env.robot_radius,
                goal_pos=env.robot_goal, peds_pos=env.human_pos, peds_vel=env.human_vel,
                peds_radius=env.human_radius)


# --------------------------------------------------------------------------- #
#  CBF tests 1-9
# --------------------------------------------------------------------------- #
def test_01_safe_command_unchanged():
    cfg = CBFConfig(gamma=1.0, safety_margin=0.1, v_max=1.0)
    u_in = np.array([0.0, 1.0])
    res = cbf_filter(u_in, np.zeros(2), np.array([0., 1.]), 0.3,
                      np.array([[5., 5.]]), np.array([[0., 0.]]), np.array([0.3]), cfg)
    assert np.allclose(res.u_safe, u_in, atol=1e-2), res.u_safe
    assert not res.intervention
    print("TEST 1  (safe command ~unchanged): PASS")


def test_02_unsafe_command_modified():
    cfg = CBFConfig(gamma=1.0, safety_margin=0.1, v_max=1.0)
    u_in = np.array([0.0, 1.0])
    res = cbf_filter(u_in, np.zeros(2), np.array([0., 1.]), 0.3,
                      np.array([[0., 0.6]]), np.array([[0., 0.]]), np.array([0.3]), cfg)
    assert res.intervention and res.intervention_magnitude > 1e-3
    print("TEST 2  (unsafe/approaching command modified): PASS  mag =", round(res.intervention_magnitude, 4))


def test_03_multiple_pedestrians():
    cfg = CBFConfig(gamma=1.0, safety_margin=0.1, v_max=1.0)
    res = cbf_filter(np.array([0., 1.]), np.zeros(2), np.array([0., 1.]), 0.3,
                      np.array([[0., 0.6], [0.3, 0.5]]), np.array([[0., 0.], [0., 0.]]),
                      np.array([0.3, 0.3]), cfg)
    assert res.n_constraints == 2
    print("TEST 3  (multiple pedestrians -> multiple constraints): PASS")


def test_04_velocity_bounds():
    cfg = CBFConfig(gamma=1.0, safety_margin=0.1, v_max=1.0)
    res = cbf_filter(np.array([3.0, 3.0]), np.zeros(2), np.zeros(2), 0.3,
                      np.array([[10., 10.]]), np.array([[0., 0.]]), np.array([0.3]), cfg)
    assert np.linalg.norm(res.u_safe) <= cfg.v_max + 1e-6
    print("TEST 4  (velocity bounds always respected): PASS  |u| =", round(float(np.linalg.norm(res.u_safe)), 4))


def test_05_constraint_satisfaction():
    cfg = CBFConfig(gamma=1.0, safety_margin=0.1, v_max=1.0)
    p_r, v_r, r_r = np.zeros(2), np.array([0., 1.]), 0.3
    p_i, v_i, r_i = np.array([0., 0.6]), np.array([0., 0.]), 0.3
    res = cbf_filter(np.array([0., 1.]), p_r, v_r, r_r, np.array([p_i]), np.array([v_i]), np.array([r_i]), cfg)
    if res.status in ("optimal", "no_constraints"):
        r_safe = r_r + r_i + cfg.safety_margin
        h = float(np.sum((p_r - p_i) ** 2)) - r_safe ** 2
        a = 2 * (p_r - p_i); b = 2 * float(a @ v_i / 2) - cfg.gamma * h
        assert a @ res.u_safe >= b - 1e-3, "constraint violated beyond tolerance"
    print("TEST 5  (constraints satisfied within tolerance when feasible): PASS  status =", res.status)


def test_06_infeasibility_detected():
    """An absurdly tight safety_margin around a very close, fast pedestrian,
    with slack disabled, should be reported as infeasible/solver_error --
    never silently returned as if it were a normal solve."""
    cfg = CBFConfig(gamma=50.0, safety_margin=5.0, v_max=1.0, slack_enabled=False)
    res = cbf_filter(np.array([0., 1.]), np.zeros(2), np.zeros(2), 0.3,
                      np.array([[0., 0.31]]), np.array([[0., 5.]]), np.array([0.3]), cfg)
    assert res.status in ("infeasible", "solver_error"), res.status
    print("TEST 6  (QP infeasibility explicitly detected): PASS  status =", res.status)


def test_07_zero_relative_velocity():
    cfg = CBFConfig()
    res = cbf_filter(np.array([0.5, 0.5]), np.zeros(2), np.zeros(2), 0.3,
                      np.array([[0.5, 0.5]]), np.array([[0., 0.]]), np.array([0.3]), cfg)
    assert not np.any(np.isnan(res.u_safe))
    print("TEST 7  (zero relative velocity -> no NaNs): PASS")


def test_08_near_zero_distance():
    cfg = CBFConfig()
    res = cbf_filter(np.array([0.5, 0.5]), np.zeros(2), np.zeros(2), 0.3,
                      np.array([[1e-7, 1e-7]]), np.array([[0., 0.]]), np.array([0.3]), cfg)
    assert not np.any(np.isnan(res.u_safe))
    print("TEST 8  (near-zero distance -> no numerical instability): PASS")


def test_09_intervention_metric_agrees():
    cfg = CBFConfig(intervention_epsilon=1e-3)
    u_in = np.array([0., 1.])
    res = cbf_filter(u_in, np.zeros(2), np.array([0., 1.]), 0.3,
                      np.array([[0., 0.6]]), np.array([[0., 0.]]), np.array([0.3]), cfg)
    actual_mag = float(np.linalg.norm(res.u_safe - u_in))
    assert abs(actual_mag - res.intervention_magnitude) < 1e-9
    assert res.intervention == (actual_mag > cfg.intervention_epsilon)
    print("TEST 9  (intervention metric agrees with actual command change): PASS")


# --------------------------------------------------------------------------- #
#  Determinism / architecture-isolation tests 10-15
# --------------------------------------------------------------------------- #
def test_10_deterministic_scenarios():
    e1 = _mk_env(seed=7); e2 = _mk_env(seed=7)
    assert np.allclose(e1.human_pos, e2.human_pos) and np.allclose(e1.robot_pos, e2.robot_pos)
    print("TEST 10 (same seed -> deterministic scenario): PASS")


def test_11_l1_deterministic():
    cfg = NominalConfig()
    u1 = nominal_controller(np.array([0., -4.]), np.array([0., 4.]), cfg)
    u2 = nominal_controller(np.array([0., -4.]), np.array([0., 4.]), cfg)
    assert np.array_equal(u1, u2)
    print("TEST 11 (L1 controller is deterministic): PASS")


def test_12_pure_rl_no_nominal():
    """L2's final command must equal the (scaled) raw policy output exactly --
    NOT u_nom and NOT u_nom + anything -- even when the robot sits exactly on
    the goal-seeking ray, where an accidental nominal contribution would be
    easy to miss."""
    env = _mk_env(seed=3)
    arch = ArchConfig(mode="L2")
    raw = np.array([0.3, -0.7])

    class DummyModel:
        def predict(self, obs, deterministic=True):
            return raw, None

    u_final, info = compute_control("L2", _state(env), arch, rl_model=DummyModel(),
                                     obs=np.zeros(env.obs_dim))
    # The command is the scaled policy output expressed in the GOAL-ALIGNED
    # frame the observation uses, mapped back to world coordinates. Asserting
    # the un-rotated form here is what allowed the v5.2 frame mismatch to pass
    # every test while making the policy's task unlearnable.
    R = goal_frame_rotation(_state(env)["robot_pos"], _state(env)["goal_pos"])
    expected = R @ (np.clip(raw, -1.0, 1.0) * arch.nominal_cfg.v_max)
    assert np.allclose(u_final, expected), (u_final, expected)
    assert np.isclose(np.linalg.norm(u_final),
                      np.linalg.norm(np.clip(raw, -1.0, 1.0) * arch.nominal_cfg.v_max)), \
        "rotation must preserve command magnitude"
    assert "u_nom" not in info or info.get("u_nom") is None or not np.allclose(u_final, info.get("u_nom", np.nan))
    print("TEST 12 (pure RL does not use nominal control): PASS")


def test_13_residual_is_sum():
    env = _mk_env(seed=1)
    arch = ArchConfig(mode="L1_RL", residual_limit=0.4)

    class DummyModel:
        def predict(self, obs, deterministic=True):
            return np.array([0.5, -0.5]), None

    u_final, info = compute_control("L1_RL", _state(env), arch, rl_model=DummyModel(),
                                     obs=np.zeros(env.obs_dim))
    assert np.allclose(u_final, info["u_nom"] + info["delta_u"])
    R = goal_frame_rotation(_state(env)["robot_pos"], _state(env)["goal_pos"])
    assert np.allclose(info["delta_u"], R @ (np.array([0.5, -0.5]) * arch.residual_limit))
    # The residual is bounded by residual_limit in EVERY frame -- rotation is
    # an isometry, so the bound the architecture claims still holds.
    assert np.linalg.norm(info["delta_u"]) <= arch.residual_limit * np.sqrt(2) + 1e-9
    print("TEST 13 (residual architecture computes u_nom + delta_u): PASS")


def test_14_full_architecture_is_cbf_of_sum():
    env = _mk_env(seed=1)
    arch = ArchConfig(mode="L1_RL_CBF", residual_limit=0.3)

    class DummyModel:
        def predict(self, obs, deterministic=True):
            return np.array([0.2, 0.1]), None

    u_final, info = compute_control("L1_RL_CBF", _state(env), arch, rl_model=DummyModel(),
                                     obs=np.zeros(env.obs_dim))
    assert info["used_rl"] and info["used_cbf"]
    assert np.allclose(info["u_input"], info["u_nom"] + info["delta_u"])
    assert np.allclose(u_final, info["cbf"].u_safe)
    print("TEST 14 (full architecture computes CBF(u_nom + delta_u)): PASS")


def test_15_l1_cbf_never_calls_rl():
    env = _mk_env(seed=1)
    arch = ArchConfig(mode="L1_CBF")
    called = {"rl": False}

    class TripwireModel:
        def predict(self, *a, **k):
            called["rl"] = True
            raise AssertionError("L1_CBF must never call the RL model")

    u_final, info = compute_control("L1_CBF", _state(env), arch, rl_model=TripwireModel(), obs=None)
    assert not called["rl"] and not info["used_rl"]
    print("TEST 15 (L1_CBF never invokes the RL policy): PASS")


def test_17_action_frame_matches_observation_frame():
    """Observation and action must live in the same frame.

    _observe() rotates the scene so the goal lies along +x, which makes the
    observation exactly invariant to a global rotation of the world. If actions
    were interpreted in world coordinates, two scenes differing only by such a
    rotation would yield identical observations while requiring different
    world-frame commands -- the observation-to-action mapping would not be a
    function and no policy could represent it. This test pins that down: rotate
    the entire world, feed the SAME policy output, and require the resulting
    command to rotate with it.
    """
    import math
    raw = np.array([1.0, 0.0])

    class DummyModel:
        def predict(self, obs, deterministic=True):
            return raw, None

    def run(theta):
        env = _mk_env(seed=7)
        R = np.array([[math.cos(theta), -math.sin(theta)],
                      [math.sin(theta), math.cos(theta)]])
        env.robot_pos = R @ env.robot_pos
        env.robot_goal = R @ env.robot_goal
        env.robot_vel = R @ env.robot_vel
        env.human_pos = (R @ env.human_pos.T).T
        env.human_vel = (R @ env.human_vel.T).T
        obs = env._observe()
        u, _ = compute_control("L2", _state(env), ArchConfig(mode="L2"),
                               rl_model=DummyModel(), obs=obs)
        goal_dir = env.robot_goal - env.robot_pos
        goal_dir = goal_dir / np.linalg.norm(goal_dir)
        return obs, u, goal_dir

    o0, u0, g0 = run(0.0)
    o1, u1, g1 = run(math.pi / 2)

    assert np.allclose(o0, o1, atol=1e-5), "observation is not rotation-invariant"
    # Same action + rotation-invariant observation => command must keep the same
    # bearing RELATIVE TO THE GOAL in both worlds.
    c0 = float(u0 @ g0 / max(np.linalg.norm(u0), 1e-9))
    c1 = float(u1 @ g1 / max(np.linalg.norm(u1), 1e-9))
    assert abs(c0 - c1) < 1e-6, (
        f"action frame does not track the observation frame: "
        f"cos(u, goal) = {c0:.3f} vs {c1:.3f}")
    print("TEST 17 (action frame matches observation frame): PASS  "
          f"cos(u, goal) = {c0:+.3f} in both worlds")


def test_18_reward_budget_is_not_inverted():
    """Succeeding must score better than colliding.

    Guards a class of error no other test catches: the per-step shaping terms
    are configured independently of the terminal goal and collision rewards, so
    rescaling one without the other can silently make collision the rational
    choice. In v5.1 the CBF shaping penalty accumulated to about -1.42 per
    episode against a goal bonus of +1.00 and a collision penalty of -0.25, so
    a successful episode scored -0.42 while an immediate collision scored
    -0.25. The policy was paid to crash.

    The test budgets only the IRREDUCIBLE per-step costs -- the ones a policy
    cannot drive to zero by behaving well. The intervention penalty is the main
    one: the filter fires because the crowd is dense, not because the residual
    misbehaves, so it acts as a near-fixed toll on every episode that crosses
    the crowd. The smoothness penalty is deliberately EXCLUDED, since a
    converged policy drives its own jerk close to zero; that term teaches
    smoothness rather than taxing success.

    Reference values are taken from the measured v5.1 run: roughly 0.7
    intervention rate, mean correction magnitude about 0.6, ~32 steps per
    successful episode.
    """
    from crowd_env2 import EnvConfig
    from config import ProjectConfig

    e = EnvConfig()
    arch = ProjectConfig().arch_config("L1_RL_CBF")

    STEPS, INTERV_RATE, INTERV_MAG = 32, 0.7, 0.6
    per_step = (arch.cbf_intervention_penalty * INTERV_RATE * INTERV_MAG ** 2
                + arch.residual_magnitude_penalty * arch.residual_limit ** 2
                + e.w_time)
    toll = STEPS * per_step
    success_score = e.w_goal - toll

    # Margin, not a bare inequality. The reference values above are averages,
    # so the realised toll has a tail well above them -- the v5.1 run measured
    # -1.42 per episode where this estimator predicts 0.97. Requiring the toll
    # to stay under half the goal bonus keeps that tail from silently crossing
    # the line, and is the invariant worth holding anyway: shaping should
    # modulate the terminal signal, not consume it.
    MAX_TOLL_FRACTION = 0.5
    assert success_score > e.r_collision and toll < MAX_TOLL_FRACTION * e.w_goal, (
        f"reward budget inverted or near-inverted: a typical successful episode "
        f"scores {success_score:+.3f} against {e.r_collision:+.3f} for an "
        f"immediate collision. Irreducible shaping toll is {toll:.3f} over "
        f"{STEPS} steps, i.e. {toll / e.w_goal:.0%} of the goal bonus "
        f"({e.w_goal}); the limit is {MAX_TOLL_FRACTION:.0%}. Rescale "
        f"cbf_intervention_penalty / residual_magnitude_penalty to match w_goal.")
    print(f"TEST 18 (reward budget not inverted): PASS  "
          f"success {success_score:+.2f} > collision {e.r_collision:+.2f}, "
          f"shaping toll {toll:.2f} = {toll / e.w_goal:.0%} of goal bonus")


def test_19_path_length_uses_executed_speed():
    """path_length must integrate the speed actually executed, not commanded.

    The env clamps any command above v_max to the actuator limit. If the speed
    used for bookkeeping is captured before that clamp, path_length -- and so
    path_length_ratio, a reported efficiency metric -- is inflated. The error is
    asymmetric across architectures, which is what makes it a comparison bug
    rather than a cosmetic one: L1 and L1_CBF never exceed v_max (the nominal
    controller and the QP both bound it), while L1_RL fuses a residual of
    magnitude up to residual_limit*sqrt(2) onto the nominal command and exceeds
    v_max on a majority of steps.
    """
    from crowd_env2 import CrowdNavCBFEnv, EnvConfig

    env = CrowdNavCBFEnv(EnvConfig(difficulty="medium"))
    env.reset(seed=0)
    v_max = env.cfg.v_max
    dt = env.cfg.time_step

    n = 12
    over = np.array([3.0 * v_max, 0.0])          # far above the actuator limit
    for _ in range(n):
        _, _, term, trunc, info = env.step(over)
        if term or trunc:
            break
    else:
        # No early termination: path length must equal executed speed * time.
        expected = v_max * dt * n
        assert abs(env._path_length - expected) < 1e-6, (
            f"path_length={env._path_length:.4f} but the robot can only have "
            f"travelled {expected:.4f} at v_max={v_max} over {n} steps -- "
            f"bookkeeping is using the pre-clamp commanded speed.")
        print("TEST 19 (path_length uses executed speed): PASS  "
              f"{env._path_length:.4f} == {expected:.4f}")
        return
    print("TEST 19 (path_length uses executed speed): PASS (episode ended early)")


# --------------------------------------------------------------------------- #
#  v5.5 tests 20-24
# --------------------------------------------------------------------------- #
def test_20_goal_nominal_unchanged():
    """The nominal dispatcher and the observation must be bit-identical to
    v5.4.1 for goal-nominal arms: the 18 reused runs were trained on them."""
    from nominal import nominal_command
    env = _mk_env(seed=3)
    for _ in range(5):
        u = nominal_controller(env.robot_pos, env.robot_goal, env._nominal_cfg)
        assert np.array_equal(nominal_command(env._nominal_cfg, env.robot_pos, env.robot_goal,
                                              env.robot_vel, env.robot_radius, env.human_pos,
                                              env.human_vel, env.human_radius), u)
        obs = env._observe()
        rot = goal_frame_rotation(env.robot_pos, env.robot_goal).T
        un = rot @ u
        assert np.allclose(obs[-2:], np.array([un[0], un[1]]) / env.cfg.vel_scale, atol=1e-6)
        env.step(np.array([0.3, 0.8]))
    print("TEST 20 (goal nominal and observation unchanged from v5.4.1): PASS")


def test_21_residual_axes():
    """Per-axis residual bounds (Study 2A) map the action as documented, and
    the symmetric case is bit-identical to the v5.4.1 box."""
    from control import compute_residual_action
    for a in (np.array([0.3, -0.7]), np.array([-1.0, 1.0]), np.array([1.0, -1.0])):
        assert np.array_equal(compute_residual_action(a, 0.5), np.clip(a, -1, 1) * 0.5)
    ax = (1.2, 0.5, 0.5)
    assert np.allclose(compute_residual_action(np.array([-1.0, 0.0]), 0.5, ax), [-1.2, 0.0])
    assert np.allclose(compute_residual_action(np.array([1.0, -1.0]), 0.5, ax), [0.5, -0.5])
    # in the full architecture: with the goal nominal at v_max, full braking
    # reaches exactly 0 forward speed under auth_brake, and 0.7 m/s under r=0.5
    env = _mk_env(seed=0)
    st = _state(env)

    class _Fixed:
        def predict(self, obs, deterministic=True):
            return np.array([-1.0, 0.0], dtype=np.float32), None

    for axes, expect in ((None, 1.2 - 0.5), ((1.2, 0.5, 0.5), 0.0)):
        arch = ArchConfig(mode="L1_RL", residual_limit=0.5, residual_limit_axes=axes)
        _, info = compute_control("L1_RL", st, arch, rl_model=_Fixed(), obs=env._observe())
        R = goal_frame_rotation(st["robot_pos"], st["goal_pos"])
        fwd = float((R.T @ info["u_input"])[0])
        assert abs(fwd - expect) < 1e-9, f"axes={axes}: forward proposal {fwd}, expected {expect}"
    print("TEST 21 (per-axis residual bounds): PASS")


def test_22_orca_nominal_modes():
    """O1 modes run on the ORCA nominal, observe it, and cannot be built on the
    goal nominal by accident."""
    from config import ProjectConfig
    from control import ArchitectureWrapper, NOMINAL_KIND
    from nominal import nominal_command_from_state
    pc = ProjectConfig()
    for m in MODES:
        a = pc.arch_config(m)
        if NOMINAL_KIND[m] is not None:
            assert a.nominal_cfg.kind == NOMINAL_KIND[m], m
    try:
        ArchConfig(mode="O1_CBF")          # default nominal is the goal one -> must refuse
        raise AssertionError("ArchConfig accepted O1_CBF with the goal nominal")
    except AssertionError as e:
        if "accepted" in str(e):
            raise
    env = CrowdNavCBFEnv(EnvConfig(difficulty="hard"))
    w = ArchitectureWrapper(env, pc.arch_config("O1_RL_CBF"), deterministic=True)
    obs, _ = w.reset(seed=11)
    for _ in range(6):
        st = w._state()
        u = nominal_command_from_state(pc.orca_nominal, st)
        rot = goal_frame_rotation(st["robot_pos"], st["goal_pos"]).T
        assert np.allclose(obs[-2:], (rot @ u) / env.cfg.vel_scale, atol=1e-5), "obs nominal slot is not ORCA's"
        obs, _, term, trunc, info = w.step(np.array([0.2, -0.4], dtype=np.float32))
        assert np.allclose(info["control_info"]["u_nom"], u)
        if term or trunc:
            break
    print("TEST 22 (ORCA-nominal modes wired end to end): PASS")


def test_23_intervention_kinds():
    """Speed trims are told apart from safety corrections."""
    from cbf import summarise_cbf_log, CBF_EPISODE_KEYS
    cfg = CBFConfig()
    far_p = np.array([[30.0, 30.0]]); far_v = np.zeros((1, 2)); rad = np.array([0.3])
    r0 = cbf_filter(np.array([0.2, 0.1]), np.zeros(2), np.zeros(2), 0.3, far_p, far_v, rad, cfg)
    assert r0.intervention_kind == "none", r0.intervention_kind
    r1 = cbf_filter(np.array([2.0, 0.0]), np.zeros(2), np.zeros(2), 0.3, far_p, far_v, rad, cfg)
    assert r1.intervention and r1.intervention_kind == "speed_only", r1.intervention_kind
    near_p = np.array([[1.0, 0.0]]); near_v = np.array([[-1.0, 0.0]])
    r2 = cbf_filter(np.array([1.0, 0.0]), np.zeros(2), np.zeros(2), 0.3, near_p, near_v, rad, cfg)
    assert r2.intervention and r2.intervention_kind == "barrier", r2.intervention_kind
    m = summarise_cbf_log([r0, r1, r2, r2])
    assert set(CBF_EPISODE_KEYS) <= set(m)
    assert abs(m["cbf_intervention_rate"] - 0.75) < 1e-12
    assert abs(m["cbf_speed_trim_rate"] - 0.25) < 1e-12
    assert abs(m["cbf_safety_intervention_rate"] - 0.5) < 1e-12
    print("TEST 23 (intervention kinds: speed trim vs safety correction): PASS")


def test_24_run_tags():
    """Every run tag maps to exactly one configuration; unknown tags raise."""
    from config import (ProjectConfig, pcfg_for_run, parse_run_id, run_id_for, rlim_tag,
                        STUDY_2A_VARIANTS)
    pc = ProjectConfig()
    assert pcfg_for_run(pc, "L1_RL_CBF", "") is pc
    p = pcfg_for_run(pc, "L1_RL_CBF", rlim_tag(1.2))
    assert abs(p.rl.residual_limit - 1.2) < 1e-12 and p.rl.residual_limit_axes is None
    assert pc.rl.residual_limit == 0.5, "pcfg_for_run must not mutate the base config"
    for tag, axes in STUDY_2A_VARIANTS.items():
        a = pcfg_for_run(pc, "L1_RL_CBF", tag).arch_config("L1_RL_CBF")
        assert a.residual_bounds() == tuple(axes)
    for rid in ("L2__seed1", "L1_RL_CBF__rlim1p20__seed2", "O1_RL_CBF__auth_brake__seed0"):
        m, t, s = parse_run_id(rid)
        assert run_id_for(m, s, t) == rid
    try:
        pcfg_for_run(pc, "L1_RL_CBF", "mystery")
        raise AssertionError("unknown tag accepted")
    except ValueError:
        pass
    print("TEST 24 (run tags -> configurations): PASS")


# --------------------------------------------------------------------------- #
#  v7 tests 25-27
# --------------------------------------------------------------------------- #
def _legacy_v6_spawn(cfg, seed):
    """The v6 circle spawner, verbatim, for the bit-identity check."""
    import math
    rng = np.random.default_rng(seed)
    R = cfg.circle_radius; n = cfg.n_humans
    robot = np.array([0.0, -R])
    base = rng.uniform(0.0, 2.0 * math.pi, size=n)
    pos = np.zeros((n, 2)); rad = rng.uniform(*cfg.human_radius_range, size=n)
    rng.uniform(*cfg.human_v_pref_range, size=n)
    for i in range(n):
        for _ in range(100):
            ang = base[i] + rng.uniform(-0.5, 0.5)
            px = R * math.cos(ang) + rng.uniform(-cfg.position_noise, cfg.position_noise)
            py = R * math.sin(ang) + rng.uniform(-cfg.position_noise, cfg.position_noise)
            ok = all(math.hypot(px - pos[j, 0], py - pos[j, 1]) >= rad[i] + rad[j] + 0.3 for j in range(i))
            if ok and math.hypot(px - robot[0], py - robot[1]) < rad[i] + cfg.robot_radius + 0.4:
                ok = False
            if ok:
                break
        pos[i] = (px, py)
    return pos


def test_25_spawner_fixed_and_backward_compatible():
    """<= 8 pedestrians: identical to v6 on the test seeds (so v6 runs reproduce);
    20 pedestrians: no overlapping or robot-touching pedestrians any more."""
    import dataclasses
    for diff in ("easy", "medium", "hard"):
        cfg = EnvConfig(difficulty=diff)
        for sd in range(10_000_000, 10_000_000 + 40):
            env = CrowdNavCBFEnv(cfg); env.reset(seed=sd)
            assert np.array_equal(env.human_pos, _legacy_v6_spawn(cfg, sd)), f"{diff} seed {sd} differs from v6"
            assert env._spawn_redraws == 0
    dense = dataclasses.replace(EnvConfig(difficulty="hard"), difficulty="ood", n_humans=20)
    for sd in range(10_000_000, 10_000_000 + 60):
        env = CrowdNavCBFEnv(dense); env.reset(seed=sd)
        P, r = env.human_pos, env.human_radius
        assert env._spawn_valid
        for i in range(20):
            assert np.linalg.norm(P[i] - env.robot_pos) >= r[i] + env.robot_radius + 0.4 - 1e-9
            for j in range(i):
                assert np.linalg.norm(P[i] - P[j]) >= r[i] + r[j] + 0.3 - 1e-9, f"seed {sd}: overlap {i},{j}"
    print("TEST 25 (spawner: v6-identical at <= 8 pedestrians, no overlaps at 20): PASS")


def test_26_transfer_scenarios():
    """square_crossing starts on a side edge and heads for the opposite one;
    random_goals starts inside the square with a distant goal; both valid."""
    import dataclasses
    base = dataclasses.replace(EnvConfig(difficulty="hard"), difficulty="ood")
    R = base.circle_radius
    for scen in ("square_crossing", "random_goals"):
        cfg = dataclasses.replace(base, scenario=scen)
        for sd in range(10_000_000, 10_000_000 + 30):
            env = CrowdNavCBFEnv(cfg); obs, _ = env.reset(seed=sd)
            assert env._spawn_valid and obs.shape == env.observation_space.shape
            P, G = env.human_pos, env.human_goal
            if scen == "square_crossing":
                assert np.all(np.abs(np.abs(P[:, 0]) - R) <= base.position_noise + 1e-9)
                assert np.all(np.sign(P[:, 0]) == -np.sign(G[:, 0])), "goal not on the opposite edge"
            else:
                assert np.all(np.abs(P) <= R + 1e-9) and np.all(np.linalg.norm(G - P, axis=1) >= R - 1e-9)
            for _ in range(10):
                _, _, te, tr, _ = env.step(np.array([0.0, 1.0]))
                if te or tr:
                    break
    print("TEST 26 (square_crossing / random_goals layouts): PASS")


def test_27_eval_overrides_apply():
    """A crowd override must survive config construction. With a preset name,
    EnvConfig.__post_init__ re-applies the preset and silently undoes it; with
    difficulty="ood" (what evaluate_fixed(env_overrides=...) uses) it holds.
    evaluate_fixed also asserts this itself on every call."""
    import dataclasses
    from crowd_env2 import DIFFICULTY_PRESETS
    base = EnvConfig(difficulty="hard")
    undone = dataclasses.replace(base, n_humans=16)                 # the trap
    assert undone.n_humans == DIFFICULTY_PRESETS["hard"]["n_humans"]
    kept = dataclasses.replace(base, difficulty="ood", **{**DIFFICULTY_PRESETS["hard"], "n_humans": 16,
                                                          "scenario": "square_crossing"})
    env = CrowdNavCBFEnv(kept); env.reset(seed=10_000_000)
    assert env.human_pos.shape[0] == 16 and env.cfg.scenario == "square_crossing"
    assert kept.circle_radius == DIFFICULTY_PRESETS["hard"]["circle_radius"]
    print("TEST 27 (evaluation overrides reach the environment): PASS")


# --------------------------------------------------------------------------- #
#  v7.1 tests 28-30
# --------------------------------------------------------------------------- #
def test_28_square_run_tags():
    """Study 3B tags: 'sq' / 'sq_rlim1p20' train in square crossing at the right
    bound; the plan holds the 39 v7 runs unchanged plus 12 new ones; unknown
    or doubled prefixes raise."""
    from config import (ProjectConfig, pcfg_for_run, parse_run_id, run_id_for, build_train_plan,
                        study3b_tag, STUDY_3B_SCENARIO)
    pc = ProjectConfig()
    p = pcfg_for_run(pc, "O1_RL_CBF", "sq")
    assert p.env.scenario == STUDY_3B_SCENARIO and abs(p.rl.residual_limit - 0.5) < 1e-12
    p = pcfg_for_run(pc, "L1_RL_CBF", study3b_tag(1.2))
    assert p.env.scenario == STUDY_3B_SCENARIO and abs(p.rl.residual_limit - 1.2) < 1e-12
    assert pc.env.scenario == "circle", "pcfg_for_run must not mutate the base config"
    # the preset re-applied by replace() must not disturb the crowd parameters
    assert p.env.n_humans == pc.env.n_humans and p.env.circle_radius == pc.env.circle_radius
    for bad in ("sq_sq", "sqx", "sq_mystery"):
        try:
            pcfg_for_run(pc, "L1_RL_CBF", bad)
            raise AssertionError(f"tag {bad!r} accepted")
        except ValueError:
            pass
    plan_v7 = build_train_plan(pc, include_3b=False)
    plan = build_train_plan(pc)
    assert len(plan_v7) == 39 and plan[:39] == plan_v7 and len(plan) == 51
    for m, s, t in plan[39:]:
        assert t.startswith("sq") and parse_run_id(run_id_for(m, s, t)) == (m, t, s)
        assert pcfg_for_run(pc, m, t).env.scenario == STUDY_3B_SCENARIO
    print("TEST 28 (Study 3B run tags and training plan): PASS")


def test_29_required_bound():
    """The required bound agrees with direct box checks: a box of half-width
    r* contains a safe command, one of half-width r* - tol does not; 0 exactly
    when the nominal itself is safe; inf exactly when no safe command exists."""
    import dataclasses
    from state_analysis import required_bound, proposal_box_has_safe
    from fast_cbf import project_exact
    from cbf import CBFConfig, _linear_constraints
    from nominal import nominal_command_from_state
    ccfg = CBFConfig()
    rng = np.random.default_rng(29)
    n_inf = n_zero = n_mid = 0
    for scen in ("circle", "square_crossing"):
        cfg = dataclasses.replace(EnvConfig(difficulty="hard"), difficulty="ood", scenario=scen)
        for sd in range(20):
            env = CrowdNavCBFEnv(cfg); env.reset(seed=10_000_000 + sd)
            for _ in range(int(rng.integers(0, 25))):
                _, _, te, tr, _ = env.step(rng.uniform(-1.2, 1.2, 2) * 0.8 + (env.robot_goal - env.robot_pos) * 0.1)
                if te or tr:
                    break
            A, b, _ = _linear_constraints(env.robot_pos, env.robot_vel, env.robot_radius,
                                          env.human_pos, env.human_vel, env.human_radius, ccfg)
            Rg = goal_frame_rotation(env.robot_pos, env.robot_goal)
            for kind in ("goal", "orca"):
                g = Rg.T @ nominal_command_from_state(NominalConfig(kind=kind), _state(env))
                r = required_bound(A, b, ccfg.v_max, Rg, g)
                feas = True if A is None else bool(project_exact(np.zeros(2), A, b, ccfg.v_max)[1])
                if not feas:
                    assert r == np.inf; n_inf += 1; continue
                if r == 0.0:
                    assert proposal_box_has_safe(A, b, ccfg.v_max, Rg, g, (0, 0, 0)); n_zero += 1; continue
                n_mid += 1
                assert proposal_box_has_safe(A, b, ccfg.v_max, Rg, g, (r, r, r))
                assert not proposal_box_has_safe(A, b, ccfg.v_max, Rg, g, (r - 0.006,) * 3)
                # the bracketing shortcut gives the same answer as plain bisection
                known = {x: proposal_box_has_safe(A, b, ccfg.v_max, Rg, g, (x, x, x)) for x in (0.1, 0.5, 1.2)}
                assert abs(required_bound(A, b, ccfg.v_max, Rg, g, True, known) - r) <= 0.0051
    assert n_mid > 10, f"too few informative states ({n_mid})"
    print(f"TEST 29 (required bound vs direct box checks; {n_mid} interior, {n_zero} zero, "
          f"{n_inf} infeasible states): PASS")


def test_30_square_layout_survives_training_and_selection():
    """A square-crossing run must train, select its checkpoint and evaluate in
    square crossing: the curriculum's preset swap at every reset, the held-out
    evaluation's config and the fixed evaluation's config all keep the layout."""
    import dataclasses
    from config import ProjectConfig, pcfg_for_run
    from curriculum import DifficultyScheduleWrapper
    from crowd_env2 import DIFFICULTY_PRESETS
    p = pcfg_for_run(ProjectConfig(), "L1_RL_CBF", "sq")
    w = DifficultyScheduleWrapper(CrowdNavCBFEnv(p.env), allowed=("easy", "medium", "hard"), seed=0)
    seen = set()
    for k in range(12):
        w.reset(seed=k)
        e = w.env.unwrapped
        assert e.cfg.scenario == "square_crossing"
        assert np.all(np.abs(np.abs(e.human_pos[:, 0]) - e.cfg.circle_radius) <= e.cfg.position_noise + 1e-9)
        seen.add(w.last_difficulty)
    assert len(seen) >= 2
    for d in ("easy", "medium", "hard"):
        held = dataclasses.replace(p.env, difficulty=d, **DIFFICULTY_PRESETS[d])   # HeldOutEasyEvalCallback._eval_on
        fixed = dataclasses.replace(p.env, difficulty=d, **DIFFICULTY_PRESETS[d])  # rl_utils2._fixed_difficulty_cfg
        assert held.scenario == fixed.scenario == "square_crossing"
        assert held.n_humans == DIFFICULTY_PRESETS[d]["n_humans"]
    print("TEST 30 (square layout kept through curriculum, checkpoint selection and evaluation): PASS")


# Through v5.4.1 this list sat ABOVE tests 17-19, so run_all() never executed
# them: the frame-contract, reward-budget and path-length regression tests the
# changelog relies on had never actually run. The list now comes last.
ALL_TESTS = [test_01_safe_command_unchanged, test_02_unsafe_command_modified,
             test_03_multiple_pedestrians, test_04_velocity_bounds,
             test_05_constraint_satisfaction, test_06_infeasibility_detected,
             test_07_zero_relative_velocity, test_08_near_zero_distance,
             test_09_intervention_metric_agrees, test_10_deterministic_scenarios,
             test_11_l1_deterministic, test_12_pure_rl_no_nominal,
             test_13_residual_is_sum, test_14_full_architecture_is_cbf_of_sum,
             test_15_l1_cbf_never_calls_rl,
             test_17_action_frame_matches_observation_frame,
             test_18_reward_budget_is_not_inverted,
             test_19_path_length_uses_executed_speed,
             test_20_goal_nominal_unchanged, test_21_residual_axes,
             test_22_orca_nominal_modes, test_23_intervention_kinds, test_24_run_tags,
             test_25_spawner_fixed_and_backward_compatible, test_26_transfer_scenarios,
             test_27_eval_overrides_apply,
             test_28_square_run_tags, test_29_required_bound,
             test_30_square_layout_survives_training_and_selection]


def run_all():
    failed = []
    for t in ALL_TESTS:
        try:
            t()
        except Exception as e:
            failed.append((t.__name__, e))
            print(f"{t.__name__}: FAIL -- {e}")
    print(f"\n{len(ALL_TESTS) - len(failed)}/{len(ALL_TESTS)} tests passed.")
    if failed:
        raise AssertionError(f"{len(failed)} validation test(s) failed: {[f[0] for f in failed]}")


if __name__ == "__main__":
    run_all()
