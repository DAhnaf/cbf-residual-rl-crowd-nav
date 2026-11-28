"""
Layer 3 -- Control Barrier Function (CBF) safety filter.

Robot is holonomic:  p_dot_r = u.

For each pedestrian i, define the barrier function on squared surface
distance (deliberately squared-distance, not distance, so nothing here ever
divides by ||p_r - p_i|| -- this is what keeps the filter numerically robust
at zero/near-zero separation, TESTs 7-8):

    r_safe_i = r_robot + r_pedestrian_i + safety_margin
    h_i(p_r, p_i) = ||p_r - p_i||^2 - r_safe_i^2

    h_i >= 0   <=>  robot is outside the safety boundary around pedestrian i

Differentiating along the robot's holonomic dynamics (p_dot_r = u) and
treating the pedestrian's instantaneous velocity v_i as locally constant
(measured, exogenous) over the control interval:

    h_dot_i = 2 (p_r - p_i) . (p_dot_r - p_dot_i) = 2 (p_r - p_i) . (u - v_i)

The (first-order, exponential) CBF condition is:

    h_dot_i + gamma * h_i >= 0

which is LINEAR in u:

    a_i . u >= b_i
    a_i = 2 (p_r - p_i)
    b_i = 2 (p_r - p_i) . v_i - gamma * h_i

The filter solves the QP:

    minimize    1/2 || u - u_input ||^2
    subject to  a_i . u >= b_i   for every pedestrian i
                || u ||  <= v_max

i.e. "the closest safe command to the one proposed by layers 1+2". This is a
safety FILTER: it never proposes its own navigation goal.

Solver: cvxpy (preferred, `solver=OSQP` or ECOS via SOCP for the norm bound).
Falls back to `qpsolvers` (OSQP backend, velocity bound applied as a box
instead of a norm cone -- a mild conservative approximation) if cvxpy is
unavailable, so the notebook still runs if only one of the two packages
installs successfully on Kaggle.
"""
from dataclasses import dataclass, field
import time
import numpy as np

from fast_cbf import solve_cbf_qp

_BACKEND = None
try:
    import cvxpy as cp
    _BACKEND = "cvxpy"
except Exception:
    try:
        import qpsolvers
        _BACKEND = "qpsolvers"
    except Exception:
        _BACKEND = "none"


@dataclass
class CBFConfig:
    gamma: float = 1.0                 # CBF class-K rate (h_dot + gamma*h >= 0)
    safety_margin: float = 0.10        # m, added to r_robot + r_ped
    v_max: float = 1.2                 # m/s, robot speed bound enforced in the QP
                                       # (keep in sync with EnvConfig.v_max / NominalConfig.v_max)
    solver: str = "auto"               # "auto" | "OSQP" | "ECOS" | "qpsolvers"
    solver_tol: float = 1e-6
    intervention_epsilon: float = 1e-3 # ||u_safe - u_input|| threshold counted as an "intervention"
    slack_enabled: bool = True         # allow relaxing constraints if the hard QP is infeasible
    slack_penalty: float = 1e4         # quadratic penalty weight on slack
    neighbour_dist: float = 8.0        # ignore pedestrians farther than this (keeps the QP small)
    max_constraints: int = 0           # >0 : keep only the N nearest pedestrians (0 = keep all).
                                       # Left at 0: pruning is an approximation that measurably
                                       # shifts the intervention rate, which is a dependent
                                       # variable of this study, and it buys little once the
                                       # solver itself is fast.
    backend: str = "fast"              # "fast" (exact closed-form active set) | "cvxpy" (reference)
    time_solves: bool = True           # False drops perf_counter overhead in hot training loops


@dataclass
class CBFResult:
    u_safe: np.ndarray
    status: str                        # "optimal" | "optimal_slack" | "infeasible" | "solver_error" | "no_constraints"
    solve_time: float
    intervention: bool
    intervention_magnitude: float
    n_constraints: int
    slack_used: bool
    slack_magnitude: float
    min_h: float                       # most negative (worst) barrier value among active pedestrians
    # v6: WHY the filter changed the command. `intervention` alone conflates two
    # unrelated events: repairing a command that would break a collision
    # constraint, and shortening a command that is merely faster than v_max. The
    # second is a speed trim, not a safety action, and it becomes common whenever
    # the proposal can exceed v_max (L2_CBF, whose command reaches 1.2*sqrt(2), and
    # L1_RL_CBF at larger residual bounds). Counting both as "interventions" made
    # the intervention rate RISE with residual authority while collision-avoidance
    # corrections actually FELL (hard difficulty, r = 0.5 -> 1.2: 0.65 -> 0.46 of
    # steps), and made L2_CBF look like the arm that needed the filter most when it
    # needed safety corrections least.
    #   "none"       no change beyond intervention_epsilon
    #   "speed_only" the proposal satisfied every barrier constraint; only ||u|| <= v_max bound
    #   "barrier"    the proposal violated at least one barrier constraint; the filter repaired it
    #   "slack"      no command satisfied every constraint (hard set empty, or solver failure)
    #   "other"      changed, but neither condition holds at tolerance (numerical edge case)
    intervention_kind: str = "none"


INTERVENTION_KINDS = ("none", "speed_only", "barrier", "slack", "other")
_KIND_TOL = 1e-6


def classify_intervention(u_input, A, B, v_max, intervened, slack_or_failed):
    """Label an intervention by its cause (see CBFResult.intervention_kind)."""
    if not intervened:
        return "none"
    if slack_or_failed:
        return "slack"
    if A is not None and len(B) and bool(np.any(A @ u_input < B - _KIND_TOL)):
        return "barrier"
    if float(np.linalg.norm(u_input)) > v_max + _KIND_TOL:
        return "speed_only"
    return "other"


# Episode-level CBF metrics, in ONE place. Through v5.4.1 this block was
# duplicated in control.ArchitectureWrapper and rl_utils2.evaluate_fixed.
CBF_EPISODE_KEYS = (
    "cbf_intervention_rate", "cbf_intervention_episode", "cbf_intervention_magnitude_mean",
    "cbf_intervention_magnitude_max", "cbf_solve_time_mean", "cbf_slack_rate", "cbf_infeasible_rate",
    # v6 split of the intervention rate by cause
    "cbf_safety_intervention_rate",     # barrier repairs + slack steps: the filter acting for SAFETY
    "cbf_speed_trim_rate",              # proposals that only exceeded v_max
    "cbf_safety_magnitude_mean",        # mean ||u_safe - u_input|| over safety interventions only
)


def summarise_cbf_log(cbf_log) -> dict:
    """Aggregate a list of per-step CBFResult into the episode-metric dict."""
    if not cbf_log:
        return {k: 0.0 for k in CBF_EPISODE_KEYS}
    interventions = [r.intervention for r in cbf_log]
    mags = [r.intervention_magnitude for r in cbf_log if r.intervention]
    kinds = [getattr(r, "intervention_kind", "none") for r in cbf_log]
    safety = [k in ("barrier", "slack") for k in kinds]
    safety_mags = [r.intervention_magnitude for r, s in zip(cbf_log, safety) if s]
    return {
        "cbf_intervention_rate": float(np.mean(interventions)),
        "cbf_intervention_episode": float(any(interventions)),
        "cbf_intervention_magnitude_mean": float(np.mean(mags)) if mags else 0.0,
        "cbf_intervention_magnitude_max": float(np.max(mags)) if mags else 0.0,
        "cbf_solve_time_mean": float(np.mean([r.solve_time for r in cbf_log])),
        "cbf_slack_rate": float(np.mean([r.slack_used for r in cbf_log])),
        "cbf_infeasible_rate": float(np.mean([r.status in ("infeasible", "solver_error") for r in cbf_log])),
        "cbf_safety_intervention_rate": float(np.mean(safety)),
        "cbf_speed_trim_rate": float(np.mean([k == "speed_only" for k in kinds])),
        "cbf_safety_magnitude_mean": float(np.mean(safety_mags)) if safety_mags else 0.0,
    }


def _linear_constraints(robot_pos, robot_vel, robot_radius,
                         peds_pos, peds_vel, peds_radius, cfg: CBFConfig):
    """Build (a_i, b_i, h_i) for every pedestrian within neighbour_dist.

    Vectorised: the per-pedestrian Python loop became a visible share of the
    per-step cost once the QP itself stopped dominating.
    """
    P = np.asarray(peds_pos, dtype=np.float64).reshape(-1, 2)
    if P.shape[0] == 0:
        return None, None, None
    V = np.asarray(peds_vel, dtype=np.float64).reshape(-1, 2)
    R = np.asarray(peds_radius, dtype=np.float64).reshape(-1)

    rel = np.asarray(robot_pos, dtype=np.float64).reshape(1, 2) - P     # (n, 2)
    dist_sq = np.einsum("ij,ij->i", rel, rel)
    keep = dist_sq <= cfg.neighbour_dist ** 2
    if not np.any(keep):
        return None, None, None

    rel, dist_sq, V, R = rel[keep], dist_sq[keep], V[keep], R[keep]

    if cfg.max_constraints and len(dist_sq) > cfg.max_constraints:
        idx = np.argpartition(dist_sq, cfg.max_constraints - 1)[:cfg.max_constraints]
        rel, dist_sq, V, R = rel[idx], dist_sq[idx], V[idx], R[idx]

    r_safe = robot_radius + R + cfg.safety_margin
    H = dist_sq - r_safe ** 2
    A = 2.0 * rel                                       # gradient wrt u
    B = 2.0 * np.einsum("ij,ij->i", rel, V) - cfg.gamma * H
    return A, B, H


def _solve_cvxpy(u_input, A, B, cfg: CBFConfig, allow_slack: bool):
    u = cp.Variable(2)
    cost = 0.5 * cp.sum_squares(u - u_input)
    constraints = [cp.norm(u, 2) <= cfg.v_max]
    slack = None
    if A is not None:
        if allow_slack:
            slack = cp.Variable(len(B), nonneg=True)
            constraints += [A @ u + slack >= B]
            cost = cost + cfg.slack_penalty * cp.sum_squares(slack)
        else:
            constraints += [A @ u >= B]
    prob = cp.Problem(cp.Minimize(cost), constraints)
    try:
        solvers_to_try = [cfg.solver] if cfg.solver != "auto" else ["OSQP", "ECOS", "CLARABEL", "SCS"]
        for s in solvers_to_try:
            try:
                prob.solve(solver=s)
            except Exception:
                continue
            if prob.status in ("optimal", "optimal_inaccurate"):
                break
        if prob.status not in ("optimal", "optimal_inaccurate"):
            return None, prob.status, None
        u_val = np.asarray(u.value).reshape(2)
        slack_val = np.asarray(slack.value).reshape(-1) if slack is not None else np.zeros(0)
        return u_val, prob.status, slack_val
    except Exception:
        return None, "solver_error", None


def _solve_qpsolvers(u_input, A, B, cfg: CBFConfig, allow_slack: bool):
    """Fallback: box velocity bound instead of a norm cone (qpsolvers is QP-only)."""
    import qpsolvers
    vmax = cfg.v_max
    if A is None:
        n = 2
        P = np.eye(2)
        q = -u_input
        lb = -vmax * np.ones(2); ub = vmax * np.ones(2)
        x = qpsolvers.solve_qp(P, q, lb=lb, ub=ub, solver="osqp")
        if x is None:
            return None, "infeasible", None
        return x, "optimal", np.zeros(0)

    m = A.shape[0]
    if allow_slack:
        n = 2 + m
        P = np.zeros((n, n)); P[:2, :2] = np.eye(2); P[2:, 2:] = 2 * cfg.slack_penalty * np.eye(m)
        q = np.zeros(n); q[:2] = -u_input
        G = np.zeros((m, n)); G[:, :2] = -A; G[:, 2:] = -np.eye(m)
        h = -B
        lb = np.concatenate([-vmax * np.ones(2), np.zeros(m)])
        ub = np.concatenate([vmax * np.ones(2), np.full(m, 1e6)])
        x = qpsolvers.solve_qp(P, q, G=G, h=h, lb=lb, ub=ub, solver="osqp")
        if x is None:
            return None, "infeasible", None
        return x[:2], "optimal_slack", x[2:]
    else:
        P = np.eye(2); q = -u_input
        G = -A; h = -B
        lb = -vmax * np.ones(2); ub = vmax * np.ones(2)
        x = qpsolvers.solve_qp(P, q, G=G, h=h, lb=lb, ub=ub, solver="osqp")
        if x is None:
            return None, "infeasible", None
        return x, "optimal", np.zeros(0)


def cbf_filter(u_input: np.ndarray, robot_pos: np.ndarray, robot_vel: np.ndarray,
               robot_radius: float, peds_pos: np.ndarray, peds_vel: np.ndarray,
               peds_radius: np.ndarray, cfg: CBFConfig) -> CBFResult:
    """Solve the CBF-QP and return the filtered command plus full diagnostics.

    Never silently swallows a solver failure: on any unrecoverable error the
    result's status is "solver_error"/"infeasible" and u_safe falls back to
    a HARD ZERO command (stop), which is the only response that cannot make
    an unresolved safety situation worse.
    """
    t0 = time.perf_counter() if cfg.time_solves else 0.0
    u_input = np.asarray(u_input, dtype=np.float64).reshape(2)

    if cfg.backend != "fast" and _BACKEND == "none":
        raise RuntimeError(
            "Neither cvxpy nor qpsolvers is installed -- the CBF layer cannot run. "
            "Install one of them (`pip install cvxpy` or `pip install qpsolvers[open_source_solvers]`)."
        )

    A, B, H = _linear_constraints(robot_pos, robot_vel, robot_radius,
                                   peds_pos, peds_vel, peds_radius, cfg)
    n_constraints = 0 if A is None else len(B)

    if cfg.backend == "fast":
        # Exact closed-form active-set projection (see fast_cbf.py). Verified
        # against the cvxpy reference: agreement to ~1e-5 on random instances,
        # and never a worse objective once the v_max clamp below is applied to
        # both. Roughly 14x faster end-to-end than rebuilding a cvxpy problem
        # on every control step.
        u_val, status, slack = solve_cbf_qp(
            u_input, A, B, cfg.v_max, cfg.slack_penalty,
            slack_enabled=cfg.slack_enabled)
        slack_used = (status == "optimal_slack") and slack is not None and np.any(slack > 1e-6)
    else:
        solve = _solve_cvxpy if _BACKEND == "cvxpy" else _solve_qpsolvers
        u_val, status, slack = solve(u_input, A, B, cfg, allow_slack=False)
        slack_used = False
        if u_val is None and A is not None and cfg.slack_enabled:
            # Hard constraints infeasible (can happen with dense, fast crowds) --
            # relax with a heavily penalised slack rather than returning garbage.
            u_val, status, slack = solve(u_input, A, B, cfg, allow_slack=True)
            slack_used = slack is not None and np.any(slack > 1e-6)

    solve_time = (time.perf_counter() - t0) if cfg.time_solves else 0.0

    if u_val is None:
        # Genuine, unrecovered failure -- fail loudly via status, and command
        # a full stop rather than pretending the proposed command is safe.
        return CBFResult(
            u_safe=np.zeros(2), status=status or "infeasible", solve_time=solve_time,
            intervention=True, intervention_magnitude=float(np.linalg.norm(u_input)),
            n_constraints=n_constraints, slack_used=False, slack_magnitude=0.0,
            min_h=float(np.min(H)) if H is not None else float("inf"),
            intervention_kind="slack",
        )

    # Hard safety clamp: guarantee ||u_safe|| <= v_max analytically (to
    # floating-point roundoff, ~1e-15) rather than relying on the QP
    # solver's numerical tolerance to satisfy the norm-cone velocity-bound
    # constraint exactly. First-order solvers (e.g. SCS) can return a
    # feasible-but-not-tight point (norm(u) = v_max + ~1e-4); for a
    # safety-critical filter that gap should be closed by construction, not
    # by hoping every installed solver's convergence tolerance is tight
    # enough. Defense-in-depth: this never changes an already-tight solve
    # (it's a no-op whenever norm(u_val) <= v_max), it only removes solver
    # slop when a solver overshoots the bound.
    norm_u = float(np.linalg.norm(u_val))
    if norm_u > cfg.v_max:
        u_val = u_val * (cfg.v_max / norm_u)

    mag = float(np.linalg.norm(u_val - u_input))
    intervened = mag > cfg.intervention_epsilon
    return CBFResult(
        u_safe=u_val,
        status=("optimal_slack" if slack_used else status) if n_constraints else "no_constraints",
        solve_time=solve_time,
        intervention=intervened,
        intervention_magnitude=mag,
        n_constraints=n_constraints,
        slack_used=slack_used,
        slack_magnitude=float(np.sum(slack)) if slack is not None and len(slack) else 0.0,
        min_h=float(np.min(H)) if H is not None else float("inf"),
        intervention_kind=classify_intervention(u_input, A, B, cfg.v_max, intervened, bool(slack_used)),
    )
