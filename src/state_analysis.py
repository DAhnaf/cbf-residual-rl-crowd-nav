"""
State analysis (Experiment A, v5.5) -- why the residual bound changes how
often the CBF-QP has no safe option.

The CBF feasible set {u : A u >= b, ||u|| <= v_max} depends only on the state
(robot and pedestrian positions and velocities); no policy parameter appears
in it. So a policy cannot change whether the QP is feasible AT A GIVEN STATE.
Any effect of the residual bound on the infeasible rate runs through WHICH
STATES the closed loop visits. This module replays trained checkpoints (no
training), logs a per-step description of every visited state, and reports
what separates the states where no safe command exists.

It generalises the stand-alone experiment_a_v2.py to every policy in the
v5.5 studies: the residual-bound sweep, the Study 2A braking/steering arms and
the Study 2B ORCA-nominal arms. Each policy is replayed under the exact
configuration it was trained with (config.pcfg_for_run).

Reading the decomposition (R5) correctly: two policies in the same full state
are equally infeasible. A gap that remains after matching on some state
features therefore means those features describe the state incompletely -- the
policies are reaching different states within the matched cell -- not that
they "behave differently in the same state". R5 reports how much of the gap
successively richer descriptions explain.

Per-step probes (policy-independent unless noted):
    infeasible       the hard-constrained QP set is empty at this state
    feas_margin      largest eps (m/s) such that some ||u|| <= v_max satisfies every
                     barrier constraint with eps to spare along its normal; < 0 exactly
                     when infeasible
    n_active         constraints that even u = 0 violates or nearly violates
    normal_spread    largest angle (deg) between the push-away directions of those
                     constraints; > 90 = pedestrians pinning the robot from opposing sides
    closing_speed    how fast the nearest pedestrian is closing (m/s, > 0 = closing)
    dist_centre      robot distance from the centre of the crossing circle
    fwd_in, lat_in   proposal (u_nom + residual) in the goal frame [policy-dependent]
    fwd_safe, ...    the filtered command in the goal frame      [policy-dependent]
    interv_kind      none | speed_only | barrier | slack         [policy-dependent]
    prop_safe_<b>    counterfactual: does the set of commands a policy with bound b
                     COULD propose around THIS policy's nominal contain one the filter
                     passes unchanged? Evaluated for every bound in `cf_bounds`.
    fair_<nom>_<b>   (v7) the same question around the GOAL nominal and around the ORCA
                     nominal, whatever policy visited the state. Averaged over one
                     shared pool of states (R11), it gives every (nominal, bound)
                     configuration a reachable-safe overlap measured on the SAME states,
                     removing the circularity of prop_safe (each policy scored on the
                     states it chose to visit).
    req_<nom>        (v7.1) the required bound around that nominal: the smallest
                     symmetric bound whose proposal box contains a command the filter
                     passes unchanged (inf = no safe command, 0 = nominal already safe).
                     req_own is the same around the policy's own nominal.

v7.1 also measures the required bound on nominal + CBF rollouts, which need no
training (nominal_rollout, required_bound_summary): a prediction of the bound a
residual policy will need, made before training it.
"""
import os
import json
import numpy as np
import pandas as pd

from crowd_env2 import CrowdNavCBFEnv, DIFFICULTY_PRESETS
from control import ArchitectureWrapper, goal_frame_rotation
from nominal import nominal_command_from_state
import cbf as cbfmod
from fast_cbf import project_exact

# Counterfactual bounds (r_back, r_fwd, r_lat), keyed by a short label.
DEFAULT_CF_BOUNDS = {
    "r0.00": (0.0, 0.0, 0.0),      # no residual: is the nominal command itself safe?
    "r0.10": (0.1, 0.1, 0.1),
    "r0.25": (0.25, 0.25, 0.25),
    "r0.50": (0.5, 0.5, 0.5),
    "r0.75": (0.75, 0.75, 0.75),
    "r1.00": (1.0, 1.0, 1.0),
    "r1.20": (1.2, 1.2, 1.2),
    "brake": (1.2, 0.5, 0.5),
    "swerve": (0.5, 0.5, 1.2),
}
FAIR_NOMINALS = ("goal", "orca")

CLEAR_BINS = [-np.inf, 0.0, 0.15, 0.30, 0.50, 0.80, np.inf]
CLEAR_LABELS = ["<0", "0-0.15", "0.15-0.30", "0.30-0.50", "0.50-0.80", ">0.80"]


def _cfcol(label):
    return "prop_safe_" + label.replace(".", "p")


def _faircol(nominal, label):
    return f"fair_{nominal}_" + label.replace(".", "p")


# --------------------------------------------------------------------------- #
#  State probes
# --------------------------------------------------------------------------- #
def feasibility_margin(A, b, v_max, iters=30):
    """max over ||u|| <= v_max of min_i (a_i.u - b_i) / ||a_i||   (m/s), by
    bisection on eps with the exact projector as the feasibility oracle."""
    if A is None or len(b) == 0:
        return np.inf
    na = np.linalg.norm(A, axis=1)
    ok = na > 1e-9
    A, b, na = A[ok], b[ok], na[ok]
    if len(b) == 0:
        return np.inf
    lo = float(np.min(-b / na)) - 1e-6          # u = 0 feasible here
    hi = float(np.min(v_max - b / na)) + 1e-6   # nothing feasible here
    if lo >= hi:
        return lo
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        _, feas = project_exact(np.zeros(2), A, b + mid * na, v_max)
        if feas:
            lo = mid
        else:
            hi = mid
    return lo


def normal_spread_deg(A, b, thresh=-0.05):
    if A is None or len(b) < 2:
        return 0.0
    act = b > thresh
    if act.sum() < 2:
        return 0.0
    N = A[act] / np.maximum(np.linalg.norm(A[act], axis=1, keepdims=True), 1e-12)
    return float(np.degrees(np.arccos(np.clip(N @ N.T, -1.0, 1.0).min())))


def proposal_box_has_safe(A, b, v_max, Rg, g_nom, bounds):
    """Does the box of proposable commands {u_nom + Delta}, Delta in
    [-r_back, r_fwd] x [-r_lat, r_lat] (goal frame), contain a command that
    satisfies every barrier constraint and ||u|| <= v_max?"""
    r_back, r_fwd, r_lat = bounds
    if max(bounds) <= 0.0:
        # degenerate box: only the nominal command itself is proposable
        u = Rg @ np.asarray(g_nom, dtype=float)
        if float(np.linalg.norm(u)) > v_max + 1e-9:
            return False
        return True if (A is None or len(b) == 0) else bool(np.all(A @ u >= b - 1e-9))
    e1, e2 = Rg[:, 0], Rg[:, 1]
    box_A = np.stack([e1, -e1, e2, -e2])
    box_b = np.array([g_nom[0] - r_back, -(g_nom[0] + r_fwd), g_nom[1] - r_lat, -(g_nom[1] + r_lat)])
    AA, bb = (box_A, box_b) if A is None or len(b) == 0 else (np.vstack([A, box_A]), np.concatenate([b, box_b]))
    _, feas = project_exact(np.zeros(2), AA, bb, v_max)
    return bool(feas)


def required_bound(A, b, v_max, Rg, g_nom, feasible=None, known=None, tol=0.005):
    """Smallest symmetric residual bound r whose proposal box around the nominal
    command, u_nom + [-r, r]^2 in the goal frame, contains a command the filter
    passes unchanged (v7.1). np.inf when no safe command exists at all (no bound
    helps), 0.0 when the nominal command itself is safe.

    Feasibility of the box grows monotonically with r, so r is found by
    bisection. `known` = {r: bool} from box checks already made at this state
    (the fair_* columns); they bracket the search, so the result is consistent
    with them by construction. Returns the upper end of the final bracket, so
    the true value lies in (result - tol, result].
    """
    if feasible is None:
        feasible = True if (A is None or len(b) == 0) else bool(project_exact(np.zeros(2), A, b, v_max)[1])
    if not feasible:
        return np.inf
    known = dict(known or {})
    if 0.0 not in known:
        known[0.0] = proposal_box_has_safe(A, b, v_max, Rg, g_nom, (0.0, 0.0, 0.0))
    if known[0.0]:
        return 0.0
    # every command with ||u|| <= v_max lies within ||u - u_nom||_inf <= ||u_nom|| + v_max
    r_full = float(np.linalg.norm(g_nom)) + v_max + 1e-6
    lo = max([r for r, ok in known.items() if not ok] + [0.0])
    his = [r for r, ok in known.items() if ok and r > lo]
    hi = min(his) if his else r_full
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if proposal_box_has_safe(A, b, v_max, Rg, g_nom, (mid, mid, mid)):
            hi = mid
        else:
            lo = mid
    return float(hi)


def _symmetric_bound(bnd):
    return float(bnd[0]) if (len(bnd) == 3 and bnd[0] == bnd[1] == bnd[2]) else None


def _state(e):
    return dict(robot_pos=e.robot_pos, robot_vel=e.robot_vel, robot_radius=e.robot_radius,
                goal_pos=e.robot_goal, peds_pos=e.human_pos, peds_vel=e.human_vel,
                peds_radius=e.human_radius)


def probe_state(e, arch, cf_bounds, fair_nominal_cfgs=None):
    cfg = arch.cbf_cfg
    A, b, _ = cbfmod._linear_constraints(e.robot_pos, e.robot_vel, e.robot_radius,
                                         e.human_pos, e.human_vel, e.human_radius, cfg)
    rel = e.human_pos - e.robot_pos[None, :]
    dist_c = np.linalg.norm(rel, axis=1)
    surf = dist_c - (e.robot_radius + e.human_radius)
    if A is not None:
        _, feasible = project_exact(np.zeros(2), A, b, cfg.v_max)
        n_active = int(np.sum(b > -0.05))
    else:
        feasible, n_active = True, 0
    j = int(np.argmin(surf)) if len(surf) else None
    closing = (float(-(rel[j] @ (e.human_vel[j] - e.robot_vel)) / max(dist_c[j], 1e-9))
               if j is not None else np.nan)

    u_nom = nominal_command_from_state(arch.nominal_cfg, _state(e))
    Rg = goal_frame_rotation(e.robot_pos, e.robot_goal)
    g_nom = Rg.T @ u_nom
    feat = dict(
        infeasible=not feasible, n_active=n_active,
        feas_margin=feasibility_margin(A, b, cfg.v_max),
        normal_spread=normal_spread_deg(A, b),
        min_surface=float(np.min(surf)) if len(surf) else np.nan,
        closing_speed=closing,
        n_within_1m=int(np.sum(surf < 1.0)),
        dist_to_goal=float(np.linalg.norm(e.robot_goal - e.robot_pos)),
        dist_centre=float(np.linalg.norm(e.robot_pos)),
        fwd_nom=float(g_nom[0]), lat_nom=float(g_nom[1]),
    )
    if fair_nominal_cfgs:
        st = _state(e)
        for nom_name, ncfg in fair_nominal_cfgs.items():
            g = g_nom if ncfg.kind == arch.nominal_cfg.kind else Rg.T @ nominal_command_from_state(ncfg, st)
            known = {}
            for lab, bnd in cf_bounds.items():
                ok = proposal_box_has_safe(A, b, cfg.v_max, Rg, g, bnd)
                feat[_faircol(nom_name, lab)] = ok
                if _symmetric_bound(bnd) is not None:
                    known[_symmetric_bound(bnd)] = ok
            # v7.1: the exact required bound around this nominal at this state
            feat[f"req_{nom_name}"] = required_bound(A, b, cfg.v_max, Rg, g, feasible, known)
        own = "orca" if arch.nominal_cfg.kind == "orca" else "goal"
        for lab in cf_bounds:
            feat[_cfcol(lab)] = feat[_faircol(own, lab)]
        feat["req_own"] = feat.get(f"req_{own}", np.nan)
    else:
        known = {}
        for lab, bnd in cf_bounds.items():
            ok = proposal_box_has_safe(A, b, cfg.v_max, Rg, g_nom, bnd)
            feat[_cfcol(lab)] = ok
            if _symmetric_bound(bnd) is not None:
                known[_symmetric_bound(bnd)] = ok
        feat["req_own"] = required_bound(A, b, cfg.v_max, Rg, g_nom, feasible, known)
    return feat, (A, b), Rg


# --------------------------------------------------------------------------- #
#  Rollout
# --------------------------------------------------------------------------- #
def rollout(model, pcfg_run, mode, label, difficulty, scenarios, train_seed,
            cf_bounds=DEFAULT_CF_BOUNDS, fair_nominal_cfgs=None):
    """Replay one trained policy; returns (per-step rows, per-episode rows)."""
    import dataclasses
    arch = pcfg_run.arch_config(mode)
    env_cfg = dataclasses.replace(pcfg_run.env, difficulty=difficulty, **DIFFICULTY_PRESETS[difficulty])
    v_max, tol = arch.cbf_cfg.v_max, 1e-6
    r_back = arch.residual_bounds()[0]
    steps, episodes = [], []
    for sd in scenarios:
        env = ArchitectureWrapper(CrowdNavCBFEnv(env_cfg), arch, deterministic=True)
        obs, _ = env.reset(seed=int(sd))
        e = env.env.unwrapped
        rows, t = [], 0
        while True:
            feat, (A, b), Rg = probe_state(e, arch, cf_bounds, fair_nominal_cfgs)
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            ci = info["control_info"]
            res = ci.get("cbf")
            g_in, g_sf = Rg.T @ ci["u_input"], Rg.T @ ci["u_final"]
            feat.update(
                label=label, mode=mode, train_seed=int(train_seed), scenario=int(sd), step=t,
                raw_ax=float(np.asarray(a).reshape(-1)[0]),
                proposal_floor=feat["fwd_nom"] - r_back,
                fwd_in=float(g_in[0]), lat_in=float(g_in[1]),
                fwd_safe=float(g_sf[0]), lat_safe=float(g_sf[1]),
                resid_mag=float(np.linalg.norm(ci.get("delta_u", np.zeros(2)))),
                intervened=bool(res.intervention) if res is not None else False,
                slack_used=bool(res.slack_used) if res is not None else False,
                interv_kind=res.intervention_kind if res is not None else "none",
                interv_mag=float(res.intervention_magnitude) if res is not None else 0.0,
            )
            rows.append(feat)
            t += 1
            if term or trunc:
                m = info["episode_metrics"]
                break
        succ, coll, tout = float(m["success"]), float(m["collision"]), float(m["timeout"])
        for r_ in rows:
            r_.update(ep_success=succ, ep_collision=coll)
        inf = np.array([r_["infeasible"] for r_ in rows])
        first = int(np.argmax(inf)) if inf.any() else -1
        episodes.append(dict(
            label=label, mode=mode, train_seed=int(train_seed), scenario=int(sd), steps=t,
            success=succ, collision=coll, timeout=tout,
            infeasible_rate=float(inf.mean()), any_infeasible=bool(inf.any()),
            infeasible_last_1s=bool(inf[-4:].any()), first_infeasible_step=first,
            dist_to_goal_at_first_infeasible=rows[first]["dist_to_goal"] if first >= 0 else np.nan,
            frac_active_ge1=float(np.mean([r_["n_active"] >= 1 for r_ in rows])),
        ))
        steps += rows
    return steps, episodes


# --------------------------------------------------------------------------- #
#  v7.1 -- required bound measured on nominal + CBF rollouts (no training)
# --------------------------------------------------------------------------- #
def nominal_rollout(pcfg, mode, difficulty, scenarios, scenario="circle", nominal_cfgs=None):
    """Run a deterministic nominal + CBF architecture (L1_CBF / O1_CBF) and, at
    every visited state, the required bound around each nominal in
    `nominal_cfgs` ({name: NominalConfig}). Needs no trained policy, so it can
    be computed before any RL training. Returns (per-step rows, per-episode rows).
    """
    import dataclasses
    from control import compute_control
    arch = pcfg.arch_config(mode)
    v_max = arch.cbf_cfg.v_max
    env_cfg = dataclasses.replace(pcfg.env, difficulty="ood",
                                  **{**DIFFICULTY_PRESETS[difficulty], "scenario": scenario})
    assert env_cfg.scenario == scenario and env_cfg.n_humans == DIFFICULTY_PRESETS[difficulty]["n_humans"]
    nominal_cfgs = nominal_cfgs or {"own": arch.nominal_cfg}
    steps, episodes = [], []
    for sd in scenarios:
        env = CrowdNavCBFEnv(env_cfg)
        env.reset(seed=int(sd))
        t, rows = 0, []
        while True:
            st = _state(env)
            A, b, _ = cbfmod._linear_constraints(env.robot_pos, env.robot_vel, env.robot_radius,
                                                 env.human_pos, env.human_vel, env.human_radius, arch.cbf_cfg)
            feasible = True if A is None else bool(project_exact(np.zeros(2), A, b, v_max)[1])
            Rg = goal_frame_rotation(env.robot_pos, env.robot_goal)
            rec = dict(mode=mode, scenario_layout=scenario, difficulty=difficulty, scenario=int(sd), step=t,
                       infeasible=not feasible)
            for name, ncfg in nominal_cfgs.items():
                g = Rg.T @ nominal_command_from_state(ncfg, st)
                rec[f"req_{name}"] = required_bound(A, b, v_max, Rg, g, feasible)
            rows.append(rec)
            u, _ = compute_control(mode, st, arch)
            _, _, term, trunc, info = env.step(u)
            t += 1
            if term or trunc:
                m = info["episode_metrics"]
                break
        steps += rows
        episodes.append(dict(mode=mode, scenario_layout=scenario, difficulty=difficulty, scenario=int(sd),
                             steps=t, success=float(m["success"]), collision=float(m["collision"])))
    return steps, episodes


REQ_GRID = np.round(np.arange(0.0, 2.4001, 0.05), 2)


def required_bound_summary(steps, value_col, group_cols, q=0.75, grid=REQ_GRID):
    """Per group: share of states with no safe command, share already safe at r = 0,
    quantiles of the required bound over the states where a safe command exists,
    the prediction (quantile q), and the coverage curve C(r) = share of states
    with required bound <= r (all states, infeasible counted as uncovered)."""
    rows, curves = [], []
    for key, g in steps.groupby(list(group_cols)):
        key = key if isinstance(key, tuple) else (key,)
        r = g[value_col].to_numpy(dtype=float)
        fin = r[np.isfinite(r)]
        row = dict(zip(group_cols, key))
        row.update(n_states=len(r), share_no_safe_command=float(np.mean(~np.isfinite(r))),
                   share_nominal_already_safe=float(np.mean(r == 0)))
        for qq in (0.5, 0.75, 0.9, 0.95):
            row[f"q{int(qq * 100)}"] = float(np.quantile(fin, qq)) if len(fin) else np.nan
        row["predicted_bound"] = float(np.quantile(fin, q)) if len(fin) else np.nan
        row["prediction_quantile"] = q
        rows.append(row)
        for x in grid:
            curves.append(dict(**dict(zip(group_cols, key)), r=float(x),
                               coverage_all=float(np.mean(r <= x + 1e-9)),
                               coverage_feasible=float(np.mean(fin <= x + 1e-9)) if len(fin) else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(curves)


def compare_prediction(pred, empirical, keys=("nominal", "scenario", "difficulty")):
    """Join predicted bounds with the empirical required-bound intervals
    (lo, hi]: 'inside' if lo < predicted <= hi, else 'below' or 'above'.
    `empirical` comes from tables.required_bound_intervals()."""
    m = pred.merge(empirical, on=list(keys), how="inner")
    def _v(r):
        if not np.isfinite(r.predicted_bound) or pd.isna(r.hi):
            return "n/a"
        if r.hi == 0.0:
            return "inside" if r.predicted_bound <= 0.0 + 1e-9 else "above"
        if r.predicted_bound <= r.lo:
            return "below"
        return "inside" if r.predicted_bound <= r.hi + 1e-9 else "above"
    m["verdict"] = [_v(r) for _, r in m.iterrows()]
    return m


# --------------------------------------------------------------------------- #
#  Analysis
# --------------------------------------------------------------------------- #
def explained_share(df, keys, lo, hi):
    """Share of the infeasible-rate gap between labels lo and hi removed by
    giving lo the state mix of hi, as described by `keys`. Cells hi visits and
    lo never does fall back to the pooled rate (feasibility is state-only)."""
    A_, B_ = df[df.label == lo], df[df.label == hi]
    rate_lo = A_.groupby(keys, observed=True).infeasible.mean()
    pool = df[df.label.isin([lo, hi])].groupby(keys, observed=True).infeasible.mean()
    occ = B_.groupby(keys, observed=True).size()
    occ = occ / occ.sum()
    r = rate_lo.reindex(occ.index).fillna(pool.reindex(occ.index))
    cf = float((occ * r).sum())
    a, h = float(A_.infeasible.mean()), float(B_.infeasible.mean())
    return a, h, cf, ((a - cf) / (a - h) if abs(a - h) > 1e-12 else np.nan)


def analyse(df, ep, pairs, out_prefix, reference=None, cf_bounds=DEFAULT_CF_BOUNDS,
            config_success=None):
    """Write the report and summary tables. `pairs` = [(lo_label, hi_label)]
    for the decomposition. `reference` = optional DataFrame with columns
    (label, train_seed, scenario_seed, success, steps) from the notebook's own
    evaluation, for the replication check."""
    lines, summary = [], {}

    def P(s=""):
        print(s); lines.append(str(s))

    def H(t):
        P("\n" + "=" * 78); P(t); P("=" * 78)

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
    labels = list(dict.fromkeys(ep.label))            # keep caller's order

    H("R0  Replication check against the notebook's evaluation")
    if reference is not None and len(reference):
        mm = ep.merge(reference, left_on=["label", "train_seed", "scenario"],
                      right_on=["label", "train_seed", "scenario_seed"], suffixes=("", "_ref"))
        agree = (mm.success == mm.success_ref) & (mm.steps == mm.steps_ref)
        P(f"    {int(agree.sum())}/{len(mm)} episodes identical (outcome and length).")
        P("    Below 100% means the replay is not the evaluated policy: stop and investigate.")
        summary["replication_agreement"] = float(agree.mean()) if len(mm) else None
    else:
        P("    no reference supplied -- skipped")

    H("R1  Outcomes per EPISODE (mean over training seeds)")
    g = ep.groupby("label").agg(episodes=("success", "size"), success=("success", "mean"),
                                collision=("collision", "mean"), timeout=("timeout", "mean"),
                                infeasible_rate=("infeasible_rate", "mean"),
                                any_infeasible=("any_infeasible", "mean")).reindex(labels).round(3)
    P(g.to_string())
    P("\n    per training seed:")
    P(ep.groupby(["label", "train_seed"]).agg(success=("success", "mean"),
                                               infeasible_rate=("infeasible_rate", "mean"))
        .round(3).to_string())
    g.to_csv(f"{out_prefix}_outcomes.csv")

    H("R2  What do infeasible states look like?  (step-pooled, all policies)")
    feats = ["n_active", "n_within_1m", "min_surface", "closing_speed", "normal_spread",
             "feas_margin", "dist_centre"]
    q = df.groupby("infeasible")[feats].mean().round(3)
    q["n_steps"] = df.groupby("infeasible").size()
    P(q.to_string())
    pinch = df[df.n_active >= 2].groupby("infeasible").normal_spread.apply(lambda s: (s > 90).mean())
    P("\n    share of >= 2-constraint steps with constraints pushing from opposing sides (> 90 deg): "
      + ", ".join(f"{'infeasible' if k else 'feasible'} {v:.3f}" for k, v in pinch.items()))
    P("    sanity -- feas_margin < 0 coincides with infeasible on "
      f"{float(((df.feas_margin < 0) == df.infeasible).mean()):.4f} of steps (must be 1.0000)")

    H("R3  How often does each policy visit such states?  (step-pooled)")
    v = df.groupby("label").agg(steps=("infeasible", "size"), infeasible_rate=("infeasible", "mean"),
                                frac_active_ge1=("n_active", lambda s: (s >= 1).mean()),
                                mean_min_surface=("min_surface", "mean"),
                                mean_feas_margin=("feas_margin", lambda s: s[np.isfinite(s)].mean()),
                                mean_resid=("resid_mag", "mean")).reindex(labels).round(4)
    P(v.to_string())
    P("    frac_active_ge1 = share of steps on which even standing still breaks a barrier.")
    P("    (infeasible_rate here is step-pooled; R1 reports the per-episode mean.)")

    df["clear_bin"] = pd.cut(df.min_surface, bins=CLEAR_BINS, labels=CLEAR_LABELS)
    df["na3"] = df.n_active.clip(upper=3)
    df["spread_bin"] = pd.cut(df.normal_spread, [-1, 45, 90, 135, 181])
    df["close_bin"] = pd.cut(df.closing_speed, [-np.inf, 0, 0.5, 1.0, 1.5, np.inf])
    H("R4  Infeasible rate by clearance band (matched-state comparison)")
    t = df.pivot_table(index="clear_bin", columns="label", values="infeasible", aggfunc="mean",
                       observed=False)
    P(t.reindex(columns=labels).round(4).to_string())

    H("R5  Share of each gap explained by successively richer state descriptions")
    descs = [("clearance", ["clear_bin"]), ("+ active", ["clear_bin", "na3"]),
             ("+ spread", ["clear_bin", "na3", "spread_bin"]),
             ("+ closing", ["clear_bin", "na3", "spread_bin", "close_bin"])]
    rows = []
    for lo, hi in pairs:
        if lo not in labels or hi not in labels:
            continue
        for name, keys in descs:
            a, h, cf, sh = explained_share(df, keys, lo, hi)
            rows.append(dict(lo=lo, hi=hi, description=name, rate_lo=a, rate_hi=h,
                             lo_on_hi_mix=cf, share_explained=sh))
    sh = pd.DataFrame(rows).round(4)
    if len(sh):
        P(sh.to_string(index=False))
        sh.to_csv(f"{out_prefix}_explained_share.csv", index=False)
    P("\n    A description-completeness measure, NOT a test between hypotheses: feasibility is")
    P("    state-only, so the share should rise toward 1 as the description gets richer.")

    H("R6  Can the policy yield?  Speed toward the goal (m/s), steps > 1 m from the goal")
    far = df[df.dist_to_goal > 1.0]
    y = far.groupby("label").agg(
        proposal_floor=("proposal_floor", "median"), fwd_in_min=("fwd_in", "min"),
        fwd_in_mean=("fwd_in", "mean"),
        frac_prop_below_0p2=("fwd_in", lambda s: (s < 0.2).mean()),
        frac_at_floor=("raw_ax", lambda s: (s <= -0.99).mean()),
        fwd_safe_mean=("fwd_safe", "mean")).reindex(labels).round(3)
    P(y.to_string())
    P("    proposal_floor = slowest forward speed the policy can propose (median over steps).")
    y.to_csv(f"{out_prefix}_yield.csv")
    summary["yield"] = y.to_dict()

    H("R7  Intervention by cause (share of steps)")
    k = pd.crosstab(df.label, df.interv_kind, normalize="index").reindex(labels).round(3)
    P(k.to_string())
    k.to_csv(f"{out_prefix}_intervention_kinds.csv")
    summary["intervention_kinds"] = k.to_dict()

    H("R8  Counterfactual authority: could a policy with bound b propose a safe command here?")
    cols = [_cfcol(l) for l in cf_bounds]
    c = df.groupby("label")[cols].mean().reindex(labels).round(3)
    c.columns = list(cf_bounds)
    P("    rows = which policy visited the states; columns = the bound b being asked about")
    P(c.to_string())
    c.to_csv(f"{out_prefix}_counterfactual_authority.csv")
    summary["counterfactual_authority"] = c.to_dict()

    H("R9  Run-up to the first infeasible step (mean over episodes, t-8 .. t)")
    f9 = ["min_surface", "n_active", "feas_margin", "normal_spread", "fwd_in", "fwd_safe"]
    runups = []
    for lab in labels:
        W = []
        for _, e_ in df[df.label == lab].groupby(["train_seed", "scenario"]):
            e_ = e_.sort_values("step")
            idx = np.flatnonzero(e_.infeasible.values)
            if len(idx) and idx[0] >= 8:
                W.append(e_.iloc[idx[0] - 8: idx[0] + 1][f9].to_numpy(dtype=float))
        if not W:
            P(f"    {lab}: no episode with a first infeasible step at t >= 8"); continue
        M = pd.DataFrame(np.nanmean(np.stack(W), axis=0), columns=f9,
                         index=[f"t-{8 - i}" if i < 8 else "t" for i in range(9)])
        P(f"    {lab}  ({len(W)} episodes)"); P(M.round(2).T.to_string())
        M.insert(0, "label", lab); M.insert(1, "n_episodes", len(W)); runups.append(M)
    if runups:
        pd.concat(runups).to_csv(f"{out_prefix}_runup.csv")

    H("R10 Infeasibility and collision (per episode)")
    z = ep.groupby(["label", "any_infeasible"]).agg(episodes=("success", "size"),
                                                    success=("success", "mean"),
                                                    collision=("collision", "mean")).round(3)
    P(z.to_string())
    col = ep[ep.collision == 1]
    if len(col):
        w = col.groupby("label").infeasible_last_1s.agg(["size", "mean"]).round(3)
        w.columns = ["collisions", "share_with_infeasible_in_last_1s"]
        P("\n" + w.reindex(labels).to_string())
    P("    Correlational: it shows collisions happen where the guarantee has already lapsed.")

    # ---------------------------------------------------------------- R11 --
    fair_cols = [c for c in df.columns if c.startswith("fair_")]
    if fair_cols:
        H("R11 Fair reachable-safe overlap: every (nominal, bound) scored on the SAME states")
        # Shared pool: every replayed policy's visited states, each POLICY weighted
        # equally (not each step), so no configuration is scored on its own states.
        w = 1.0 / df.groupby("label").step.transform("size")
        rows = []
        for nom in FAIR_NOMINALS:
            for lab in cf_bounds:
                c_ = _faircol(nom, lab)
                if c_ in df.columns:
                    pooled = float((df[c_] * w).sum() / w.sum())
                    per_pool = df.groupby("label")[c_].mean()
                    rows.append(dict(nominal=nom, bound=lab, overlap_pooled=pooled,
                                     overlap_min_pool=float(per_pool.min()),
                                     overlap_max_pool=float(per_pool.max())))
        fair = pd.DataFrame(rows)
        if config_success is not None and len(config_success):
            fair = fair.merge(config_success, on=["nominal", "bound"], how="left")
        fair.round(4).to_csv(f"{out_prefix}_fair_overlap.csv", index=False)
        P(fair.round(3).to_string(index=False))
        P("    overlap_pooled = share of pooled states in which a policy with this bound, around this")
        P("    nominal, could propose a command the filter passes unchanged. min/max_pool = the same")
        P("    on each single policy's states (robustness to the choice of pool).")
        if config_success is not None and "success" in fair.columns:
            f2 = fair.dropna(subset=["success"])
            if len(f2) >= 4:
                from scipy import stats as _st
                pr = _st.pearsonr(f2.overlap_pooled, f2.success)
                sr = _st.spearmanr(f2.overlap_pooled, f2.success)
                P(f"\n    across the {len(f2)} trained/evaluated configurations: Pearson r = {pr[0]:.3f} "
                  f"(p = {pr[1]:.2g}), Spearman rho = {sr[0]:.3f} (p = {sr[1]:.2g})")
                # the same correlation on each single-policy pool
                rs = []
                for lab in df.label.unique():
                    sub = df[df.label == lab]
                    ov = [float(sub[_faircol(n_, b_)].mean()) for n_, b_ in zip(f2.nominal, f2.bound)]
                    rs.append((lab, _st.spearmanr(ov, f2.success)[0]))
                P("    Spearman rho recomputed on each single policy's states: " +
                  ", ".join(f"{l_}: {r_:.2f}" for l_, r_ in rs))
                summary["fair_overlap_pearson"] = float(pr[0])
                summary["fair_overlap_spearman"] = float(sr[0])

    # ---------------------------------------------------------------- R12 --
    req_cols = [c for c in ("req_own", "req_goal", "req_orca") if c in df.columns]
    if req_cols:
        H("R12 Required bound on visited states (v7.1)")
        P("    required bound = smallest symmetric bound r whose proposal box around the nominal")
        P("    contains a command the filter passes unchanged; inf = no safe command exists.")
        rows = []
        for lab in labels:
            sub = df[df.label == lab]
            for c_ in req_cols:
                r_ = sub[c_].to_numpy(dtype=float); fin = r_[np.isfinite(r_)]
                rows.append(dict(label=lab, around=c_.replace("req_", ""), n_states=len(r_),
                                 share_no_safe=float(np.mean(~np.isfinite(r_))),
                                 share_zero=float(np.mean(r_ == 0)),
                                 q50=float(np.quantile(fin, 0.5)) if len(fin) else np.nan,
                                 q75=float(np.quantile(fin, 0.75)) if len(fin) else np.nan,
                                 q90=float(np.quantile(fin, 0.9)) if len(fin) else np.nan))
        rq = pd.DataFrame(rows)
        rq.round(4).to_csv(f"{out_prefix}_required_bound.csv", index=False)
        P(rq[rq.around == "own"].round(3).to_string(index=False) if (rq.around == "own").any()
          else rq.round(3).to_string(index=False))
        # consistency with R8: share of states with required bound <= b equals the
        # share whose box at b admits a safe command (up to the bisection tolerance)
        if "req_own" in df.columns and _cfcol("r0.50") in df.columns:
            agree = float(((df.req_own <= 0.5 + 1e-9) == df[_cfcol("r0.50")].astype(bool)).mean())
            P(f"    sanity -- (required bound <= 0.5) agrees with the r0.50 box check on {agree:.4f} of steps"
              " (must be 1.0000)")
            summary["required_bound_consistency"] = agree

    with open(f"{out_prefix}_report.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(f"{out_prefix}_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary
