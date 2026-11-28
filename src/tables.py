"""Builds the numbered result tables. Every function returns a DataFrame AND writes
it to OUT/tables/<name>.csv so the results folder is self-describing without
re-running the notebook."""
import os
import dataclasses
import numpy as np
import pandas as pd

TABLE3_METRICS = ["success", "collision", "timeout", "safety_violation_rate", "min_clearance",
                   "cbf_intervention_rate", "cbf_safety_intervention_rate", "cbf_speed_trim_rate",
                   "deadlock", "path_length_ratio", "nav_time", "mean_sq_jerk"]
TABLE3_LABELS = {"success": "Success Rate", "collision": "Collision Rate", "timeout": "Timeout Rate",
                  "safety_violation_rate": "Safety Violation Rate",
                  "min_clearance": "Minimum Clearance [m]",
                  "cbf_intervention_rate": "CBF Intervention Rate (all causes)",
                  "cbf_safety_intervention_rate": "CBF Safety-Intervention Rate",
                  "cbf_speed_trim_rate": "CBF Speed-Trim Rate",
                  "deadlock": "Deadlock Rate", "path_length_ratio": "Path-Length Ratio",
                  "nav_time": "Navigation Time [s]", "mean_sq_jerk": "Mean Squared Jerk"}


def _flatten_dataclass(obj, prefix=""):
    rows = []
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if dataclasses.is_dataclass(v):
            rows.extend(_flatten_dataclass(v, prefix=f"{prefix}{f.name}."))
        else:
            rows.append({"parameter": f"{prefix}{f.name}", "value": str(v)})
    return rows


def table1_config_params(pcfg, out_dir):
    rows = (_flatten_dataclass(pcfg.env, "env.") + _flatten_dataclass(pcfg.nominal, "nominal.")
            + _flatten_dataclass(pcfg.orca_nominal, "orca_nominal.")
            + _flatten_dataclass(pcfg.cbf, "cbf."))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "tables", "table1_environment_cbf_params.csv"), index=False)
    return df


def table2_rl_training_params(pcfg, out_dir):
    rows = _flatten_dataclass(pcfg.rl, "rl.") + _flatten_dataclass(pcfg.training, "training.")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "tables", "table2_rl_training_params.csv"), index=False)
    return df


def table3_overall_performance(per_episode, out_dir, aggregate_fn):
    agg = aggregate_fn(per_episode, TABLE3_METRICS, group_cols=("mode",))
    cols = ["mode", "n_seeds"] + [f"{m}_mean" for m in TABLE3_METRICS] + [f"{m}_ci95" for m in TABLE3_METRICS]
    df = agg[[c for c in cols if c in agg.columns]]
    df.to_csv(os.path.join(out_dir, "tables", "table3_overall_performance.csv"), index=False)
    return df


def table4_by_difficulty(per_episode, out_dir, aggregate_fn):
    agg = aggregate_fn(per_episode, TABLE3_METRICS, group_cols=("mode", "difficulty"))
    df = agg.sort_values(["difficulty", "mode"])
    df.to_csv(os.path.join(out_dir, "tables", "table4_performance_by_difficulty.csv"), index=False)
    return df


def table5_computational(benchmark_dict, out_dir):
    """benchmark_dict: {"env_step_fps":..., "rl_inference_ms":{mode:val}, "cbf_solve_ms":{mode:val},
    "total_control_loop_ms":{mode:val}}"""
    rows = []
    for mode, v in benchmark_dict.get("rl_inference_ms", {}).items():
        rows.append({"mode": mode, "component": "RL inference", "time_ms": v})
    for mode, v in benchmark_dict.get("cbf_solve_ms", {}).items():
        rows.append({"mode": mode, "component": "CBF QP solve", "time_ms": v})
    for mode, v in benchmark_dict.get("total_control_loop_ms", {}).items():
        rows.append({"mode": mode, "component": "total control loop", "time_ms": v})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "tables", "table5_computational_performance.csv"), index=False)
    return df


def table6_pairwise_stats(paired_tests_df, out_dir):
    paired_tests_df.to_csv(os.path.join(out_dir, "tables", "table6_pairwise_statistical_tests.csv"), index=False)
    return paired_tests_df


# --------------------------------------------------------------------------- #
#  v5.5 helpers
# --------------------------------------------------------------------------- #
STUDY_METRICS = ["success", "collision", "timeout", "min_clearance", "cbf_slack_rate",
                 "cbf_intervention_rate", "cbf_safety_intervention_rate", "cbf_speed_trim_rate",
                 "cbf_safety_magnitude_mean", "mean_residual_magnitude"]


def study_table(per_episode, group_cols, out_dir, name, metrics=STUDY_METRICS):
    """Per-(group, difficulty) means with seed-level 95% CIs for a study.

    Means are over training seeds of each seed's per-episode mean (the same
    unit as table3/table4), so a CI reflects run-to-run variation.
    """
    from scipy import stats
    g_seed = (per_episode.groupby(list(group_cols) + ["difficulty", "train_seed"])[metrics]
                          .mean().reset_index())
    rows = []
    for key, g in g_seed.groupby(list(group_cols) + ["difficulty"]):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(list(group_cols) + ["difficulty"], key)); row["n_seeds"] = len(g)
        for m in metrics:
            v = g[m].dropna().values
            n = len(v)
            row[f"{m}_mean"] = float(np.mean(v)) if n else np.nan
            row[f"{m}_ci95"] = (float(stats.t.ppf(0.975, n - 1) * np.std(v, ddof=1) / np.sqrt(n))
                                if n > 1 else np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "tables", f"{name}.csv"), index=False)
    return df



def paired_difference(per_episode, group_col, arm, reference, metric, level=0.95):
    """Paired per-scenario difference arm - reference (v7).

    Each arm's value per scenario is its mean over training seeds, so the pair
    is the same scenario under both arms. Returns the mean difference with a
    t-based confidence interval (the quantity an equivalence claim needs --
    "not significantly different" alone does not show two arms are the same)
    and a Wilcoxon signed-rank p-value.
    """
    from scipy import stats
    a = per_episode[per_episode[group_col] == arm].groupby("scenario_seed")[metric].mean()
    b = per_episode[per_episode[group_col] == reference].groupby("scenario_seed")[metric].mean()
    idx = a.index.intersection(b.index)
    d = (a.loc[idx] - b.loc[idx]).values
    n = len(d)
    if n < 2:
        return dict(arm=arm, reference=reference, metric=metric, n_paired=n)
    se = float(np.std(d, ddof=1) / np.sqrt(n))
    h = float(stats.t.ppf(0.5 + level / 2, n - 1) * se)
    try:
        p = float(stats.wilcoxon(d, zero_method="zsplit").pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return dict(arm=arm, reference=reference, metric=metric, n_paired=n, diff=float(d.mean()),
                ci_low=float(d.mean() - h), ci_high=float(d.mean() + h), p_wilcoxon=p)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, same order as the input."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adj[i] = running
    return adj


def required_bound_intervals(pairs, margin=0.05):
    """Empirical required bound per (nominal, scenario, difficulty), from paired
    success differences against r = 1.2 of the same nominal (v7.1).

    `pairs` has columns nominal, scenario, difficulty, r, ci_low (lower edge of
    the 95% CI of success(r) - success(r=1.2)). A bound PASSES when ci_low >=
    -margin, i.e. it is within `margin` of r = 1.2; r = 1.2 passes by definition.
    The required bound then lies in (lo, hi]: hi = the smallest passing bound,
    lo = the largest trained bound below it (0 if the nominal + CBF itself
    passes, in which case lo = hi = 0). Only bounds actually trained are known,
    so the interval is as coarse as the grid.
    """
    rows = []
    for key, g in pairs.groupby(["nominal", "scenario", "difficulty"]):
        g = g.sort_values("r")
        passing = [float(r) for r, c in zip(g["r"], g["ci_low"]) if c >= -margin] + [1.2]
        hi = min(passing)
        below = [float(r) for r in g["r"] if r < hi - 1e-12]
        lo = max(below) if below else (0.0 if hi > 0 else 0.0)
        tested = sorted(set(float(r) for r in g["r"]) | {1.2})
        rows.append(dict(nominal=key[0], scenario=key[1], difficulty=key[2], lo=lo, hi=hi,
                         bounds_tested=" ".join(f"{x:g}" for x in tested)))
    return pd.DataFrame(rows)


def breaking_point_flags(xs, ys, threshold):
    """(breaking point, already_below_at_smallest) -- v7.1. When success is
    already below the threshold at the smallest crowd tested, the breaking
    point is at or below that size and the number alone is uninformative."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    o = np.argsort(xs)
    return breaking_point(xs, ys, threshold), bool(ys[o][0] < threshold)


def breaking_point(xs, ys, threshold):
    """Smallest x at which y first falls below `threshold`, linearly
    interpolated between sampled points; NaN if it never does."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    o = np.argsort(xs); xs, ys = xs[o], ys[o]
    if ys[0] < threshold:
        return float(xs[0])
    for k in range(1, len(xs)):
        if ys[k] < threshold <= ys[k - 1]:
            t = (ys[k - 1] - threshold) / max(ys[k - 1] - ys[k], 1e-12)
            return float(xs[k - 1] + t * (xs[k] - xs[k - 1]))
    return float("nan")
