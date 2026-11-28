"""Publication-quality figures for the residual-RL + CBF architecture study.

Section 1 is the static architecture diagram. Sections 2-4 (style,
trajectories, learning curves, grouped bars, Pareto plots, LaTeX table
export) are shared plotting infrastructure used across every figure.
Section 5 adds the CBF/architecture-specific figures (clearance CDF,
intervention rate/magnitude, solve-time distribution, intervention-vs-
clearance scatter, command timeline).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 300, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
})

PALETTE = ["#1b6ca8", "#d1495b", "#2a9d8f", "#e9c46a", "#8e7dbe",
           "#f4845f", "#5c8001", "#7d7d7d", "#00798c", "#b26e63"]

MODE_COLOR = {"L1": PALETTE[7], "L2": PALETTE[4], "L1_CBF": PALETTE[2],
              "L1_RL": PALETTE[3], "L1_RL_CBF": PALETTE[1], "L2_CBF": PALETTE[5],
              "O1": PALETTE[9], "O1_CBF": PALETTE[8], "O1_RL_CBF": PALETTE[6]}
MODE_LABEL = {"L1": "L1 (nominal)", "L2": "L2 (pure RL)", "L1_CBF": "L1+CBF",
              "L1_RL": "L1+RL (unfiltered)", "L1_RL_CBF": "L1+RL+CBF",
              "L2_CBF": "L2+CBF",
              "O1": "O1 (ORCA nominal)", "O1_CBF": "O1+CBF", "O1_RL_CBF": "O1+RL+CBF"}
# Colours for the two intervention causes (v5.5).
CAUSE_COLOR = {"safety": PALETTE[1], "speed": "#c9c9c9"}

# Architectures that carry a policy, and those that carry the safety filter.
# Figure defaults are derived from these rather than written out per function:
# MODE_COLOR/MODE_LABEL fall back to grey and the raw mode string for unknown
# keys, so a missing entry produces a plausible-looking but wrong figure
# instead of an error.
RL_FIGURE_MODES  = ("L2", "L1_RL", "L1_RL_CBF", "L2_CBF")
CBF_FIGURE_MODES = ("L1_CBF", "L1_RL_CBF", "L2_CBF")


# --------------------------------------------------------------------------- #
#  1. Static architecture diagram (FIGURE 1)
# --------------------------------------------------------------------------- #
def plot_architecture_diagram(path):
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    y_top, y_bot, y_mid = 0.62, 0.18, 0.40
    xw, h = 0.13, 0.28
    boxes = [("observation", 0.03, PALETTE[7], y_mid), ("Layer 1\nnominal\ncontroller", 0.20, PALETTE[2], y_top),
             ("Layer 2\nRL policy\n(residual)", 0.20, PALETTE[4], y_bot), ("fuse\nu_nom+delta_u", 0.42, PALETTE[6], y_mid),
             ("Layer 3\nCBF-QP\nsafety filter", 0.62, PALETTE[1], y_mid), ("environment\n/ robot", 0.84, PALETTE[7], y_mid)]
    for label, x, color, y in boxes:
        box = FancyBboxPatch((x, y - h / 2), xw, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                              fc=color, ec="white", alpha=0.92, zorder=3)
        ax.add_patch(box)
        ax.text(x + xw / 2, y, label, ha="center", va="center", fontsize=7.6, color="white",
                fontweight="bold", zorder=4)

    def arr(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="0.2", lw=1.3), zorder=2)
    arr(0.03 + xw, 0.5, 0.20, y_top)
    arr(0.03 + xw, 0.5, 0.20, y_bot)
    arr(0.20 + xw, y_top, 0.42, y_mid + 0.04)
    arr(0.20 + xw, y_bot, 0.42, y_mid - 0.04)
    arr(0.42 + xw, y_mid, 0.62, y_mid)
    arr(0.62 + xw, y_mid, 0.84, y_mid)
    ax.text(0.31, y_top + 0.16, "u_nom", ha="center", fontsize=7, style="italic")
    ax.text(0.31, y_bot - 0.16, "delta_u", ha="center", fontsize=7, style="italic")
    ax.text(0.52, y_mid + 0.06, "u_input", ha="center", fontsize=7, style="italic")
    ax.text(0.73, y_mid + 0.06, "u_safe", ha="center", fontsize=7, style="italic")
    ax.set_title("Residual-RL + CBF control architecture (L1+L2+L3 = L1_RL_CBF)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
#  2. Trajectories (FIGURE 2)
# --------------------------------------------------------------------------- #
def plot_trajectory(env, ax=None, title="", stride=4):
    traj = env.trajectory
    assert traj, "No trajectory recorded -- set record_trajectory=True in EnvConfig."
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 4.2))
    rob = np.array([t["robot"] for t in traj])
    hum = np.array([t["humans"] for t in traj])
    hr = traj[0]["hr"]
    goal = traj[0]["goal"]
    T = len(traj)
    for i in range(hum.shape[1]):
        ax.plot(hum[:, i, 0], hum[:, i, 1], color="0.72", lw=0.9, zorder=1)
    ax.plot(rob[:, 0], rob[:, 1], color=PALETTE[1], lw=2.0, zorder=3)
    for k in range(0, T, stride):
        a = 0.12 + 0.6 * k / max(T - 1, 1)
        for i in range(hum.shape[1]):
            ax.add_patch(Circle(hum[k, i], hr[i], fc="0.55", ec="none", alpha=a * 0.5, zorder=2))
        ax.add_patch(Circle(rob[k], env.robot_radius, fc=PALETTE[1], ec="none", alpha=a, zorder=4))
    ax.add_patch(Circle(goal, env.cfg.goal_tolerance, fc="none", ec=PALETTE[2], lw=1.8, ls="--", zorder=5))
    ax.plot(*rob[0], marker="s", ms=5, color=PALETTE[1], zorder=6)
    lim = env.cfg.circle_radius + 1.4
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=9)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    return ax


def plot_trajectory_from_trace(trace, ax=None, title="", stride=3):
    """Same visual as plot_trajectory() but from a trace.py record dict
    (used for figure 2's 5-panel comparison, since architectures other than
    the trained env don't necessarily have a live env.trajectory handy)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.0, 4.0))
    rob, hum, hr, goal = trace["robot_pos"], trace["human_pos"], trace["human_radius"], trace["goal"]
    T = len(rob)
    for i in range(hum.shape[1]):
        ax.plot(hum[:, i, 0], hum[:, i, 1], color="0.72", lw=0.9, zorder=1)
    ax.plot(rob[:, 0], rob[:, 1], color=PALETTE[1], lw=2.0, zorder=3)
    for k in range(0, T, stride):
        a = 0.12 + 0.6 * k / max(T - 1, 1)
        for i in range(hum.shape[1]):
            ax.add_patch(Circle(hum[k, i], hr[i], fc="0.55", ec="none", alpha=a * 0.5, zorder=2))
        ax.add_patch(Circle(rob[k], trace["robot_radius"], fc=PALETTE[1], ec="none", alpha=a, zorder=4))
    ax.add_patch(Circle(goal, 0.3, fc="none", ec=PALETTE[2], lw=1.8, ls="--", zorder=5))
    ax.plot(*rob[0], marker="s", ms=5, color=PALETTE[1], zorder=6)
    lim = float(np.max(np.abs(hum))) + 1.5 if hum.size else 6.0
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    return ax


def figure_02_trajectories(traces: dict, path, modes=None):
    modes = modes or [m for m in traces if "error" not in traces[m]]
    fig, axes = plt.subplots(1, len(modes), figsize=(3.6 * len(modes), 3.8))
    axes = np.atleast_1d(axes)
    for ax, mode in zip(axes, modes):
        tr = traces[mode]
        outcome = "success" if tr["metrics"].get("success") else ("collision" if tr["metrics"].get("collision") else "timeout")
        plot_trajectory_from_trace(tr, ax=ax, title=f"{MODE_LABEL.get(mode, mode)}\n({outcome})")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
#  3. Learning curves (FIGURE 14)
# --------------------------------------------------------------------------- #
def plot_learning_curves(runs_root, modes, metric="success", bins=40, ax=None, title=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6.0, 3.4))
    for ci, mode in enumerate(modes):
        curves, grid = [], None
        for d in (sorted(os.listdir(runs_root)) if os.path.isdir(runs_root) else []):
            if not d.startswith(mode + "__seed"):
                continue
            f = os.path.join(runs_root, d, "train_episodes.csv")
            if not os.path.exists(f):
                continue
            df = pd.read_csv(f)
            if metric not in df or df.empty:
                continue
            edges = np.linspace(0, df["timesteps"].max(), bins + 1)
            idx = np.clip(np.digitize(df["timesteps"], edges) - 1, 0, bins - 1)
            y = pd.Series(df[metric].values).groupby(idx).mean()
            y = y.reindex(range(bins)).interpolate().bfill().ffill().values
            grid = 0.5 * (edges[1:] + edges[:-1])
            curves.append(y)
        if not curves:
            continue
        c = np.vstack(curves)
        mu = c.mean(0)
        se = c.std(0, ddof=1) / np.sqrt(len(c)) if len(c) > 1 else np.zeros(bins)
        color = MODE_COLOR.get(mode, PALETTE[ci % len(PALETTE)])
        ax.plot(grid, mu, color=color, lw=1.6, label=MODE_LABEL.get(mode, mode))
        ax.fill_between(grid, mu - se, mu + se, color=color, alpha=0.18)
    ax.set_xlabel("environment steps")
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(title or f"Training {metric.replace('_',' ')}")
    ax.legend(fontsize=7, ncol=2)
    return ax


def figure_14_training_curves(runs_root, path, modes=RL_FIGURE_MODES):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    for ax, metric in zip(axes, ("success", "collision", "cbf_intervention_rate")):
        plot_learning_curves(runs_root, modes, metric=metric, ax=ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_14b_holdout_curriculum(runs_root, path, modes=RL_FIGURE_MODES):
    """Catastrophic-forgetting check: held-out EASY-only success rate over
    the course of (cumulative-curriculum) training. A flat-or-rising line
    means the cumulative pool is doing its job; a declining line means the
    policy is forgetting easy scenarios despite still seeing them in the
    training mix, and the curriculum schedule needs revisiting."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    any_data = False
    for ci, mode in enumerate(modes):
        curves, grid = [], None
        for d in (sorted(os.listdir(runs_root)) if os.path.isdir(runs_root) else []):
            if not d.startswith(mode + "__seed"):
                continue
            f = os.path.join(runs_root, d, "held_out_easy_eval.csv")
            if not os.path.exists(f):
                continue
            df = pd.read_csv(f)
            if df.empty:
                continue
            curves.append((df["timesteps"].values, df["easy_holdout_success"].values))
        if not curves:
            continue
        any_data = True
        # align on the shortest curve's checkpoints (eval cadence is identical across seeds by construction)
        min_len = min(len(t) for t, _ in curves)
        grid = curves[0][0][:min_len]
        vals = np.vstack([v[:min_len] for _, v in curves])
        mu = vals.mean(0)
        se = vals.std(0, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else np.zeros(min_len)
        color = MODE_COLOR.get(mode, PALETTE[ci % len(PALETTE)])
        ax.plot(grid, mu, color=color, lw=1.8, marker="o", ms=3, label=MODE_LABEL.get(mode, mode))
        ax.fill_between(grid, mu - se, mu + se, color=color, alpha=0.18)
    ax.axhline(0.0, color="0.7", lw=0.8)
    ax.set_xlabel("environment steps (cumulative, across all curriculum stages)")
    ax.set_ylabel("held-out EASY-only success rate")
    ax.set_title("Catastrophic-forgetting check: does easy-scenario\ncompetence hold up through the curriculum?")
    ax.legend(fontsize=7)
    if not any_data:
        ax.text(0.5, 0.5, "no held_out_easy_eval.csv found", ha="center", va="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
#  4. Grouped bar / Pareto -- reused, generalised group_col (was "config")
# --------------------------------------------------------------------------- #
def plot_grouped_bars(agg, metrics, titles=None, reference=None, group_col="mode", ncols=3):
    n = len(metrics)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.0 * nrows))
    axes = np.atleast_1d(axes).ravel()
    order = list(agg[group_col])
    for k, m in enumerate(metrics):
        ax = axes[k]
        mu = agg[f"{m}_mean"].values
        ci = agg[f"{m}_ci95"].fillna(0).values
        cols = [MODE_COLOR.get(c, PALETTE[0]) if c != reference else PALETTE[1] for c in order]
        ax.bar(range(len(order)), mu, yerr=ci, capsize=3, color=cols, edgecolor="white", linewidth=0.6)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([MODE_LABEL.get(o, o) for o in order], rotation=55, ha="right", fontsize=7)
        ax.set_title((titles or {}).get(m, m.replace("_", " ")), fontsize=9)
    for k in range(n, len(axes)):
        axes[k].axis("off")
    fig.tight_layout()
    return fig


def plot_pareto(agg, x, y, label_col="mode", ax=None, annotate=True):
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.0))
    pts = agg[[label_col, f"{x}_mean", f"{y}_mean"]].dropna().reset_index(drop=True)
    for i, r in agg.iterrows():
        color = MODE_COLOR.get(r[label_col], PALETTE[i % len(PALETTE)])
        ax.errorbar(r[f"{x}_mean"], r[f"{y}_mean"], xerr=r.get(f"{x}_ci95", 0), yerr=r.get(f"{y}_ci95", 0),
                    fmt="o", ms=8, color=color, ecolor="0.6", elinewidth=0.9, capsize=2)
        if annotate:
            ax.annotate(MODE_LABEL.get(r[label_col], r[label_col]), (r[f"{x}_mean"], r[f"{y}_mean"]),
                        textcoords="offset points", xytext=(6, 4), fontsize=7)
    if len(pts) > 1:
        s = pts.sort_values(f"{x}_mean")
        front, best_y = [], np.inf
        for _, r in s.iterrows():
            if r[f"{y}_mean"] <= best_y:
                front.append((r[f"{x}_mean"], r[f"{y}_mean"])); best_y = r[f"{y}_mean"]
        if len(front) > 1:
            fx, fy = zip(*front)
            ax.plot(fx, fy, "--", color="0.4", lw=1.0, zorder=0, label="non-dominated frontier")
    ax.set_xlabel(x.replace("_", " "))
    ax.set_ylabel(y.replace("_", " "))
    ax.set_title("Safety / efficiency trade-off\n(non-dominance only -- not an overall ranking)", fontsize=8.5)
    ax.legend(fontsize=6.5)
    return ax


def to_latex(agg, metrics, group_col="mode", fmt="{:.3f}", caption="", label="tab:results"):
    hdr = " & ".join(["Architecture"] + [m.replace("_", " ") for m in metrics])
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "c" * len(metrics) + "}", r"\toprule", hdr + r" \\", r"\midrule"]
    for _, r in agg.iterrows():
        cells = [str(r[group_col]).replace("_", r"\_")]
        for m in metrics:
            mu, ci = r[f"{m}_mean"], r.get(f"{m}_ci95", np.nan)
            cells.append(f"${fmt.format(mu)}\\pm{fmt.format(0 if pd.isna(ci) else ci)}$")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  5. New, CBF/architecture-specific figures
# --------------------------------------------------------------------------- #
def figure_05_clearance_cdf(per_episode, path, modes=None):
    modes = modes or list(per_episode["mode"].unique())
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for mode in modes:
        v = per_episode.loc[per_episode["mode"] == mode, "min_clearance"].dropna().sort_values().values
        if len(v) == 0:
            continue
        y = np.linspace(0, 1, len(v))
        ax.plot(v, y, color=MODE_COLOR.get(mode, "gray"), lw=1.8, label=MODE_LABEL.get(mode, mode))
    ax.axvline(0.0, color="k", lw=1.0, ls=":", label="physical contact (clearance=0)")
    ax.set_xlabel("minimum clearance per episode [m]")
    ax.set_ylabel("CDF")
    ax.set_title("Minimum-clearance distribution")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_06_intervention_rate(agg, path, modes=CBF_FIGURE_MODES):
    """Intervention rate split by cause (v5.5). The v5.4.1 single bar counted
    speed trims -- proposals that were merely faster than v_max -- as
    interventions, which made the end-to-end policy look like the arm that
    needed the filter most when it needed safety corrections least."""
    sub = agg[agg["mode"].isin(modes)].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    x = np.arange(len(sub))
    safety = sub["cbf_safety_intervention_rate_mean"].values
    trim = sub["cbf_speed_trim_rate_mean"].values
    ax.bar(x, safety, color=CAUSE_COLOR["safety"], label="safety correction (barrier / slack)",
           yerr=sub["cbf_safety_intervention_rate_ci95"].fillna(0), capsize=3)
    ax.bar(x, trim, bottom=safety, color=CAUSE_COLOR["speed"], label="speed trim only (|u| > v_max)")
    ax.set_xticks(x); ax.set_xticklabels([MODE_LABEL.get(m, m) for m in sub["mode"]], rotation=20, ha="right")
    ax.set_ylabel("fraction of steps")
    ax.set_title("Why does the CBF modify the command?")
    ax.set_ylim(0, max(1e-3, float(np.nanmax(safety + trim))) * 1.30)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_07_intervention_magnitude(per_episode, path, modes=CBF_FIGURE_MODES):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for mode in modes:
        v = per_episode.loc[(per_episode["mode"] == mode) & (per_episode["cbf_intervention_episode"] > 0),
                             "cbf_intervention_magnitude_mean"].dropna().values
        if len(v) == 0:
            continue
        ax.hist(v, bins=25, alpha=0.55, color=MODE_COLOR.get(mode, "gray"), label=MODE_LABEL.get(mode, mode),
                density=True)
    ax.set_xlabel("mean per-episode CBF intervention magnitude  ||u_safe - u_input|| [m/s]")
    ax.set_ylabel("density")
    ax.set_title("CBF intervention magnitude distribution")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_11_vs_difficulty(agg_by_diff, metric, path, title=None, modes=None):
    modes = modes or list(agg_by_diff["mode"].unique())
    diffs = ["easy", "medium", "hard"]
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for mode in modes:
        sub = agg_by_diff[agg_by_diff["mode"] == mode].set_index("difficulty").reindex(diffs)
        ax.errorbar(diffs, sub[f"{metric}_mean"], yerr=sub[f"{metric}_ci95"].fillna(0),
                    marker="o", ms=5, color=MODE_COLOR.get(mode, "gray"), label=MODE_LABEL.get(mode, mode))
    ax.set_xlabel("scenario difficulty"); ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(title or f"{metric.replace('_',' ')} vs. difficulty")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_13_solve_time(per_episode, path, modes=CBF_FIGURE_MODES):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for mode in modes:
        v = per_episode.loc[per_episode["mode"] == mode, "cbf_solve_time_mean"].dropna().values * 1000.0
        if len(v) == 0:
            continue
        ax.hist(v, bins=30, alpha=0.55, color=MODE_COLOR.get(mode, "gray"), label=MODE_LABEL.get(mode, mode),
                density=True)
    ax.set_xlabel("mean per-episode CBF-QP solve time [ms]")
    ax.set_ylabel("density")
    ax.set_title("CBF-QP computational cost")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_15_intervention_vs_clearance(per_episode, path, modes=CBF_FIGURE_MODES):
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    for mode in modes:
        sub = per_episode[per_episode["mode"] == mode]
        ax.scatter(sub["cbf_intervention_rate"], sub["min_clearance"], s=10, alpha=0.5,
                   color=MODE_COLOR.get(mode, "gray"), label=MODE_LABEL.get(mode, mode))
    ax.axhline(0.0, color="k", lw=1.0, ls=":")
    ax.set_xlabel("CBF intervention rate (per episode)")
    ax.set_ylabel("minimum clearance [m]")
    ax.set_title("Does more intervention buy more clearance?")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_16_command_timeline(trace, path, title=""):
    """Nominal vs. residual vs. CBF-filtered command over one representative
    episode (mode should be L1_RL_CBF for all three layers to be present)."""
    u_nom, u_input, u_safe = trace["u_nom"], trace["u_input"], trace["u_safe"]
    t = np.arange(len(u_safe)) * 0.25
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.2), sharex=True)
    for comp, ax, name in zip((0, 1), axes, ("v_x [m/s]", "v_y [m/s]")):
        ax.plot(t, u_nom[:, comp], color=PALETTE[2], lw=1.4, label="u_nom (Layer 1)")
        ax.plot(t, u_input[:, comp], color=PALETTE[6], lw=1.4, ls="--", label="u_input = u_nom+delta_u")
        ax.plot(t, u_safe[:, comp], color=PALETTE[1], lw=1.8, label="u_safe (post-CBF)")
        interv = np.asarray(trace["cbf_intervention"])
        if interv.any():
            ax.fill_between(t, ax.get_ylim()[0], ax.get_ylim()[1], where=interv, color=PALETTE[1],
                            alpha=0.08, step="mid", label="CBF intervening" if comp == 0 else None)
        ax.set_ylabel(name)
    axes[-1].set_xlabel("time [s]")
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle(title or "Nominal -> residual -> CBF-filtered command timeline (L1+RL+CBF)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
#  6. v5.5 study figures
# --------------------------------------------------------------------------- #
DIFFS = ["easy", "medium", "hard"]


def figure_17_authority_2x2(t2a, path, difficulty="hard"):
    """Study 2A: success and CBF slack rate for the braking x steering 2x2.

    `t2a`: study_table output with columns arm, braking, steering, difficulty,
    success_mean, cbf_slack_rate_mean, ...
    """
    sub = t2a[t2a["difficulty"] == difficulty]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    for ax, metric, title, cmap in ((axes[0], "success", "success", "Greens"),
                                    (axes[1], "cbf_slack_rate", "CBF slack rate (no safe command)", "Reds")):
        M = np.full((2, 2), np.nan)
        for _, r in sub.iterrows():
            M[{"small": 0, "large": 1}[r["braking"]], {"small": 0, "large": 1}[r["steering"]]] = r[f"{metric}_mean"]
        im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1 if metric == "success" else max(0.05, np.nanmax(M)))
        for i in range(2):
            for j in range(2):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["small steering\n(r_lat 0.5)", "large steering\n(r_lat 1.2)"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["small braking\n(>= 0.7 m/s)", "large braking\n(can stop)"])
        ax.grid(False); ax.set_title(f"{title} -- {difficulty}")
        fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axes[2]
    for arm, g in t2a.groupby("arm"):
        g = g.set_index("difficulty").reindex(DIFFS)
        ax.errorbar(DIFFS, g["success_mean"], yerr=g["success_ci95"].fillna(0), marker="o", ms=4, label=arm)
    ax.set_ylim(0, 1.02); ax.set_ylabel("success"); ax.set_title("success by difficulty"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_18_nominal_comparison(t2b, path):
    """Study 2B: crowd-blind (L1*) vs crowd-aware ORCA (O1*) nominal, per difficulty."""
    arms = list(dict.fromkeys(t2b["arm"]))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.8))
    w = 0.8 / max(len(arms), 1)
    for ax, metric, title in ((axes[0], "success", "success"),
                              (axes[1], "cbf_slack_rate", "CBF slack rate (no safe command)")):
        for k, arm in enumerate(arms):
            g = t2b[t2b["arm"] == arm].set_index("difficulty").reindex(DIFFS)
            mode = g["mode"].dropna().iloc[0] if g["mode"].notna().any() else ""
            ax.bar(np.arange(3) + (k - (len(arms) - 1) / 2) * w, g[f"{metric}_mean"], width=w,
                   yerr=g[f"{metric}_ci95"].fillna(0), capsize=2,
                   color=MODE_COLOR.get(mode, PALETTE[k % len(PALETTE)]),
                   hatch="//" if "1.20" in arm else None, edgecolor="white", label=arm)
        ax.set_xticks(range(3)); ax.set_xticklabels(DIFFS); ax.set_title(title)
        ax.set_ylim(bottom=0)
    axes[0].set_ylim(0, 1.05)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(l), 4), fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.10, 1, 1)); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_19_runup(runup, path):
    """State analysis: the 2 s before the first infeasible step, per policy."""
    labels = list(dict.fromkeys(runup["label"]))
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.5), sharex=True)
    x = np.arange(-8, 1)
    for k, lab in enumerate(labels):
        g = runup[runup["label"] == lab]
        c = PALETTE[k % len(PALETTE)]
        n = int(g["n_episodes"].iloc[0])
        axes[0].plot(x, g["feas_margin"].values, color=c, marker="o", ms=3, label=f"{lab} (n={n})")
        axes[1].plot(x, g["fwd_in"].values, color=c, ls="--", lw=1.2)
        axes[1].plot(x, g["fwd_safe"].values, color=c, lw=1.8)
        axes[2].plot(x, g["n_active"].values, color=c, marker="o", ms=3)
    axes[0].axhline(0, color="k", lw=0.8, ls=":")
    axes[0].set_title("feasibility margin [m/s]  (< 0: no safe command)")
    axes[1].set_title("speed toward goal: proposed (--) vs filtered (-)")
    axes[2].set_title("constraints that standing still breaks")
    for ax in axes:
        ax.set_xlabel("steps before first infeasible step (0.25 s each)")
    axes[0].legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_20_intervention_by_cause(tab, path, group_col="arm", difficulty="hard"):
    """Stacked safety-correction vs speed-trim rate for any study table."""
    sub = tab[tab["difficulty"] == difficulty].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(max(4.5, 0.9 * len(sub) + 1.5), 3.6))
    x = np.arange(len(sub))
    s = sub["cbf_safety_intervention_rate_mean"].values
    t = sub["cbf_speed_trim_rate_mean"].values
    ax.bar(x, s, color=CAUSE_COLOR["safety"], label="safety correction",
           yerr=sub["cbf_safety_intervention_rate_ci95"].fillna(0), capsize=3)
    ax.bar(x, t, bottom=s, color=CAUSE_COLOR["speed"], label="speed trim only")
    ax.set_xticks(x); ax.set_xticklabels(sub[group_col], rotation=25, ha="right")
    ax.set_ylabel("fraction of steps"); ax.set_title(f"CBF interventions by cause -- {difficulty}")
    ax.set_ylim(0, max(1e-3, float(np.nanmax(s + t))) * 1.30)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path



# --------------------------------------------------------------------------- #
#  7. v7 figures
# --------------------------------------------------------------------------- #
def figure_21_required_bound(tb, path):
    """Success and CBF slack rate against the residual bound, for the goal and
    ORCA nominals (r = 0: the nominal + CBF with no residual)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    style = {"goal": (PALETTE[1], "o", "goal-seeking nominal (L1)"),
             "orca": (PALETTE[6], "s", "ORCA nominal (O1)")}
    for nom, g in tb[tb["difficulty"] == "hard"].groupby("nominal"):
        g = g.sort_values("r")
        c, mk, lab = style[nom]
        axes[0].errorbar(g["r"], g["success_mean"], yerr=g["success_ci95"].fillna(0), color=c, marker=mk,
                         capsize=3, label=lab)
        axes[1].errorbar(g["r"], g["cbf_slack_rate_mean"], yerr=g["cbf_slack_rate_ci95"].fillna(0), color=c,
                         marker=mk, capsize=3, label=lab)
    axes[0].set_ylim(0, 1.03); axes[0].set_ylabel("success (hard)"); axes[0].axhline(0.9, color="k", ls=":", lw=0.8)
    axes[1].set_ylabel("CBF slack rate (no safe command)"); axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlabel("residual bound r [m/s]  (0 = nominal + CBF, no residual)")
    axes[0].legend(fontsize=8)
    axes[0].set_title("How large must the residual bound be?")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_22_density_sweep(td, path, arms=None):
    """Success and slack rate against crowd size (hard speeds, fixed field)."""
    arms = arms or list(dict.fromkeys(td["arm"]))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    cmap = plt.get_cmap("tab20")
    for k, arm in enumerate(arms):
        g = td[td["arm"] == arm].sort_values("n_humans")
        if g.empty:
            continue
        c = cmap(k % 20)                     # one distinct colour per arm (14 arms > PALETTE)
        ls = "--" if arm.startswith("O1") else "-"
        axes[0].plot(g["n_humans"], g["success_mean"], color=c, ls=ls, marker="o", ms=3, label=arm)
        axes[1].plot(g["n_humans"], g["cbf_slack_rate_mean"], color=c, ls=ls, marker="o", ms=3)
    for ax in axes:
        ax.axvline(8, color="k", ls=":", lw=0.8)
        ax.set_xlabel("pedestrians (training: 8; policy observes the nearest 8)")
    axes[0].set_ylim(0, 1.03); axes[0].set_ylabel("success"); axes[0].axhline(0.9, color="gray", ls=":", lw=0.8)
    axes[1].set_ylabel("CBF slack rate"); axes[1].set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_23_scenario_transfer(tt, path):
    """Success per arm in circle crossing vs the two transfer scenarios."""
    scen = ["circle", "square_crossing", "random_goals"]
    arms = list(dict.fromkeys(tt["arm"]))
    fig, axes = plt.subplots(1, 2, figsize=(max(9, 0.8 * len(arms) + 4), 3.9))
    w = 0.8 / len(scen)
    for ax, metric, title in ((axes[0], "success", "success"), (axes[1], "cbf_slack_rate", "CBF slack rate")):
        for k, s_ in enumerate(scen):
            g = tt[tt["scenario"] == s_].set_index("arm").reindex(arms)
            ax.bar(np.arange(len(arms)) + (k - 1) * w, g[f"{metric}_mean"], width=w,
                   yerr=g[f"{metric}_ci95"].fillna(0), capsize=2, color=PALETTE[[1, 6, 8][k]], label=s_)
        ax.set_xticks(range(len(arms))); ax.set_xticklabels(arms, rotation=35, ha="right", fontsize=7)
        ax.set_title(f"{title} (8 pedestrians, hard speeds)"); ax.set_ylim(bottom=0)
    axes[0].set_ylim(0, 1.05); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
#  v7.1 figures
# --------------------------------------------------------------------------- #
def figure_24_study3b(t3b, path):
    """Study 3B: success in square crossing by difficulty, for policies TRAINED in
    square crossing (solid) and the same designs trained in circle crossing
    (hatched), with the nominal + CBF references."""
    diffs = ["easy", "medium", "hard"]
    arms = list(dict.fromkeys(t3b["arm"]))
    fig, axes = plt.subplots(1, 2, figsize=(max(10, 1.1 * len(arms) + 4), 4.0))
    w = 0.8 / len(diffs)
    for ax, metric, title in ((axes[0], "success", "success"), (axes[1], "cbf_slack_rate", "CBF slack rate")):
        for k, d in enumerate(diffs):
            g = t3b[t3b["difficulty"] == d].set_index("arm").reindex(arms)
            bars = ax.bar(np.arange(len(arms)) + (k - 1) * w, g[f"{metric}_mean"], width=w,
                          yerr=g[f"{metric}_ci95"].fillna(0), capsize=2,
                          color=PALETTE[[2, 3, 1][k]], label=d, edgecolor="white")
            for bar, tr in zip(bars, g["trained_in"].fillna("")):
                if tr == "circle":
                    bar.set_hatch("///"); bar.set_alpha(0.7)
        ax.set_xticks(range(len(arms))); ax.set_xticklabels(arms, rotation=35, ha="right", fontsize=7)
        ax.set_title(f"{title} in square crossing (hatched: trained in circle crossing)", fontsize=8)
        ax.set_ylim(bottom=0)
    axes[0].set_ylim(0, 1.05); axes[0].axhline(0.9, color="k", ls=":", lw=0.8); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_25_required_bound_prediction(curves, comparison, path):
    """Left: coverage curves C(r) of the required bound on nominal + CBF rollouts
    (no training), per nominal and difficulty, for each layout. Right: predicted
    bound against the empirical interval from training."""
    layouts = list(dict.fromkeys(curves["scenario"]))
    fig, axes = plt.subplots(1, len(layouts) + 1, figsize=(4.6 * (len(layouts) + 1), 3.8))
    sty = {"goal": PALETTE[1], "orca": PALETTE[6]}
    ls = {"easy": ":", "medium": "--", "hard": "-"}
    for ax, lay in zip(axes, layouts):
        for (nom, d), g in curves[curves["scenario"] == lay].groupby(["nominal", "difficulty"]):
            ax.plot(g["r"], g["coverage_feasible"], color=sty.get(nom, "k"), ls=ls.get(d, "-"), lw=1.6,
                    label=f"{nom}, {d}")
        q = comparison["prediction_quantile"].iloc[0] if len(comparison) else 0.75
        ax.axhline(q, color="0.4", lw=0.8)
        ax.set_xlim(0, 2.0); ax.set_ylim(0, 1.02)
        ax.set_xlabel("residual bound r [m/s]")
        ax.set_ylabel("share of states (with a safe command)\nwhose required bound <= r")
        ax.set_title(f"nominal + CBF rollouts, {lay}", fontsize=9)
    axes[0].legend(fontsize=6, ncol=2)
    ax = axes[-1]
    c = comparison.reset_index(drop=True)
    for i, r in c.iterrows():
        col = sty.get(r["nominal"], "k")
        if np.isfinite(r["hi"]):
            if r["hi"] - r["lo"] > 1e-9:
                ax.plot([i, i], [r["lo"], r["hi"]], color=col, lw=6, alpha=0.35, solid_capstyle="butt")
            else:   # required bound exactly r["hi"] (e.g. 0: nominal + CBF already enough)
                ax.plot([i - 0.3, i + 0.3], [r["hi"], r["hi"]], color=col, lw=3, alpha=0.6)
        ax.plot(i, r["predicted_bound"], marker={"inside": "o", "below": "v", "above": "^"}.get(r["verdict"], "x"),
                color=col, ms=7, mec="k")
    ax.set_xticks(range(len(c)))
    ax.set_xticklabels([f"{r.nominal}\n{r.scenario[:6]}\n{r.difficulty}" for _, r in c.iterrows()], fontsize=6)
    ax.set_ylabel("residual bound r [m/s]")
    ax.set_title("predicted (marker) vs empirical interval from training (bar)\n"
                 "o inside   ^ above (bound larger than needed)   v below (too small)", fontsize=8)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path


def figure_26_early_training(curves, path):
    """Training success on easy scenarios over the first part of training, per
    design (mean over seeds): residual designs start from the nominal's
    competence, end-to-end designs from zero."""
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for k, (arm, g) in enumerate(curves.groupby("arm", sort=False)):
        ax.plot(g["timesteps"], g["success"], lw=1.6, marker="o", ms=3, color=plt.get_cmap("tab10")(k % 10),
                ls="--" if arm.startswith("L2") else "-", label=arm)
    ax.set_ylim(0, 1.03); ax.set_xlabel("training steps"); ax.set_ylabel("training success (easy scenarios)")
    ax.set_title("Early training: success on easy scenarios")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return path
