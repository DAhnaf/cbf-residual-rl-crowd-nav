"""
Single source of truth for every configurable parameter in the project.
Nothing environment-, CBF-, RL-, training-, or evaluation-related should be
hardcoded anywhere else -- import from here.
"""
from dataclasses import dataclass, field, asdict, replace
from typing import Optional
import json
import os

from crowd_env2 import EnvConfig
from nominal import NominalConfig
from cbf import CBFConfig
from control import ArchConfig


@dataclass
class RLConfig:
    algorithm: str = "PPO"
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    batch_size: int = 512
    n_steps_per_env: int = 512          # n_steps; rollout = n_steps_per_env * n_envs
    n_epochs: int = 10
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: tuple = (256, 256)
    residual_limit: float = 0.5         # m/s, bound on ||delta_u|| (residual modes only)
    cbf_intervention_penalty: float = 0.0    # lambda_C. Set to 0.0 in v5.3: this is the
                                             # STUDY VARIABLE, so the baseline arm must be
                                             # lambda_C = 0, and at the v5.1 reward scale a
                                             # non-zero default was catastrophic. Measured on
                                             # the v5.1 run, the shaping penalty accumulated
                                             # to -1.42 per episode against a goal bonus of
                                             # +1.00 and a collision penalty of -0.25, so a
                                             # successful episode scored -0.42 while colliding
                                             # immediately scored -0.25: collision strictly
                                             # dominated success. The 0.1 value was calibrated
                                             # against the old w_goal=5.0 and was not rescaled
                                             # when the reward was renormalised in v5.1.
                                             # NOTE: env.w_smooth already penalises jerk in the
                                             # POST-filter command, so it implicitly charges for
                                             # CBF corrections too. Any lambda_C sweep should
                                             # report that as a confound.
                                             # Term: -lambda_C * ||u_safe-u_input||^2 (CBF-RL credit assignment)
    residual_magnitude_penalty: float = 0.0  # lambda_R; same rescaling issue, same reasoning.
                                             # Term: -lambda_R * ||delta_u||^2 (discourage residual "takeover")
    l2_personal_space_penalty: float = 0.0   # RETIRED in v5.1 -- kept at 0.0 so the
    l2_ttc_penalty: float = 0.0              # mechanism in control.py still exists and
                                             # remains unit-tested, but is inactive.
                                             #
                                             # Through v5.0 these applied dense proximity
                                             # shaping to L2 ONLY, at weights of 0.5 each.
                                             # Two things were wrong with that. First, the
                                             # asymmetry confounded the central comparison:
                                             # the CBF-filtered arms were denied the very
                                             # signal needed to learn avoidance, so the
                                             # filter could not help but look indispensable.
                                             # Second, the weights were far too large -- the
                                             # validated specification uses 0.20 for personal
                                             # space and 0.02 for TTC against a goal bonus of
                                             # 1.0, so 0.5 against a goal bonus of 5.0 left
                                             # TTC roughly 5x too strong while progress was
                                             # too weak, which is what produced L2's frozen
                                             # "safe but useless" policy (0% success,
                                             # ~100% timeout).
                                             #
                                             # Both terms now live in crowd_env2.py's shared
                                             # reward (w_space, w_ttc) and apply to every
                                             # architecture at the validated ratios.
    residual_limit_axes: Optional[tuple] = None   # v5.5, Study 2A: (r_back, r_fwd, r_lat) per-axis bound in
                                                  # the goal frame; None = symmetric residual_limit box.
                                                  # Set per run through pcfg_for_run(), never globally.
    seed: int = 0


@dataclass
class TrainingConfig:
    total_runtime_budget_hours: float = 12.0
    safety_margin_hours: float = 3.5   # v7.1: 3.5 (v7: 3.0, v6: 2.5). v7's post-training cells
                                       # took 3.6 h, 1.8 h of it the crowd-size sweep. v7.1 reuses
                                       # the unchanged v7 evaluations (crowd sweep, transfer, OOD)
                                       # and adds Study 3B, the required-bound prediction and a
                                       # larger state analysis, about 3 h in all.
                                       # Reserved for evaluation, statistics, figures and
                                       # export after training ends. v5.4.1 used 0.5 h, enough
                                       # for the 0.49 h its post-training cells took. v5.5 adds
                                       # Study 2A/2B evaluation and the state analysis (about
                                       # 1.5-2 h in total), so the margin is raised; training
                                       # that does not fit resumes in the next session (see
                                       # allocate_run_shares). It cannot go to zero: the
                                       # platform kills the session at 12 h, and a kill
                                       # mid-write loses the results being saved.
    allocate_run_shares: bool = False  # v5.5. True = v5.4.1 behaviour: split the remaining time
                                       # across ALL remaining runs, so if the plan cannot fit,
                                       # EVERY run is stopped early and undertrained. False =
                                       # each run may use the whole remaining budget, so runs
                                       # finish one at a time and at most one is interrupted;
                                       # it resumes from its checkpoint next session. False is
                                       # the right choice whenever training spans sessions,
                                       # because undertrained runs are not comparable to the
                                       # fully trained ones already on disk.
    allow_timestep_reduction: bool = False  # v5.5. The runtime-benchmark cell used to CUT
                                       # ppo_total_timesteps when the projected plan exceeded the
                                       # budget. With runs reused from an earlier session, that
                                       # would train new arms for fewer steps than the arms they
                                       # are compared against. Off by default: the cell warns and
                                       # the plan spans sessions instead.
    ppo_total_timesteps: int = 1_500_000     # per policy; adjusted downward by the runtime-budget guard
    n_envs: int = 8
    train_seeds: tuple = (0, 1, 2)           # 3 seeds per RL architecture -- multiple seeds separate a real
                                              # architecture effect from run-to-run training variance, which
                                              # matters more for an on-policy method whose training can be
                                              # noisy near convergence. Observed wall-time (not the runtime-
                                              # benchmark cell's own projection, which is optimistic and
                                              # should not be trusted for planning -- see that cell's own
                                              # note): L2/L1_RL ~16 min/seed, L1_RL_CBF ~105 min/seed (the
                                              # per-step CBF-QP solve dominates its cost) -> 3 seeds x 3
                                              # architectures comfortably fits the training budget below.
    train_difficulty: tuple = ("easy", "medium", "hard")   # curriculum stages, in order
    curriculum_stage_fractions: tuple = (0.3, 0.3, 0.4)     # fraction of ppo_total_timesteps per stage
    curriculum_stage_weights: tuple = ((1.0,), (0.5, 0.5), (0.2, 0.3, 0.5))  # sampling weights within
                                              # each stage's difficulty pool -- cumulative pooling alone
                                              # (uniform sampling within a stage) gives "hard" a much
                                              # smaller total share of training exposure than "easy" gets,
                                              # since hard only enters in the final stage; explicit weights
                                              # control that balance directly rather than leaving it implicit
    checkpoint_every_steps: int = 100_000
    quick_test: bool = False


@dataclass
class EvalConfig:
    n_eval_seeds: int = 120
    test_seed_base: int = 10_000_000     # disjoint from every training seed stream
    difficulty_levels: tuple = ("easy", "medium", "hard")
    confidence_level: float = 0.95
    reference_method: str = "L1"         # baseline other methods are paired-compared against


@dataclass
class ProjectConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    nominal: NominalConfig = field(default_factory=NominalConfig)
    # v5.5, Study 2B: the crowd-aware nominal used by the O1* modes. Same speed
    # limit, slow-down profile and goal tolerance as `nominal`; kind="orca".
    orca_nominal: NominalConfig = field(default_factory=lambda: NominalConfig(kind="orca"))
    cbf: CBFConfig = field(default_factory=CBFConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    global_seed: int = 0

    def arch_config(self, mode: str) -> ArchConfig:
        from control import NOMINAL_KIND
        nominal_cfg = self.orca_nominal if NOMINAL_KIND.get(mode) == "orca" else self.nominal
        return ArchConfig(mode=mode, residual_limit=self.rl.residual_limit,
                           residual_limit_axes=(self.rl.residual_limit_axes
                                                if mode in RESIDUAL_MODES else None),
                           cbf_intervention_penalty=self.rl.cbf_intervention_penalty,
                           residual_magnitude_penalty=self.rl.residual_magnitude_penalty,
                           personal_space_penalty=self.rl.l2_personal_space_penalty if mode.startswith("L2") else 0.0,
                           ttc_penalty=self.rl.l2_ttc_penalty if mode.startswith("L2") else 0.0,
                           nominal_cfg=nominal_cfg, cbf_cfg=self.cbf)

    def to_json(self, path: str):
        def _c(x):
            return asdict(x) if hasattr(x, "__dataclass_fields__") else x
        payload = {k: _c(v) for k, v in asdict(self).items()}
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2, default=str)


# The six-architecture main study. Unchanged in v5.5: the Study 2B modes are
# evaluated in their own section and tables, so the main comparison, its
# figures and its Holm-Bonferroni family are exactly those of v5.4.1.
EXPERIMENT_MODES = ("L1", "L2", "L1_CBF", "L1_RL", "L1_RL_CBF", "L2_CBF")
REQUIRES_TRAINING = {"L1": False, "L2": True, "L1_CBF": False, "L1_RL": True,
                     "L1_RL_CBF": True, "L2_CBF": True,
                     "O1": False, "O1_CBF": False, "O1_RL_CBF": True}
RESIDUAL_MODES = ("L1_RL", "L1_RL_CBF", "O1_RL_CBF")


# --------------------------------------------------------------------------- #
#  v5.5 studies
# --------------------------------------------------------------------------- #
# Study 2A -- braking vs steering authority. The symmetric bound r limits two
# different things at once: how far the residual can change the speed toward
# the goal, and how far it can steer sideways. At r = 0.5 both are small (the
# robot can never propose less than 1.2 - 0.5 = 0.7 m/s toward the goal); at
# r = 1.2 both are large. The two arms below complete the 2 x 2:
#
#                         small steering (0.5)     large steering (1.2)
#   small braking (0.5)   L1_RL_CBF, r=0.5         auth_swerve       <- new
#   large braking (1.2)   auth_brake     <- new    L1_RL_CBF, r=1.2
#
# r_fwd (speeding up) is 0.5 in both new arms. It matters little: the goal
# nominal already runs at v_max, so forward corrections beyond it are trimmed
# by the speed limit (the "speed_only" interventions). The r = 1.2 corner has
# r_fwd = 1.2 because it is the existing symmetric run, reused unchanged.
STUDY_2A_VARIANTS = {
    #  run_tag        (r_back, r_fwd, r_lat)
    "auth_brake":  (1.2, 0.5, 0.5),    # can slow to a stop, steering as at r = 0.5
    "auth_swerve": (0.5, 0.5, 1.2),    # steering as at r = 1.2, never below 0.7 m/s forward
}
# Study 2B -- a crowd-aware nominal. O1_RL_CBF across the bound range. v7 adds
# r = 0.25 and 0.1 to find where the ORCA nominal starts to need a larger bound
# (r = 0 is O1_CBF, which has no residual at all).
STUDY_2B_LIMITS = (0.1, 0.25, 0.5, 1.2)

# v7 -- crowd-size sweep and scenario transfer (evaluation only, no training).
# Capped at 20: beyond that the fixed-radius spawning ring saturates (at 25
# pedestrians 43% of scenarios need redrawing before a valid, non-overlapping
# layout exists, so the evaluated set would be biased toward the layouts that
# happen to fit). The pipeline reports the redraw rate per crowd size.
DENSITY_SWEEP_COUNTS = (4, 6, 8, 10, 12, 14, 16, 18, 20)
TRANSFER_SCENARIOS = ("square_crossing", "random_goals")
STUDY_2B_MODES = ("O1", "O1_CBF", "O1_RL_CBF")

# v7.1 -- Study 3B: the same residual + filter designs TRAINED in square
# crossing. v7 evaluated circle-trained policies in square crossing, where the
# ORCA nominal at r = 0.5 fell 11 points short of r = 1.2; that mixes the
# layout's effect with unfamiliarity. Retraining in the layout separates them.
# Run tags: "sq" (r = RLConfig.residual_limit, 0.5) and "sq_rlim1p20".
STUDY_3B_SCENARIO = "square_crossing"
STUDY_3B_TAG_PREFIX = "sq"
STUDY_3B_MODES = ("L1_RL_CBF", "O1_RL_CBF")
STUDY_3B_LIMITS = (0.5, 1.2)

# v7.1 -- required-bound prediction from nominal + CBF rollouts (no training).
# For every state such a rollout visits, the required bound is the smallest
# symmetric residual bound r whose proposal box around the nominal command
# contains a command the filter passes unchanged. The prediction for a
# (nominal, layout, difficulty) is this quantile of the required bound over the
# states where a safe command exists at all. 0.75 was FIXED on the v7
# circle-crossing results (it falls inside the empirical required-bound
# interval in 4 of the 6 nominal x difficulty settings and ranks all six almost
# correctly); the square-crossing runs of Study 3B are the held-out test.
REQUIRED_BOUND_QUANTILE = 0.75


def rlim_tag(r: float) -> str:
    return f"rlim{r:.2f}".replace(".", "p")


def study3b_tag(r: float, base: float = 0.5) -> str:
    """'sq' at the baseline bound, else 'sq_rlim1p20' etc."""
    return STUDY_3B_TAG_PREFIX if abs(r - base) < 1e-12 else f"{STUDY_3B_TAG_PREFIX}_{rlim_tag(r)}"


def run_id_for(mode: str, seed: int, tag: str = "") -> str:
    return f"{mode}__seed{seed}" if not tag else f"{mode}__{tag}__seed{seed}"


def parse_run_id(run_id: str):
    """'L1_RL_CBF__rlim1p20__seed0' -> ('L1_RL_CBF', 'rlim1p20', 0)."""
    parts = run_id.split("__")
    if len(parts) == 2:
        mode, seed_s = parts; tag = ""
    elif len(parts) == 3:
        mode, tag, seed_s = parts
    else:
        raise ValueError(f"unrecognised run id {run_id!r}")
    return mode, tag, int(seed_s.replace("seed", ""))


def pcfg_for_run(pcfg: "ProjectConfig", mode: str, tag: str = "") -> "ProjectConfig":
    """The ONE place a run tag is turned into a configuration.

    Every consumer (training plan, sweep, Study 2A/2B evaluation, OOD, state
    analysis) goes through this, so a run is always evaluated under exactly
    the configuration it was trained with. An unknown tag raises instead of
    silently falling back to the baseline bound -- which is what the v5.4.1
    OOD cell would have done for any tag it did not recognise.
    """
    if not tag:
        return pcfg
    # v7.1: "sq" / "sq_<tag>" = trained in square crossing, plus the rest of the tag.
    if tag == STUDY_3B_TAG_PREFIX or tag.startswith(STUDY_3B_TAG_PREFIX + "_"):
        rest = tag[len(STUDY_3B_TAG_PREFIX) + 1:]
        if rest.startswith(STUDY_3B_TAG_PREFIX):
            raise ValueError(f"unknown run tag {tag!r} for {mode}")
        base = replace(pcfg, env=replace(pcfg.env, scenario=STUDY_3B_SCENARIO))
        return pcfg_for_run(base, mode, rest)
    if tag.startswith("rlim"):
        r = float(tag[len("rlim"):].replace("p", "."))
        return replace(pcfg, rl=replace(pcfg.rl, residual_limit=r, residual_limit_axes=None))
    if tag in STUDY_2A_VARIANTS:
        assert mode in RESIDUAL_MODES, f"{tag} is a residual-bound variant; {mode} has no residual"
        return replace(pcfg, rl=replace(pcfg.rl, residual_limit_axes=tuple(STUDY_2A_VARIANTS[tag])))
    raise ValueError(f"unknown run tag {tag!r} for {mode}")


# --------------------------------------------------------------------------- #
#  Training plan (v5.5) -- one definition, used by the runtime estimate and the
#  training cell alike
# --------------------------------------------------------------------------- #
BASE_TRAIN_MODES = ("L2", "L1_RL", "L1_RL_CBF", "L2_CBF")
SWEEP_LIMITS = (0.75, 1.0, 1.2)    # residual_limit sweep; the baseline is RLConfig.residual_limit (0.5).
                                   # v7 adds 0.75 to locate where the goal nominal stops failing.


def build_train_plan(pcfg: "ProjectConfig", include_2a: bool = True, include_2b: bool = True,
                     include_3b: bool = True):
    """Every (mode, seed, tag) the study needs, in training order.

    Runs already finished on disk are skipped by train_one, so the plan can
    always be the full study: re-running only trains what is missing.
    """
    seeds = pcfg.training.train_seeds
    plan = [(m, s, "") for m in BASE_TRAIN_MODES for s in seeds]
    plan += [("L1_RL_CBF", s, rlim_tag(r)) for r in SWEEP_LIMITS for s in seeds]
    if include_2a:
        plan += [("L1_RL_CBF", s, tag) for tag in STUDY_2A_VARIANTS for s in seeds]
    if include_2b:
        plan += [("O1_RL_CBF", s, "" if abs(r - pcfg.rl.residual_limit) < 1e-12 else rlim_tag(r))
                 for r in STUDY_2B_LIMITS for s in seeds]
    if include_3b:   # v7.1
        plan += [(m, s, study3b_tag(r, pcfg.rl.residual_limit))
                 for m in STUDY_3B_MODES for r in STUDY_3B_LIMITS for s in seeds]
    return plan


def run_status(out_root: str, mode: str, seed: int, tag: str = "") -> str:
    """'finished' | 'unfinished' (model and/or checkpoints, not done) | 'missing'."""
    run_dir = os.path.join(out_root, "runs", run_id_for(mode, seed, tag))
    meta_path = os.path.join(run_dir, "meta.json")
    if os.path.exists(os.path.join(run_dir, "model.zip")) and os.path.exists(meta_path):
        with open(meta_path) as f:
            return "finished" if json.load(f).get("finished", True) else "unfinished"
    ck = os.path.join(run_dir, "checkpoints")
    if os.path.isdir(ck) and any(n.startswith("ckpt_") and n.endswith(".zip") for n in os.listdir(ck)):
        return "unfinished"
    return "missing"
