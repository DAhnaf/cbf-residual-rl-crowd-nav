"""
Training / evaluation / statistics / ONNX utilities for the residual-RL +
CBF crowd-navigation project. Kept in a module, not notebook globals, so
every object is importable by SubprocVecEnv worker processes under any
multiprocessing start method. Architectures that carry a learned policy
(L2, L1_RL, L1_RL_CBF, L2_CBF, and O1_RL_CBF from Study 2B) require
training; L1, L1_CBF, O1 and O1_CBF are deterministic.
"""
import os, json, time, random, math, glob, re
from collections import deque

import numpy as np
import pandas as pd
import gymnasium as gym

import torch as th
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize

from crowd_env2 import CrowdNavCBFEnv, EnvConfig, DIFFICULTY_PRESETS
from curriculum import DifficultyScheduleWrapper
from control import (ArchitectureWrapper, ArchConfig, compute_control, MODES,
                      USES_RL, USES_RESIDUAL_FUSION, NOMINAL_KIND)
from config import REQUIRES_TRAINING
from cbf import summarise_cbf_log, CBF_EPISODE_KEYS

METRIC_KEYS = [
    "success", "collision", "timeout", "safety_violation", "safety_violation_rate",
    "min_clearance", "deadlock", "nav_time", "path_length", "path_length_ratio",
    "mean_sq_accel", "mean_sq_jerk",
    "cbf_intervention_rate", "cbf_intervention_episode", "cbf_intervention_magnitude_mean",
    "cbf_intervention_magnitude_max", "cbf_solve_time_mean", "cbf_slack_rate",
    "cbf_infeasible_rate", "mean_residual_magnitude", "mean_residual_ratio", "mean_shaping_penalty",
    # v5.5: the intervention rate split by cause (see cbf.CBFResult.intervention_kind)
    "cbf_safety_intervention_rate", "cbf_speed_trim_rate", "cbf_safety_magnitude_mean",
]


# --------------------------------------------------------------------------- #
#  Reproducibility
# --------------------------------------------------------------------------- #
def set_global_seeds(seed: int, deterministic_torch: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)
    if deterministic_torch:
        th.backends.cudnn.deterministic = True
        th.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# --------------------------------------------------------------------------- #
#  Callbacks
# --------------------------------------------------------------------------- #
class EpisodeMetricsCallback(BaseCallback):
    """Harvest the per-episode metrics dict (base env's episode_metrics,
    merged with any CBF/residual diagnostics the ArchitectureWrapper added)
    from every parallel env."""

    def __init__(self, csv_path: str, window: int = 200, verbose: int = 0):
        super().__init__(verbose)
        self.csv_path = csv_path
        self.rows = []
        self._buf = deque(maxlen=window)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            m = info.get("episode_metrics")
            if m is not None:
                self.rows.append({"timesteps": int(self.num_timesteps), **m})
                self._buf.append(m)
        return True

    def _on_rollout_end(self) -> None:
        if not self._buf:
            return
        for k in METRIC_KEYS:
            vals = [b[k] for b in self._buf if k in b and np.isfinite(b[k])]
            if vals:
                self.logger.record(f"crowdnav/{k}", float(np.mean(vals)))

        # Per-difficulty breakdown. The pooled means above are confounded by the
        # curriculum: the difficulty mix changes underneath them at every stage
        # boundary, so a pooled curve drops at each transition even when the
        # policy is improving within every level. These series are the ones to
        # read when judging whether training has converged.
        for diff in ("easy", "medium", "hard"):
            sub = [b for b in self._buf if b.get("difficulty") == diff]
            if not sub:
                continue
            self.logger.record(f"crowdnav_{diff}/n_episodes", float(len(sub)))
            for k in METRIC_KEYS:
                vals = [b[k] for b in sub if k in b and np.isfinite(b[k])]
                if vals:
                    self.logger.record(f"crowdnav_{diff}/{k}", float(np.mean(vals)))

    def _on_training_end(self) -> None:
        self.flush()

    def flush(self):
        if self.rows:
            os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
            pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)


class RuntimeBudgetCallback(BaseCallback):
    """Stops `model.learn()` early (gracefully -- the caller still saves a
    checkpoint immediately afterwards) once a wall-clock deadline passes.
    This is the in-run half of the runtime guard; the between-run half lives
    in the training-plan loop in the notebook."""

    def __init__(self, deadline_epoch: float, verbose: int = 0):
        super().__init__(verbose)
        self.deadline_epoch = deadline_epoch

    def _on_step(self) -> bool:
        return time.time() < self.deadline_epoch


class HeldOutEasyEvalCallback(BaseCallback):
    """Catastrophic-forgetting safeguard.

    The cumulative curriculum (train_one's `stage_allowed`) is *designed* to
    prevent forgetting by never dropping easy scenarios from the training
    mix -- but that's a design intention, not a guarantee: PPO's on-policy
    updates could still drift away from easy-scenario competence late in
    training if the harder stages dominate the gradient. Rather than assume
    the cumulative pool prevents this, this callback periodically freezes
    the CURRENT policy and runs a small, fixed, held-out set of EASY-only
    episodes (seeds disjoint from both training and the final test set),
    logging success/collision to `held_out_easy_eval.csv`. Figure 14b plots
    this directly -- if forgetting is happening, it shows up as a visible
    dip/decline in easy-holdout success over the course of training, instead
    of being silently assumed away.
    """

    def __init__(self, mode, arch, env_cfg, csv_path, eval_every_steps=25_000,
                 n_eval_episodes=30, eval_seed_base=5_000_000, verbose=0,
                 # 30, not 10: the mix score is what checkpoint selection
                 # maximises, and at 10 episodes its resolution was 0.1 --
                 # in the v5.1 run the three L1_RL_CBF seeds selected on
                 # scores of 0.1, 0.4 and 0.3, which is noise, not signal.
                 final_stage_weights=(0.2, 0.3, 0.5)):
        super().__init__(verbose)
        self.mode = mode
        self.arch = arch
        self.env_cfg = env_cfg
        self.csv_path = csv_path
        self.eval_every_steps = eval_every_steps
        self.eval_seeds = list(range(eval_seed_base, eval_seed_base + n_eval_episodes))
        # Episode budget per difficulty for the MIX measurement, allocated in
        # proportion to the curriculum's final-stage sampling weights so the
        # held-out score matches the distribution the policy is trained and
        # ultimately evaluated on. At least one episode per non-zero weight.
        self.mix_difficulties = ("easy", "medium", "hard")
        w = list(final_stage_weights) + [0.0] * (3 - len(final_stage_weights))
        self.mix_counts = [max(1, int(round(x * n_eval_episodes))) if x > 0 else 0
                           for x in w[:3]]
        self._last_eval_at = -eval_every_steps   # force an eval at/near step 0 as a baseline
        self.rows = []
        if os.path.exists(csv_path):   # preserve history across a checkpoint resume, don't overwrite it
            try:
                self.rows = pd.read_csv(csv_path).to_dict("records")
                if self.rows:
                    self._last_eval_at = int(self.rows[-1]["timesteps"])
            except Exception:
                self.rows = []

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_at >= self.eval_every_steps:
            self._last_eval_at = self.num_timesteps
            self._run_holdout_eval()
        return True

    def _eval_on(self, difficulty):
        """Run the held-out seed set at one difficulty and return (succ, coll)."""
        import dataclasses
        from crowd_env2 import CrowdNavCBFEnv, DIFFICULTY_PRESETS
        cfg = dataclasses.replace(self.env_cfg, difficulty=difficulty,
                                  **DIFFICULTY_PRESETS[difficulty])
        env = ArchitectureWrapper(CrowdNavCBFEnv(cfg), self.arch, deterministic=True)
        succ, coll = [], []
        for s in self.eval_seeds:
            obs, _ = env.reset(seed=s)
            while True:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(action)
                if term or trunc:
                    m = info["episode_metrics"]
                    succ.append(m["success"]); coll.append(m["collision"])
                    break
        return succ, coll

    def _run_holdout_eval(self):
        # Two separate held-out measurements, for two different jobs.
        #
        # EASY-only is the catastrophic-forgetting probe (figure 14b) and is
        # kept unchanged. It is NOT usable for checkpoint selection: in the
        # v5.0 run it sat at 0.9-1.0 from step 8 onward for every seed, so
        # selection-by-easy-holdout was choosing among saturated, statistically
        # indistinguishable scores. All three L1_RL_CBF seeds landed on ~1.0M
        # steps while hard-difficulty success was still climbing from 0.27 to
        # 0.44 between 900k and 1.5M -- roughly a third of training was thrown
        # away by a criterion with no discriminative power left in it.
        #
        # The MIX measurement evaluates on the curriculum's final difficulty
        # distribution, which is what the policy is ultimately scored on, and
        # is what select_best_checkpoint() now maximises.
        succ, coll = self._eval_on("easy")
        mix_succ, mix_coll = [], []
        for diff, w in zip(self.mix_difficulties, self.mix_counts):
            if w <= 0:
                continue
            seeds_backup = self.eval_seeds
            self.eval_seeds = seeds_backup[:w]
            s_, c_ = self._eval_on(diff)
            self.eval_seeds = seeds_backup
            mix_succ += s_
            mix_coll += c_

        row = {"timesteps": int(self.num_timesteps),
               "easy_holdout_success": float(np.mean(succ)) if succ else float("nan"),
               "easy_holdout_collision": float(np.mean(coll)) if coll else float("nan"),
               "holdout_success": float(np.mean(mix_succ)) if mix_succ else float("nan"),
               "holdout_collision": float(np.mean(mix_coll)) if mix_coll else float("nan")}
        self.rows.append(row)
        if self.logger is not None:
            self.logger.record("crowdnav/easy_holdout_success", row["easy_holdout_success"])
            self.logger.record("crowdnav/holdout_success", row["holdout_success"])
        self.flush()

    def flush(self):
        if self.rows:
            os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
            pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)

    def _on_training_end(self) -> None:
        self.flush()


# --------------------------------------------------------------------------- #
#  PPO hyperparameters -- identical for every architecture (RLConfig, config.py)
# --------------------------------------------------------------------------- #
def default_ppo_kwargs(rl_cfg, n_envs: int):
    return dict(
        policy="MlpPolicy",
        learning_rate=rl_cfg.learning_rate,
        n_steps=max(128, rl_cfg.n_steps_per_env),
        batch_size=rl_cfg.batch_size,
        n_epochs=rl_cfg.n_epochs,
        gamma=rl_cfg.gamma,
        gae_lambda=rl_cfg.gae_lambda,
        clip_range=rl_cfg.clip_range,
        ent_coef=rl_cfg.ent_coef,
        vf_coef=rl_cfg.vf_coef,
        max_grad_norm=rl_cfg.max_grad_norm,
        target_kl=None,
        policy_kwargs=dict(
            net_arch=dict(pi=list(rl_cfg.net_arch), vf=list(rl_cfg.net_arch)),
            activation_fn=nn.ReLU,
            log_std_init=-0.5,
            ortho_init=True,
        ),
    )


# --------------------------------------------------------------------------- #
#  Vec-env construction
# --------------------------------------------------------------------------- #
def _make_train_env_fn(mode, arch: ArchConfig, env_cfg: EnvConfig, curriculum_allowed, seed):
    def _f():
        base = CrowdNavCBFEnv(env_cfg)
        cur = DifficultyScheduleWrapper(base, allowed=curriculum_allowed, seed=seed)
        return ArchitectureWrapper(cur, arch, deterministic=False)
    return _f


def make_vec_train_env(mode, arch, env_cfg, n_envs, seed, monitor_dir, curriculum_allowed,
                        reward_gamma=0.99, vecnormalize_load_path=None):
    """Wraps the training vec-env in VecNormalize for REWARD normalization
    only (norm_obs=False, norm_reward=True). Deliberately scoped this way
    rather than also normalizing observations:
      - Our observations are already scaled to O(1) by construction
        (pos_scale/vel_scale in crowd_env2._observe()), so obs normalization
        would add limited value.
      - norm_obs=True would require saving/loading running obs statistics
        and replaying them EXACTLY at evaluation time, in evaluate_fixed(),
        in trace.py, in the ONNX export, and in the ROS2 deployment sketch --
        a running-mean/std normalizer silently baked into "what the policy
        expects as input" is exactly the kind of thing that invalidates a
        trained policy if it's reproduced even slightly wrong downstream.
      - Reward normalization, by contrast, only affects the TRAINING signal
        PPO's value function regresses against -- it has zero effect on the
        policy's observation interface, so nothing downstream of training
        needs to change at all. This directly targets the reward-scale
        mismatch (terminal +-5 vs. per-step shaping terms ~0.01-0.4) called
        out as a plausible contributor to training instability.
    """
    os.makedirs(monitor_dir, exist_ok=True)
    fns = [_make_train_env_fn(mode, arch, env_cfg, curriculum_allowed, seed + i) for i in range(n_envs)]
    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    vec = vec_cls(fns)
    from stable_baselines3.common.vec_env import VecMonitor
    vec = VecMonitor(vec, filename=os.path.join(monitor_dir, "monitor"))
    if vecnormalize_load_path is not None and os.path.exists(vecnormalize_load_path):
        vec = VecNormalize.load(vecnormalize_load_path, vec)
        vec.training = True
        print(f"    (resumed VecNormalize reward stats from {os.path.basename(vecnormalize_load_path)})")
    else:
        vec = VecNormalize(vec, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=reward_gamma)
    return vec


# --------------------------------------------------------------------------- #
#  Training -- with 3-stage difficulty curriculum, checkpointing, and resume
# --------------------------------------------------------------------------- #
def _latest_checkpoint(ckpt_dir):
    files = glob.glob(os.path.join(ckpt_dir, "ckpt_*_steps.zip"))
    if not files:
        return None, 0
    files.sort(key=_steps_of_checkpoint)
    return files[-1], _steps_of_checkpoint(files[-1])


def _matching_vecnormalize_checkpoint(ckpt_dir, steps):
    """SB3's CheckpointCallback(save_vecnormalize=True) saves reward-
    normalization stats alongside each model checkpoint as
    ckpt_vecnormalize_{steps}_steps.pkl. Best-effort lookup: since only
    reward is normalized (norm_obs=False), failing to find/load this file
    just means VecNormalize's running reward stats restart fresh on resume
    -- a brief transient, not a correctness bug -- so this never raises."""
    path = os.path.join(ckpt_dir, f"ckpt_vecnormalize_{steps}_steps.pkl")
    return path if os.path.exists(path) else None


def _steps_of_checkpoint(f):
    m = re.search(r"ckpt_(\d+)_steps\.zip$", f)
    return int(m.group(1)) if m else -1


def select_best_checkpoint(run_dir, ckpt_dir, checkpoint_every_steps, min_step=0):
    """Checkpoint selection by held-out performance: the final training step
    is not necessarily the best-performing policy -- this picks the
    checkpoint whose logged held-out MIXED-DIFFICULTY success
    (HeldOutEasyEvalCallback, held_out_easy_eval.csv, column
    `holdout_success`) is highest, and finds
    the nearest actual saved checkpoint file to that timestep (within one
    checkpoint interval -- if nothing that close was saved, no selection is
    made and the caller should keep the live final weights).

    `min_step` restricts candidates to timesteps >= min_step -- this matters
    because held-out EASY-only success typically peaks very early (stage 1
    of the curriculum is easy-only, so a policy can nail easy scenarios long
    before it has seen medium/hard at all). Without this floor, selection-
    by-easy-holdout systematically prefers checkpoints from BEFORE the
    curriculum has reached its later, harder stages -- an empirically
    confirmed failure mode (all three L1_RL_CBF seeds in one run selected
    checkpoints from stage 1/2, before hard-difficulty scenarios had even
    entered training, which measurably hurt hard-difficulty performance).
    The caller passes the start of the curriculum's FINAL stage as
    `min_step`, so only checkpoints that have actually been trained on the
    full difficulty mix are eligible at all.

    Pure file/CSV logic, deliberately factored out of train_one() so it's
    unit-testable without a running PPO/SB3 training loop.

    Returns (selected_step_or_None, selected_holdout_score_or_None,
    checkpoint_path_or_None). All None means "use the final live model".
    """
    holdout_csv = os.path.join(run_dir, "held_out_easy_eval.csv")
    if not os.path.exists(holdout_csv):
        return None, None, None
    hdf = pd.read_csv(holdout_csv)
    if not len(hdf):
        return None, None, None
    eligible = hdf[hdf["timesteps"] >= min_step]
    if not len(eligible):
        # training never reached min_step (e.g. an interrupted/short run) --
        # fall back to the full history rather than refusing to select at all
        eligible = hdf
    # Prefer the mixed-difficulty score; fall back to the easy-only column for
    # CSVs written by versions before 5.1.
    score_col = "holdout_success" if "holdout_success" in eligible.columns else "easy_holdout_success"
    scores = eligible[score_col]
    if scores.isna().all():
        score_col = "easy_holdout_success"
        scores = eligible[score_col]
    # Ties are common once a criterion saturates. Break them toward the LATEST
    # checkpoint rather than the earliest: among policies that score equally on
    # the held-out set, the more-trained one is the better bet, and the v5.0
    # run showed the opposite convention silently discarding ~500k steps of
    # still-improving hard-difficulty performance.
    best_mask = scores >= scores.max() - 1e-12
    best = eligible[best_mask].iloc[-1]
    best_step, best_score = int(best["timesteps"]), float(best[score_col])
    ckpts = glob.glob(os.path.join(ckpt_dir, "ckpt_*_steps.zip"))
    if not ckpts:
        return None, None, None
    nearest = min(ckpts, key=lambda f: abs(_steps_of_checkpoint(f) - best_step))
    if abs(_steps_of_checkpoint(nearest) - best_step) > checkpoint_every_steps:
        return None, None, None   # nothing saved close enough to the best point
    return _steps_of_checkpoint(nearest), best_score, nearest


def train_one(mode, seed, pcfg, out_root, deadline_epoch, device="auto", verbose=0,
              run_tag=None):
    """Train one (architecture, seed) run with a 3-stage difficulty curriculum
    a difficulty curriculum, SB3 checkpointing every `checkpoint_every_steps`,
    checkpoint-selection by held-out performance, and full resume-from-checkpoint
    support: re-running this function on a partially trained run picks up from
    the latest checkpoint rather than restarting, so no completed training is
    lost to a session boundary.
    """
    assert REQUIRES_TRAINING[mode], f"{mode} does not require training"
    # run_tag separates runs that share a mode but differ in a swept
    # hyper-parameter, so each lands in its own directory and resume-from-
    # checkpoint cannot silently pick up a checkpoint trained under a
    # different setting.
    run_id = f"{mode}__seed{seed}" if not run_tag else f"{mode}__{run_tag}__seed{seed}"
    run_dir = os.path.join(out_root, "runs", run_id)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    final_path = os.path.join(run_dir, "model.zip")
    meta_path = os.path.join(run_dir, "meta.json")

    if os.path.exists(final_path) and os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        # A run trained with a different step budget must never be silently
        # reused next to runs it is compared against (e.g. a QUICK_TEST model,
        # or one cut down by the runtime guard).
        if int(meta.get("total_timesteps", -1)) != int(pcfg.training.ppo_total_timesteps):
            raise RuntimeError(
                f"{run_id}: on-disk run was trained with total_timesteps="
                f"{meta.get('total_timesteps')}, but this plan uses "
                f"{pcfg.training.ppo_total_timesteps}. Delete {run_dir} or restore the budget.")
        if meta.get("finished", True):
            print(f"  [skip] {run_id} already fully trained ({meta.get('total_timesteps'):,} steps)")
            return meta
        # v5.5: a deadline-stopped run saves model.zip (so an interrupted session
        # still yields a usable policy), and through v5.4.1 that file alone made
        # every later session skip the run -- it could never finish. It now
        # resumes from its latest checkpoint instead.
        print(f"  [unfinished] {run_id}: stopped at {meta.get('completed_timesteps', 0):,}/"
              f"{meta.get('total_timesteps'):,} steps last session -- resuming from checkpoint")

    set_global_seeds(seed)
    arch = pcfg.arch_config(mode)
    env_cfg = pcfg.env
    n_envs = pcfg.training.n_envs
    total_timesteps = pcfg.training.ppo_total_timesteps

    stage_names = list(pcfg.training.train_difficulty)                 # e.g. ("easy","medium","hard")
    fracs = np.array(pcfg.training.curriculum_stage_fractions, dtype=float)
    fracs = fracs / fracs.sum()
    stage_allowed = [stage_names[: i + 1] for i in range(len(stage_names))]   # cumulative pool per stage
    cum_steps = np.cumsum(np.round(fracs * total_timesteps)).astype(int)
    cum_steps[-1] = total_timesteps

    monitor_dir = os.path.join(run_dir, "monitor")
    ppo_kwargs = default_ppo_kwargs(pcfg.rl, n_envs)

    ckpt, ckpt_steps = _latest_checkpoint(ckpt_dir)
    vecnorm_path = _matching_vecnormalize_checkpoint(ckpt_dir, ckpt_steps) if ckpt is not None else None
    vec = make_vec_train_env(mode, arch, env_cfg, n_envs, seed, monitor_dir, stage_allowed[0],
                              reward_gamma=pcfg.rl.gamma, vecnormalize_load_path=vecnorm_path)

    if ckpt is not None:
        model = PPO.load(ckpt, env=vec, device=device)
        completed = int(model.num_timesteps)
        print(f"  [resume] {run_id} from checkpoint at {completed:,}/{total_timesteps:,} steps")
    else:
        model = PPO(env=vec, seed=seed, device=device, verbose=verbose,
                    tensorboard_log=os.path.join(out_root, "tb"), **ppo_kwargs)
        completed = 0
        print(f"  [new] {run_id}")

    metrics_cb = EpisodeMetricsCallback(os.path.join(run_dir, "train_episodes.csv"))
    ckpt_cb = CheckpointCallback(save_freq=max(1, pcfg.training.checkpoint_every_steps // n_envs),
                                  save_path=ckpt_dir, name_prefix="ckpt", save_vecnormalize=True)
    budget_cb = RuntimeBudgetCallback(deadline_epoch)
    holdout_cb = HeldOutEasyEvalCallback(
        mode, arch, env_cfg, os.path.join(run_dir, "held_out_easy_eval.csv"),
        final_stage_weights=tuple(pcfg.training.curriculum_stage_weights[-1]),
        eval_every_steps=max(10_000, pcfg.training.checkpoint_every_steps // 2), n_eval_episodes=10)
    callbacks = CallbackList([metrics_cb, ckpt_cb, budget_cb, holdout_cb])

    t0 = time.time()
    for stage_idx, stage_end in enumerate(cum_steps):
        if completed >= stage_end:
            continue                              # this stage was already finished before the last interruption
        if time.time() >= deadline_epoch:
            print(f"  !! runtime budget reached mid-run ({run_id}); checkpoint saved, resume later.")
            break
        vec.env_method("set_allowed", stage_allowed[stage_idx], pcfg.training.curriculum_stage_weights[stage_idx])
        stage_target = int(stage_end - completed)
        model.learn(total_timesteps=stage_target, reset_num_timesteps=False,
                    callback=callbacks, tb_log_name=run_id, progress_bar=False)
        completed = int(model.num_timesteps)

    wall = time.time() - t0
    metrics_cb.flush()

    finished = completed >= total_timesteps
    selected_step, selected_holdout = completed, None   # default: the live final model
    # Persist the model whether or not the step budget was exhausted. Through
    # v5.4 saving was gated on `finished`, so a run stopped by the wall-clock
    # deadline wrote no model.zip at all and silently vanished from every
    # downstream table and figure -- all three L2 seeds were lost this way at
    # ~1,496,000 of 1,500,000 steps, i.e. 99.7% of training discarded for the
    # last 0.3%. A deadline-stopped policy is a slightly-undertrained policy,
    # not a useless one; whether to use it is a reporting decision, and
    # meta["finished"] records which it is.
    if True:
        # Checkpoint selection (item #5): the final-timestep model is not necessarily the best
        # one -- pick the checkpoint whose held-out EASY-only eval score is highest (see
        # HeldOutEasyEvalCallback above and select_best_checkpoint()'s docstring), and if that's
        # an earlier checkpoint still on disk, load ITS weights instead of the live final ones.
        sel_step, sel_score, sel_path = select_best_checkpoint(
            run_dir, ckpt_dir, pcfg.training.checkpoint_every_steps,
            min_step=int(cum_steps[-2]) if len(cum_steps) > 1 else 0)
        if sel_path is not None:
            best_model = PPO.load(sel_path, device=device)
            model.policy.load_state_dict(best_model.policy.state_dict())
            selected_step, selected_holdout = sel_step, sel_score
            print(f"  [checkpoint-select] {run_id}: using step {selected_step:,} "
                  f"(held-out mixed-difficulty success={sel_score:.2f}) instead of final step {completed:,}")
        model.save(os.path.join(run_dir, "model"))
        vecnorm_env = model.get_vec_normalize_env()
        if vecnorm_env is not None:
            vecnorm_env.save(os.path.join(run_dir, "vecnormalize_final.pkl"))
        # Purge intermediate checkpoints only for a run that completed its step
        # budget. For a deadline-stopped run they are the only record of the
        # training trajectory and the fallback if the saved model is suspect,
        # so they are kept.
        if finished:
            for f in glob.glob(os.path.join(ckpt_dir, "ckpt_*_steps.zip")):
                try: os.remove(f)
                except OSError: pass
            for f in glob.glob(os.path.join(ckpt_dir, "ckpt_vecnormalize_*_steps.pkl")):
                try: os.remove(f)
                except OSError: pass
        else:
            print(f"  [deadline] {run_id}: stopped at {completed:,}/{total_timesteps:,} steps "
                  f"({completed/total_timesteps:.1%}); model saved anyway, checkpoints retained. "
                  f"meta['finished']=False.")
    vec.close()

    meta = dict(run_id=run_id, mode=mode, seed=int(seed), total_timesteps=int(total_timesteps),
                completed_timesteps=int(completed), finished=bool(finished),
                selected_checkpoint_step=int(selected_step),
                selected_checkpoint_holdout_success=selected_holdout,
                checkpoint_selection_min_step=int(cum_steps[-2]) if len(cum_steps) > 1 else 0,
                n_envs=int(n_envs), wall_seconds=round(wall, 1),
                fps=round((completed) / max(wall, 1e-6), 1),
                curriculum_stages=stage_names, curriculum_cum_steps=cum_steps.tolist(),
                curriculum_stage_weights=list(pcfg.training.curriculum_stage_weights),
                # v5.5: the architecture settings the run was trained under. Through
                # v5.4.1 residual_limit was added to the returned dict AFTER meta.json
                # had been written, so the swept runs' own files never recorded it.
                run_tag=run_tag or "",
                residual_limit=float(arch.residual_limit),
                residual_limit_axes=(list(arch.residual_limit_axes)
                                     if arch.residual_limit_axes is not None else None),
                residual_bounds_back_fwd_lat=list(arch.residual_bounds()),
                nominal_kind=NOMINAL_KIND[mode],
                scenario=env_cfg.scenario,           # v7.1: the crowd layout trained in
                ppo_kwargs={k: (str(v) if k == "policy_kwargs" else v) for k, v in ppo_kwargs.items()})
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    if finished:
        print(f"  [done] {run_id}  {completed:,} steps  {wall/60:.1f} min  {meta['fps']:.0f} fps")
    return meta


# --------------------------------------------------------------------------- #
#  Deterministic evaluation on a FIXED, shared set of test scenarios
# --------------------------------------------------------------------------- #
class SeededEvalEnv(gym.Wrapper):
    """Replays a fixed list of scenario seeds, one per reset, cycling forever."""

    def __init__(self, env, seeds):
        super().__init__(env)
        self.seeds = [int(s) for s in seeds]
        self.i = 0

    def reset(self, **kwargs):
        s = self.seeds[self.i % len(self.seeds)]
        self.i += 1
        return self.env.reset(seed=s)


def _fixed_difficulty_cfg(env_cfg: EnvConfig, difficulty: str) -> EnvConfig:
    import dataclasses
    overrides = DIFFICULTY_PRESETS[difficulty]
    return dataclasses.replace(env_cfg, difficulty=difficulty, **overrides)


def evaluate_fixed(mode, pcfg, test_seeds, difficulty, model=None, n_workers=8, deterministic=True,
                    max_iters=200_000, env_overrides=None):
    """Evaluate ANY architecture in control.MODES on exactly `test_seeds`
    scenarios at a fixed difficulty. Same seeds are used across every
    (mode, difficulty) pair so comparisons are paired. `pcfg` must be the
    configuration the policy was trained under -- use config.pcfg_for_run()
    for tagged runs.

    env_overrides (v7): environment fields to change on top of the difficulty
    preset -- e.g. {"n_humans": 16} for the crowd-size sweep or
    {"scenario": "square_crossing"} for the scenario-transfer test. The config
    is then built with difficulty="ood", because a preset name would re-apply
    the preset in EnvConfig.__post_init__ and silently undo the override.
    """
    assert mode in MODES
    if env_overrides:
        import dataclasses as _dc
        env_cfg = _dc.replace(pcfg.env, difficulty="ood",
                              **{**DIFFICULTY_PRESETS[difficulty], **env_overrides})
        for _k, _v in env_overrides.items():
            assert getattr(env_cfg, _k) == _v, f"override {_k}={_v!r} did not reach the environment"
    else:
        env_cfg = _fixed_difficulty_cfg(pcfg.env, difficulty)
    arch = pcfg.arch_config(mode)
    test_seeds = list(test_seeds)

    if not REQUIRES_TRAINING[mode]:
        # Serial, policy-free rollout (no RL inference cost, so vectorisation
        # buys little; simplicity/correctness wins per spec priority order).
        records = []
        env = CrowdNavCBFEnv(env_cfg)
        for s in test_seeds:
            obs, _ = env.reset(seed=int(s))
            ep_return, cbf_log = 0.0, []
            while True:
                state = dict(robot_pos=env.robot_pos, robot_vel=env.robot_vel, robot_radius=env.robot_radius,
                             goal_pos=env.robot_goal, peds_pos=env.human_pos, peds_vel=env.human_vel,
                             peds_radius=env.human_radius)
                u_final, info = compute_control(mode, state, arch)
                obs, r, term, trunc, base_info = env.step(u_final)
                ep_return += r
                if info["used_cbf"]:
                    cbf_log.append(info["cbf"])
                if term or trunc:
                    m = dict(base_info["episode_metrics"])
                    m.update(summarise_cbf_log(cbf_log))
                    m["mean_residual_magnitude"] = 0.0
                    m["mean_residual_ratio"] = 0.0
                    m["mean_shaping_penalty"] = 0.0
                    m["scenario_seed"] = int(s)
                    m["ep_return"] = float(ep_return)
                    records.append(m)
                    break
        return pd.DataFrame(records)

    assert model is not None, f"{mode} requires a trained model"
    n_workers = max(1, min(n_workers, len(test_seeds)))
    chunks = [test_seeds[i::n_workers] for i in range(n_workers)]

    def _mk(ch):
        def _f():
            base = CrowdNavCBFEnv(env_cfg)
            wrapped = ArchitectureWrapper(base, arch, deterministic=deterministic)
            return SeededEvalEnv(wrapped, ch)
        return _f

    vec = DummyVecEnv([_mk(ch) for ch in chunks])
    obs = vec.reset()
    targets = [len(c) for c in chunks]
    done_counts = [0] * n_workers
    running_return = np.zeros(n_workers)
    records = []

    it = 0
    while any(done_counts[i] < targets[i] for i in range(n_workers)):
        actions, _ = model.predict(obs, deterministic=deterministic)
        obs, rewards, dones, infos = vec.step(actions)
        running_return += np.asarray(rewards, dtype=np.float64)
        for i, info in enumerate(infos):
            m = info.get("episode_metrics")
            if m is None:
                continue
            if done_counts[i] < targets[i]:
                rec = dict(m)
                rec["scenario_seed"] = chunks[i][done_counts[i]]
                rec["ep_return"] = float(running_return[i])
                records.append(rec)
                done_counts[i] += 1
            running_return[i] = 0.0
        it += 1
        if it > max_iters:
            break
    vec.close()
    return pd.DataFrame(records)


def evaluate_shield_ablation(pcfg, models_by_seed: dict, test_seeds, difficulty, n_workers=8):
    """CBF-on vs. CBF-off evaluation of an L1_RL_CBF-TRAINED policy: take each seed's already-trained residual policy and run it
    through BOTH the shielded fusion (mode="L1_RL_CBF": u_final = CBF(u_nom +
    delta_u), what it was trained under) and the unshielded fusion
    (mode="L1_RL": u_final = u_nom + delta_u, no filtering) -- same weights,
    same seeds, only the downstream filtering differs.

    This directly answers the open question of how much of L1_RL_CBF's
    performance is genuinely learned behaviour versus the CBF's own
    corrective action: if performance holds up with the shield removed, the
    residual learned something useful on its own; if it collapses back
    toward L1_RL's unshielded numbers, the CBF was doing the substantive
    work and the residual mainly learned to exploit having it there.

    `models_by_seed`: {seed: trained_model} -- pass TRAINED_MODELS.get("L1_RL_CBF", {}).
    Returns one DataFrame with a `shield` column ("on"/"off") added.
    """
    rows = []
    for seed, model in models_by_seed.items():
        for shield, mode in (("on", "L1_RL_CBF"), ("off", "L1_RL")):
            df = evaluate_fixed(mode, pcfg, test_seeds, difficulty, model=model, n_workers=n_workers)
            df["shield"] = shield
            df["train_seed"] = seed
            rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# --------------------------------------------------------------------------- #
#  Statistics
# --------------------------------------------------------------------------- #
def summarise_run(df: pd.DataFrame) -> dict:
    out = {}
    for k in METRIC_KEYS:
        if k not in df.columns:
            continue
        v = df[k].replace([np.inf, -np.inf], np.nan).dropna()
        out[k] = float(v.mean()) if len(v) else np.nan
    succ = df[df["success"] > 0.5]
    out["nav_time_succ"] = float(succ["nav_time"].mean()) if len(succ) else np.nan
    out["path_length_ratio_succ"] = float(succ["path_length_ratio"].mean()) if len(succ) else np.nan
    out["ep_return"] = float(df["ep_return"].mean()) if "ep_return" in df else np.nan
    out["n_episodes"] = int(len(df))
    return out


def aggregate_across_seeds(per_run: pd.DataFrame, metrics, group_cols=("mode",), alpha=0.05):
    """mean, sd and Student-t (1-alpha) CI half-width across training seeds."""
    from scipy import stats
    rows = []
    for key, g in per_run.groupby(list(group_cols)):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key)); row["n_seeds"] = len(g)
        for m in metrics:
            if m not in g.columns:
                continue
            v = g[m].replace([np.inf, -np.inf], np.nan).dropna().values
            n = len(v)
            mu = float(np.mean(v)) if n else np.nan
            sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
            hw = (stats.t.ppf(1 - alpha / 2, n - 1) * sd / math.sqrt(n)) if n > 1 else np.nan
            row[f"{m}_mean"] = mu; row[f"{m}_sd"] = sd; row[f"{m}_ci95"] = hw
        rows.append(row)
    return pd.DataFrame(rows).sort_values(list(group_cols)).reset_index(drop=True)


def paired_tests(per_episode: pd.DataFrame, reference: str, metrics, group_col="mode"):
    """Wilcoxon signed-rank test on per-scenario means, paired by scenario
    seed (identical seeds across every architecture), with Holm-Bonferroni
    correction applied downstream over the full metric x comparison family."""
    from scipy import stats
    ref = (per_episode[per_episode[group_col] == reference]
           .groupby("scenario_seed")[metrics].mean())
    rows = []
    for cfg, g in per_episode.groupby(group_col):
        if cfg == reference:
            continue
        cur = g.groupby("scenario_seed")[metrics].mean()
        idx = ref.index.intersection(cur.index)
        row = {group_col: cfg, "reference": reference, "n_paired": len(idx)}
        for m in metrics:
            a = ref.loc[idx, m].values
            b = cur.loc[idx, m].values
            d = b - a
            row[f"{m}_delta"] = float(np.mean(d)) if len(d) else np.nan
            if len(d) == 0 or np.allclose(d, 0):
                row[f"{m}_p"] = 1.0
            else:
                try:
                    row[f"{m}_p"] = float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
                except Exception:
                    row[f"{m}_p"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def holm_bonferroni(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (n - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def apply_holm_bonferroni_to_table(pt_df: pd.DataFrame, metrics):
    """Adds a `<metric>_p_holm` column for every metric, correcting across the
    FULL family of (comparison x metric) p-values in the table -- not per
    metric alone."""
    pcols = [f"{m}_p" for m in metrics if f"{m}_p" in pt_df.columns]
    all_p = pt_df[pcols].values.flatten()
    adj = holm_bonferroni(all_p).reshape(pt_df[pcols].shape)
    for j, c in enumerate(pcols):
        pt_df[c.replace("_p", "_p_holm")] = adj[:, j]
    return pt_df


# --------------------------------------------------------------------------- #
#  ONNX export -- pure RL exports u_final directly; residual modes export
#  ONLY delta_u (never the CBF).
# --------------------------------------------------------------------------- #
class OnnxDeterministicPolicy(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, observation: th.Tensor) -> th.Tensor:
        features = self.policy.extract_features(observation)
        if isinstance(features, tuple):
            features = features[0]
        latent_pi = self.policy.mlp_extractor.forward_actor(features)
        mean_actions = self.policy.action_net(latent_pi)
        return th.clamp(mean_actions, -1.0, 1.0)


def export_onnx(model, path, obs_dim, opset=17):
    """Exports the raw [-1,1]^2 policy output. For L2 this IS u_final/v_max;
    for L1_RL / L1_RL_CBF this is the raw action that must still be scaled by
    `residual_limit`, added to u_nom (computed by the deployment-side nominal
    controller), and -- for L1_RL_CBF -- passed through the CBF-QP. The CBF
    is intentionally NEVER part of this graph."""
    model.policy.set_training_mode(False)
    wrapper = OnnxDeterministicPolicy(model.policy).to("cpu").eval()
    dummy = th.zeros(1, obs_dim, dtype=th.float32)
    kw = dict(opset_version=opset, input_names=["obs"], output_names=["raw_action"],
              dynamic_axes={"obs": {0: "batch"}, "raw_action": {0: "batch"}})
    try:
        th.onnx.export(wrapper, dummy, path, dynamo=False, **kw)
    except TypeError:
        th.onnx.export(wrapper, dummy, path, **kw)
    except Exception:
        th.onnx.export(wrapper, dummy, path, dynamo=True, **kw)
    return path


def verify_onnx(model, onnx_path, obs_dim, n=512, tol=1e-4, seed=0):
    import onnxruntime as ort
    rng = np.random.default_rng(seed)
    obs = rng.normal(0, 0.6, size=(n, obs_dim)).astype(np.float32)
    sb3_act, _ = model.predict(obs, deterministic=True)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_act = sess.run(["raw_action"], {"obs": obs})[0]
    err = float(np.max(np.abs(sb3_act - onnx_act)))
    return err, bool(err < tol)


def crossvalidate_orca(n_trials=200, n_agents=6, tol=2e-4, seed=0):
    """Compares the bundled pure-Python ORCA
    against `python-rvo2` on random scenes, when available."""
    try:
        import rvo2
    except Exception:
        return None
    from orca import orca_velocity
    rng = np.random.default_rng(seed)
    dt, horizon, ndist, maxn = 0.25, 5.0, 10.0, 10
    worst, count = 0.0, 0
    for _ in range(n_trials):
        pos = rng.uniform(-5, 5, size=(n_agents, 2))
        vel = rng.uniform(-1, 1, size=(n_agents, 2))
        rad = rng.uniform(0.3, 0.5, size=n_agents)
        pref = rng.uniform(-1, 1, size=(n_agents, 2))
        sim = rvo2.PyRVOSimulator(dt, ndist, maxn, horizon, horizon, 0.3, 1.0)
        ids = []
        for i in range(n_agents):
            a = sim.addAgent(tuple(pos[i]), ndist, maxn, horizon, horizon,
                             float(rad[i]), 1.0, tuple(vel[i]))
            sim.setAgentPrefVelocity(a, tuple(pref[i]))
            ids.append(a)
        sim.doStep()
        for i in range(n_agents):
            ref = np.asarray(sim.getAgentVelocity(ids[i]))
            neigh = [(tuple(pos[j]), tuple(vel[j]), float(rad[j]))
                     for j in range(n_agents) if j != i]
            mine = np.asarray(orca_velocity(
                tuple(pos[i]), tuple(vel[i]), float(rad[i]), tuple(pref[i]), 1.0,
                neigh, time_horizon=horizon, time_step=dt,
                neighbour_dist=ndist, max_neighbours=maxn, responsibility=0.5))
            worst = max(worst, float(np.max(np.abs(ref - mine))))
            count += 1
    return worst, count
