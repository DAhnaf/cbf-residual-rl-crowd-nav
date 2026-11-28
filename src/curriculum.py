"""
Difficulty curriculum for training.

Because the base env's observation is now padded to a fixed `max_humans`
slot count (see crowd_env2.EnvConfig.max_humans), a single policy can be
trained across a MIX of difficulty levels within one vectorised rollout --
each parallel env independently samples its difficulty at every reset().

Stage schedule, applied by picking `allowed` per stage:
    Stage 1:  ["easy"]
    Stage 2:  ["easy", "medium"]
    Stage 3:  ["easy", "medium", "hard"]

`weights=None` means uniform sampling over `allowed`.
"""
import gymnasium as gym
import numpy as np

from crowd_env2 import DIFFICULTY_PRESETS


class DifficultyScheduleWrapper(gym.Wrapper):
    def __init__(self, env, allowed=("easy", "medium", "hard"), weights=None, seed=None):
        super().__init__(env)
        self.allowed = list(allowed)
        self.weights = None if weights is None else np.asarray(weights, dtype=float) / np.sum(weights)
        self._rng = np.random.default_rng(seed)
        self.last_difficulty = None

    def set_allowed(self, allowed, weights=None):
        """Called between curriculum stages to widen the difficulty pool."""
        self.allowed = list(allowed)
        self.weights = None if weights is None else np.asarray(weights, dtype=float) / np.sum(weights)

    def reset(self, **kwargs):
        diff = self._rng.choice(self.allowed, p=self.weights)
        self.last_difficulty = str(diff)
        e = self.env.unwrapped
        for k, v in DIFFICULTY_PRESETS[str(diff)].items():
            setattr(e.cfg, k, v)
        obs, info = self.env.reset(**kwargs)
        info["difficulty"] = self.last_difficulty
        return obs, info

    def step(self, action):
        """Tag the end-of-episode metrics with the difficulty that was sampled
        for THIS episode.

        Without this, every training-progress curve is an average over whatever
        difficulty mix the curriculum happened to be sampling at that moment, so
        each curriculum stage transition shows up as an apparent performance
        collapse even when the policy is improving monotonically within every
        individual difficulty level. Recording the label here, at the only place
        that knows it, makes per-difficulty learning curves possible downstream
        at essentially zero cost.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        if (terminated or truncated) and isinstance(info.get("episode_metrics"), dict):
            info["episode_metrics"]["difficulty"] = self.last_difficulty
        return obs, reward, terminated, truncated, info
