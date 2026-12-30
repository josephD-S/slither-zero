"""A single-agent Gymnasium environment: you are snake 0, bots control the rest."""

import gymnasium as gym
import numpy as np

from envs.arena import Arena
from opponents.mix import make_opponents


class SlitherEnv(gym.Env):
    """reset(seed=...) builds a fresh arena. reset() with no seed only gives YOU a new
    life: the other snakes carry on from where they were.

    Actions: 0 left, 1 straight, 2 right, and 3, 4, 5 are the same with boost.
    """

    metadata = {"render_modes": []}

    def __init__(self, n_snakes=20, random_fraction=0.25, hunter_fraction=0.25, **arena_options):
        # The bots read the world directly, so only you need observations.
        self.arena = Arena(n_snakes, n_observed=1, **arena_options)
        self.fractions = (random_fraction, hunter_fraction)
        self.action_space = gym.spaces.Discrete(6)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (self.arena.features.size,), np.float32)
        self.opponents = None
        self.ended = False  # has your episode ended since the last reset?

    def get_observation_size(self):
        return self.observation_space.shape[0]

    def get_action_size(self):
        return self.action_space.n

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None or self.opponents is None:
            seed = int(self.np_random.integers(2**62))
            self.opponents = make_opponents(self.arena.n_snakes - 1, seed, *self.fractions)
            self.obs, _ = self.arena.reset(seed)
        elif not self.ended:
            self.obs = self.arena.restart_snake(0)
        self.ended = False  # if it had ended, the arena has already started a new life
        return self.obs[0].copy(), {}

    def step(self, action):
        if self.ended:
            raise RuntimeError("your episode has ended: call reset() first")
        others = [bot.act(self.arena.world, i) for i, bot in enumerate(self.opponents, start=1)]
        self.obs, rewards, terminated, truncated, info = self.arena.step([action] + others)
        self.ended = bool(terminated[0] or truncated[0])
        obs = info["final_obs"][0] if self.ended else self.obs[0]
        mine = {}
        if self.ended:
            mine = {"final_length": float(info["final_length"][0]),
                    "episode_ticks": int(info["episode_ticks"][0])}
        return obs.copy(), float(rewards[0]), bool(terminated[0]), bool(truncated[0]), mine
