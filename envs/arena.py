"""The multi-agent environment: N snakes acting at once, each living its own episodes."""

import numpy as np

from envs.observations import FeatureVector
from envs.rewards import length_change
from sim.config import Config
from sim.world import World


class Arena:
    """Each snake's episode ends when it dies (terminated) or has lived `max_ticks`
    (truncated). It then starts a new life straight away, while the others carry on.
    A truncated snake is taken out of the arena without dropping any food.

    When snake i's episode ends on a step:
        obs[i]                     first observation of its NEW life
        rewards[i], terminated[i], truncated[i]    belong to the OLD life
        info["final_obs"][i]       last observation of the OLD life
    Rows of final_obs for snakes that carried on are NaN, so misusing them shows up.

    If only snakes 0 to k - 1 need observations, n_observed=k saves a lot of time. The
    other snakes' rows are then NaN too.
    """

    def __init__(self, n_snakes=20, cfg=Config(), features=None, reward=length_change,
                 max_ticks=2400, n_observed=None):
        self.world = World(cfg, n_snakes)
        self.features = features or FeatureVector()
        self.reward = reward
        self.max_ticks = max_ticks
        self.n_snakes = n_snakes
        self.n_observed = n_observed

    def reset(self, seed=None):
        """Start again with everyone new. With no seed, the next arena follows on from
        the current one's random generator."""
        if seed is None:
            seed = int(self.world.rng.integers(2**62))
        self.world.reset(seed)
        self.age = np.zeros(self.n_snakes, dtype=np.int64)  # ticks lived in this episode
        return self._observe(), {}

    def step(self, actions):
        state = self.world.state
        previous_length = state.length.copy()
        self.world.step(actions)
        self.age += 1

        rewards = self.reward(previous_length, self.world)
        terminated = ~state.alive
        truncated = state.alive & (self.age >= self.max_ticks)
        obs = self._observe()
        info = {}
        ended = terminated | truncated
        if ended.any():
            info = self._describe_endings(obs, ended)
            self._start_new_lives(ended)
            obs = self._observe()
        return obs, rewards, terminated, truncated, info

    def _observe(self):
        return self.features.observe(self.world, self.n_observed)

    def _describe_endings(self, obs, ended):
        final_obs = np.full_like(obs, np.nan)
        final_obs[ended] = obs[ended]
        return {
            "final_obs": final_obs,
            "final_length": np.where(ended, self.world.state.length, np.nan),
            "episode_ticks": np.where(ended, self.age, 0),
        }

    def _start_new_lives(self, ended):
        self.world.state.alive[ended] = False
        self.world.respawn_dead()
        self.age[ended] = 0

    def restart_snake(self, i):
        """Abandon snake i's life and give it a new one."""
        self._start_new_lives(np.arange(self.n_snakes) == i)
        return self._observe()
