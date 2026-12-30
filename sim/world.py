"""The simulator's front door: owns the state and the random generator."""

import numpy as np

from sim import physics
from sim.config import Config
from sim.state import empty_state


class World:
    def __init__(self, cfg=Config(), n_snakes=1, seed=0):
        self.cfg = cfg
        self.n_snakes = n_snakes
        self.reset(seed)

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.state = empty_state(self.cfg, self.n_snakes)
        self.tick = 0
        physics.respawn_dead(self.state, self.cfg, self.rng)  # nobody is alive yet
        physics.restock_food(self.state, self.cfg, self.rng)

    def step(self, actions):
        """Advance one tick. actions: (N,) of LEFT, STRAIGHT or RIGHT,
        each with BOOST added if the snake should boost.

        Snakes that die stay dead until respawn_dead() is called, so the caller
        can look at how a life ended before the next one overwrites it.
        """
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape != (self.n_snakes,) or actions.min() < 0 or actions.max() > 5:
            raise ValueError(f"need {self.n_snakes} actions in 0..5, got {actions}")
        physics.step(self.state, self.cfg, actions, self.rng)
        self.tick += 1

    def respawn_dead(self):
        physics.respawn_dead(self.state, self.cfg, self.rng)
