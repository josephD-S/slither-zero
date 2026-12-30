"""A snake that picks a random action and holds it for a few ticks.

A controller is any object with  act(world, i) -> action  for snake i.
"""

import numpy as np


class RandomSnake:
    name = "random"

    def __init__(self, seed=0, max_hold=15):
        self.rng = np.random.default_rng(seed)
        self.max_hold = max_hold
        self.action = 1
        self.ticks_left = 0

    def act(self, world, i):
        if self.ticks_left == 0:
            self.action = int(self.rng.integers(3))
            self.ticks_left = int(self.rng.integers(1, self.max_hold + 1))
        self.ticks_left -= 1
        return self.action
