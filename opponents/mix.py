"""Builds a list of opponents: scripted snakes first, then hunters, then random ones."""

from opponents.hunter_snake import HunterSnake
from opponents.random_snake import RandomSnake
from opponents.scripted_snake import ScriptedSnake


def make_opponents(n, seed, random_fraction=0.25, hunter_fraction=0.25):
    n_random = round(random_fraction * n)
    n_hunters = round(hunter_fraction * n)
    scripted = [ScriptedSnake() for _ in range(n - n_random - n_hunters)]
    hunters = [HunterSnake() for _ in range(n_hunters)]
    return scripted + hunters + [RandomSnake(seed=(seed, i)) for i in range(n_random)]
