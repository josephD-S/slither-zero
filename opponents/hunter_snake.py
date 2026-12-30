"""An aggressive snake: it cuts across in front of others so they crash into its body.

Its priorities, highest first:
    1. avoid the edge and nearby bodies, like a scripted snake
    2. eat food dropped by dead snakes nearby
    3. once long enough, race to a point just ahead of the nearest snake
    4. otherwise eat ordinary food
"""

import math
from typing import NamedTuple

from numba import njit

from opponents.scripted_snake import (
    Habits, angle_to, avoid_bodies, avoid_edge, chase_food, nearest_food, steer_to)
from sim.physics import BOOST, STRAIGHT
from sim.size import speed


class HunterHabits(NamedTuple):
    """How a hunter behaves. All GUESSES, to be tuned."""

    caution: Habits = Habits()     # as careful as a scripted snake; braver ones died too often
    hunting_length: float = 200.0  # eats ordinary food until it is this long
    hunt_range: float = 500.0      # only chases heads this close
    lead: float = 160.0            # aims this far ahead of where the victim will be
    scavenge_range: float = 300.0  # goes for dropped food this close
    boost_angle: float = 0.5       # only boosts when facing its aim to within this


@njit
def nearest_head(state, i, within):
    """The closest other living snake, or -1."""
    nearest, target = within, -1
    for j in range(len(state.alive)):
        if j == i or not state.alive[j]:
            continue
        distance = math.hypot(state.head[j, 0] - state.head[i, 0],
                              state.head[j, 1] - state.head[i, 1])
        if distance < nearest:
            nearest, target = distance, j
    return target


@njit
def aim_ahead(state, cfg, i, victim, lead):
    """A point in front of where the victim will be by the time we could boost there."""
    distance = math.hypot(state.head[victim, 0] - state.head[i, 0],
                          state.head[victim, 1] - state.head[i, 1])
    seconds = distance / cfg.boost_speed
    victim_speed = speed(cfg, state.length[victim], state.boosting[victim])
    ahead = victim_speed * seconds + lead
    return (state.head[victim, 0] + ahead * math.cos(state.heading[victim]),
            state.head[victim, 1] + ahead * math.sin(state.heading[victim]))


@njit
def choose(state, cfg, i, habits):
    action = avoid_edge(state, cfg, i, habits.caution)
    if action == STRAIGHT:
        action = avoid_bodies(state, cfg, i, habits.caution)
    if action != STRAIGHT:
        return action

    dropped = nearest_food(state, cfg, i, cfg.n_food, habits.scavenge_range)
    if dropped != -1:
        x, y = state.food_pos[dropped]
        return steer_to(state, cfg, i, x, y)

    victim = nearest_head(state, i, habits.hunt_range)
    if victim == -1 or state.length[i] < habits.hunting_length:
        return chase_food(state, cfg, i)

    x, y = aim_ahead(state, cfg, i, victim, habits.lead)
    action = steer_to(state, cfg, i, x, y)
    if abs(angle_to(state, i, x, y)) < habits.boost_angle:
        action += BOOST
    return action


class HunterSnake:
    name = "hunter"

    def __init__(self, habits=HunterHabits()):
        self.habits = habits

    def act(self, world, i):
        return choose(world.state, world.cfg, i, self.habits)
