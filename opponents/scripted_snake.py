"""A snake that avoids nearby danger, and otherwise heads for the nearest food."""

import math
from typing import NamedTuple

from numba import njit

from sim.physics import LEFT, RIGHT, STRAIGHT
from sim.size import radius, speed, turn_rate


class Habits(NamedTuple):
    """How a scripted snake behaves. All GUESSES, to be tuned."""

    look_ahead: float = 120.0  # notices bodies whose surface is this close to its own
    look_angle: float = 1.8    # ignores bodies more than this far (radians) off its heading


@njit
def angle_to(state, i, x, y):
    """How far snake i must turn to face (x, y). Positive means left. In [-pi, pi]."""
    dx, dy = x - state.head[i, 0], y - state.head[i, 1]
    turn = math.atan2(dy, dx) - state.heading[i]
    return math.atan2(math.sin(turn), math.cos(turn))


@njit
def avoid_edge(state, cfg, i, habits):
    """Turn towards the centre if carrying straight on would soon reach the edge."""
    ahead = radius(cfg, state.length[i]) + habits.look_ahead
    x = state.head[i, 0] + ahead * math.cos(state.heading[i])
    y = state.head[i, 1] + ahead * math.sin(state.heading[i])
    if math.hypot(x, y) < cfg.arena_radius:
        return STRAIGHT
    return LEFT if angle_to(state, i, 0.0, 0.0) > 0 else RIGHT


@njit
def avoid_bodies(state, cfg, i, habits):
    """Turn away from the closest body point in front, or STRAIGHT if there is none."""
    x, y = state.head[i]
    own_radius = radius(cfg, state.length[i])
    n_slots = state.body.shape[1]
    closest = habits.look_ahead
    action = STRAIGHT
    for j in range(len(state.alive)):
        if j == i or not state.alive[j]:
            continue
        both_radii = own_radius + radius(cfg, state.length[j])
        for age in range(state.n_points[j]):
            px, py = state.body[j, (state.newest[j] - age) % n_slots]
            if abs(px - x) >= closest + both_radii or abs(py - y) >= closest + both_radii:
                continue  # too far away, without needing the slow hypot
            gap = math.hypot(px - x, py - y) - both_radii
            if gap >= closest:
                continue
            side = angle_to(state, i, px, py)
            if abs(side) < habits.look_angle:
                closest = gap
                action = RIGHT if side > 0 else LEFT
    return action


@njit
def steer_to(state, cfg, i, x, y):
    turn = angle_to(state, i, x, y)
    if abs(turn) < turn_rate(cfg, state.length[i]) / cfg.ticks_per_second / 2:
        return STRAIGHT  # turning would overshoot
    return LEFT if turn > 0 else RIGHT


@njit
def nearest_food(state, cfg, i, first_slot, within):
    """The slot of the nearest food that can be reached without circling it forever,
    or -1. Only looks at slots from first_slot on, and at food closer than `within`."""
    x, y = state.head[i]
    heading = state.heading[i]
    reach = radius(cfg, state.length[i]) + cfg.food_radius
    turn_radius = speed(cfg, state.length[i], False) / turn_rate(cfg, state.length[i])
    nearest, target = within, -1
    for f in range(first_slot, len(state.food_value)):
        if state.food_value[f] == 0.0:
            continue
        dx, dy = state.food_pos[f, 0] - x, state.food_pos[f, 1] - y
        if abs(dx) >= nearest or abs(dy) >= nearest:
            continue  # too far away, without needing the slow hypot
        distance = math.hypot(dx, dy)
        if distance >= nearest:
            continue
        # Turning as hard as possible traces a circle beside the head. Food too deep
        # inside that circle can't be reached by turning towards it.
        sideways = abs(-dx * math.sin(heading) + dy * math.cos(heading))
        forwards = dx * math.cos(heading) + dy * math.sin(heading)
        if math.hypot(forwards, sideways - turn_radius) >= turn_radius - reach:
            nearest, target = distance, f
    return target


@njit
def chase_food(state, cfg, i):
    f = nearest_food(state, cfg, i, 0, math.inf)
    if f == -1:
        return STRAIGHT
    return steer_to(state, cfg, i, state.food_pos[f, 0], state.food_pos[f, 1])


@njit
def choose(state, cfg, i, habits):
    """Staying alive comes first: the edge, then other snakes, then food."""
    action = avoid_edge(state, cfg, i, habits)
    if action == STRAIGHT:
        action = avoid_bodies(state, cfg, i, habits)
    if action == STRAIGHT:
        action = chase_food(state, cfg, i)
    return action


class ScriptedSnake:
    name = "scripted"

    def __init__(self, habits=Habits()):
        self.habits = habits

    def act(self, world, i):
        return choose(world.state, world.cfg, i, self.habits)
