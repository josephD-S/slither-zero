"""What a snake sees. Swap in any object with `names`, `size` and
`observe(world, n_observed)`.

Everything is measured from the snake's own head and heading, and only uses things
within `reach`, because the real game only tells you about what is nearby.
"""

import math

import numpy as np
from numba import njit

from sim.size import radius


@njit
def closeness(gap, reach):
    """1 when touching, falling to 0 at `reach` and beyond."""
    return min(1.0, max(0.0, 1.0 - gap / reach))


@njit
def wedge_of(angle, n_wedges):
    """Wedge 0 is centred straight ahead. Higher numbers go anticlockwise (left)."""
    width = 2.0 * math.pi / n_wedges
    return int(math.floor(angle / width + 0.5)) % n_wedges


@njit
def see_food(state, i, reach, amounts):
    """Fills `amounts` (one per wedge). Returns the nearest food's closeness and angle."""
    nearest, nearest_angle = reach, 0.0
    for f in range(len(state.food_value)):
        if state.food_value[f] == 0.0:
            continue
        dx = state.food_pos[f, 0] - state.head[i, 0]
        dy = state.food_pos[f, 1] - state.head[i, 1]
        if abs(dx) >= reach or abs(dy) >= reach:
            continue  # quick test first: hypot is slow, and most food is far away
        distance = math.hypot(dx, dy)
        if distance >= reach:
            continue
        angle = math.atan2(dy, dx) - state.heading[i]
        amounts[wedge_of(angle, len(amounts))] += state.food_value[f] * closeness(distance, reach)
        if distance < nearest:
            nearest, nearest_angle = distance, angle
    return closeness(nearest, reach), nearest_angle


@njit
def see_bodies(state, cfg, i, reach, closest):
    """Fills `closest` (one per wedge) with the closeness of the nearest other snake,
    measured between skins, so thick snakes count as closer."""
    n_slots = state.body.shape[1]
    own_radius = radius(cfg, state.length[i])
    for j in range(len(state.alive)):
        if j == i or not state.alive[j]:
            continue
        both_radii = own_radius + radius(cfg, state.length[j])
        for age in range(-1, state.n_points[j]):  # -1 stands for the head
            x, y = state.head[j] if age == -1 else state.body[j, (state.newest[j] - age) % n_slots]
            dx, dy = x - state.head[i, 0], y - state.head[i, 1]
            if abs(dx) >= reach + both_radii or abs(dy) >= reach + both_radii:
                continue  # too far away, without needing the slow hypot
            gap = math.hypot(dx, dy) - both_radii
            if gap < reach:
                w = wedge_of(math.atan2(dy, dx) - state.heading[i], len(closest))
                closest[w] = max(closest[w], closeness(gap, reach))


@njit
def fill_features(state, cfg, i, n_wedges, reach, amount_scale, out):
    """Writes snake i's features into `out`, in the order given by FeatureVector.names."""
    out[:] = 0.0
    food, bodies = out[7:7 + n_wedges], out[7 + n_wedges:]

    out[0] = 1.0
    out[1] = math.log(state.length[i] / cfg.start_length) / math.log(cfg.max_length / cfg.start_length)
    out[2] = 1.0 if state.boosting[i] else 0.0

    near, angle = see_food(state, i, reach, food)
    out[3], out[4] = near * math.cos(angle), near * math.sin(angle)
    for w in range(n_wedges):
        food[w] = food[w] / (food[w] + amount_scale)  # squash "any amount" into 0 to 1

    # The nearest bit of edge is straight outwards from the centre of the arena.
    x, y = state.head[i]
    gap = cfg.arena_radius - math.hypot(x, y) - radius(cfg, state.length[i])
    angle = math.atan2(y, x) - state.heading[i]
    out[5] = closeness(gap, reach) * math.cos(angle)
    out[6] = closeness(gap, reach) * math.sin(angle)

    see_bodies(state, cfg, i, reach, bodies)


@njit
def fill_first(n, state, cfg, n_wedges, reach, amount_scale, out):
    """Fills the rows of snakes 0 to n - 1."""
    for i in range(n):
        fill_features(state, cfg, i, n_wedges, reach, amount_scale, out[i])


class FeatureVector:
    """All features lie in [-1, 1].

    `amount_scale` is the amount of food (as length) that makes a food wedge read 0.5.
    """

    def __init__(self, n_wedges=8, reach=350.0, amount_scale=28.0):
        self.n_wedges = n_wedges
        self.reach = reach
        self.amount_scale = amount_scale
        degrees = [round(360 * w / n_wedges) for w in range(n_wedges)]
        self.names = (
            ["constant", "length", "boosting",
             "nearest food ahead", "nearest food left", "edge ahead", "edge left"]
            + [f"food amount at {d} deg left" for d in degrees]
            + [f"body closeness at {d} deg left" for d in degrees])
        self.size = len(self.names)

    def observe(self, world, n_observed=None):
        """(N, size) features, one row per snake. If only the first `n_observed` snakes
        need features, the other rows are NaN, which saves most of the work."""
        if n_observed is None:
            n_observed = world.n_snakes
        out = np.full((world.n_snakes, self.size), np.nan)
        fill_first(n_observed, world.state, world.cfg, self.n_wedges, self.reach, self.amount_scale, out)
        return out.astype(np.float32)
