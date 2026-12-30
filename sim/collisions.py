"""Which snakes' heads are touching another snake, and whose?"""

import numpy as np
from numba import njit

from sim.grid import build_grid, cell_along
from sim.size import radius


@njit
def collect_points(state):
    """Every living snake's body points and head. Returns xy (M, 2) and owner (M,)."""
    total = 0
    for i in range(len(state.alive)):
        if state.alive[i]:
            total += state.n_points[i] + 1
    xy = np.empty((total, 2))
    owner = np.empty(total, dtype=np.int64)

    n_slots = state.body.shape[1]
    m = 0
    for i in range(len(state.alive)):
        if not state.alive[i]:
            continue
        xy[m], owner[m] = state.head[i], i
        m += 1
        for age in range(state.n_points[i]):
            xy[m], owner[m] = state.body[i, (state.newest[i] - age) % n_slots], i
            m += 1
    return xy, owner


@njit
def touches_other(grid, i, x, y, own_radius, radii, max_radius):
    """The snake that a head at (x, y) is touching, ignoring snake i itself, or -1."""
    reach = own_radius + max_radius  # nothing further away than this can touch
    first_column = cell_along(x - reach, grid.half_width, grid.cell_size, grid.n_side)
    last_column = cell_along(x + reach, grid.half_width, grid.cell_size, grid.n_side)
    first_row = cell_along(y - reach, grid.half_width, grid.cell_size, grid.n_side)
    last_row = cell_along(y + reach, grid.half_width, grid.cell_size, grid.n_side)

    for row in range(first_row, last_row + 1):
        for column in range(first_column, last_column + 1):
            cell = row * grid.n_side + column
            for m in range(grid.start[cell], grid.start[cell + 1]):
                j = grid.owner[m]
                if j == i:
                    continue  # touching yourself is harmless
                dx, dy = grid.xy[m, 0] - x, grid.xy[m, 1] - y
                touching = own_radius + radii[j]
                if dx * dx + dy * dy <= touching * touching:
                    return j
    return -1


@njit
def find_collisions(state, cfg):
    """(N,) the snake each head has hit, or -1. Everyone is judged from the same positions, so if two heads meet,
    both snakes die, and the order of the snakes makes no difference."""
    n = len(state.alive)
    hit = np.full(n, -1, dtype=np.int64)
    radii = np.zeros(n)
    for i in range(n):
        if state.alive[i]:
            radii[i] = radius(cfg, state.length[i])

    xy, owner = collect_points(state)
    grid = build_grid(xy, owner, cfg.arena_radius, cfg.cell_size)
    for i in range(n):
        if state.alive[i]:
            x, y = state.head[i]
            hit[i] = touches_other(grid, i, x, y, radii[i], radii, radii.max())
    return hit
