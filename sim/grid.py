"""A spatial grid, so a head is only checked against body points near it.

The arena's bounding square is cut into square cells. Points are sorted by cell, so
the points in cell c are   xy[start[c] : start[c + 1]]   (absolute indices into xy).
"""

import math
from typing import NamedTuple

import numpy as np
from numba import njit


class Grid(NamedTuple):
    half_width: float   # the grid covers -half_width to +half_width in x and y
    cell_size: float
    n_side: int         # cells along one side
    start: np.ndarray   # (n_side * n_side + 1,)
    xy: np.ndarray      # (M, 2) points, sorted by cell
    owner: np.ndarray   # (M,) which snake each point belongs to


@njit
def cell_along(value, half_width, cell_size, n_side):
    """Column (from x) or row (from y). Anything outside goes in the nearest edge cell."""
    return min(max(int((value + half_width) // cell_size), 0), n_side - 1)


@njit
def build_grid(xy, owner, half_width, cell_size):
    n_side = int(math.ceil(2 * half_width / cell_size))
    cells = np.empty(len(xy), dtype=np.int64)
    start = np.zeros(n_side * n_side + 1, dtype=np.int64)

    # Count the points in each cell, then add up to find where each cell starts.
    for m in range(len(xy)):
        column = cell_along(xy[m, 0], half_width, cell_size, n_side)
        row = cell_along(xy[m, 1], half_width, cell_size, n_side)
        cells[m] = row * n_side + column
        start[cells[m] + 1] += 1
    start = np.cumsum(start)

    sorted_xy = np.empty_like(xy)
    sorted_owner = np.empty_like(owner)
    next_free = start.copy()
    for m in range(len(xy)):
        slot = next_free[cells[m]]
        sorted_xy[slot] = xy[m]
        sorted_owner[slot] = owner[m]
        next_free[cells[m]] += 1
    return Grid(half_width, cell_size, n_side, start, sorted_xy, sorted_owner)
