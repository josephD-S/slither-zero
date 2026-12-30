"""The arrays that describe the game at one instant."""

from typing import NamedTuple

import numpy as np


class State(NamedTuple):
    """N snakes, P body slots per snake, F food slots.

    Body points are a ring buffer, stored at a fixed spacing along the head's path:
        newest slot:         newest[i]
        k points older:      (newest[i] - k) % P      for 0 <= k < n_points[i]
    The head moves continuously, so it sits `since_point` ahead of the newest point.
    """

    head: np.ndarray         # (N, 2) position
    heading: np.ndarray      # (N,)   angle, anticlockwise from the +x axis
    length: np.ndarray       # (N,)
    alive: np.ndarray        # (N,)   bool
    boosting: np.ndarray     # (N,)   bool, whether it boosted on the last tick
    killer: np.ndarray       # (N,)   which snake it died against, or -1 (edge, or alive)
    body: np.ndarray         # (N, P, 2)
    newest: np.ndarray       # (N,)   absolute slot of the newest point
    n_points: np.ndarray     # (N,)   how many slots are in use
    since_point: np.ndarray  # (N,)   distance travelled since the newest point
    food_pos: np.ndarray     # (F, 2)
    food_value: np.ndarray   # (F,)   0 means the slot is empty
    next_drop: np.ndarray    # (1,)   where the next piece from a dead snake goes

    # Food slots 0 .. n_food-1 are ordinary food. The rest hold food from dead snakes,
    # and next_drop counts from the first of those (so its slot is n_food + next_drop).


def empty_state(cfg, n_snakes):
    n_food_slots = cfg.n_food + cfg.n_dropped_food
    n_slots = int(cfg.max_length / cfg.point_spacing) + 1
    return State(
        head=np.zeros((n_snakes, 2)),
        heading=np.zeros(n_snakes),
        length=np.zeros(n_snakes),
        alive=np.zeros(n_snakes, dtype=np.bool_),
        boosting=np.zeros(n_snakes, dtype=np.bool_),
        killer=np.full(n_snakes, -1, dtype=np.int64),
        body=np.zeros((n_snakes, n_slots, 2)),
        newest=np.zeros(n_snakes, dtype=np.int64),
        n_points=np.zeros(n_snakes, dtype=np.int64),
        since_point=np.zeros(n_snakes),
        food_pos=np.zeros((n_food_slots, 2)),
        food_value=np.zeros(n_food_slots),
        next_drop=np.zeros(1, dtype=np.int64),
    )


def body_points(state, i):
    """Snake i's body points, newest (nearest the head) first. Shape (n_points, 2)."""
    ages = np.arange(state.n_points[i])
    slots = (state.newest[i] - ages) % state.body.shape[1]
    return state.body[i, slots]
