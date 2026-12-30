"""Every physics constant, in one place.

Units: distance in "units", time in seconds, angles in radians.
GUESS marks a value chosen to feel right, not measured from Slither.io.
CLIENT marks a value read from the real game's browser code (game1107249518.js,
December 2026). The server can override the speed and turning values when you
connect, so these are the code's defaults. The code counts time in 8 ms frames,
which is 125 per second, and measures length in segments of 42 units.
VIDEO marks a value measured from one recorded game (see README.md).

It is a NamedTuple because Numba can read NamedTuples directly.
To change a value:  Config(arena_radius=500.0)  or  cfg._replace(arena_radius=500.0)
"""

from typing import NamedTuple


class Config(NamedTuple):
    ticks_per_second: int = 20      # one action per tick

    # Arena
    arena_radius: float = 2000.0    # GUESS (the real arena is far bigger)
    spawn_margin: float = 300.0     # GUESS: snakes spawn at least this far from the edge
    spawn_clearance: float = 150.0  # GUESS: and about this far from other snakes
    spawn_tries: int = 20           # random places to try before giving up on clearance

    # Movement
    base_speed: float = 181.0       # VIDEO, units per second (the server overrides CLIENT's 148)
    speed_per_scale: float = 12.5   # GUESS: thicker snakes are slightly faster
    boost_speed: float = 430.0      # VIDEO, units per second at any size
    boost_cost: float = 17.0        # VIDEO, rough: length lost per second of boosting
    base_turn_rate: float = 0.033 * 125      # CLIENT: 4.1 radians per second for a new snake

    # Length and thickness
    start_length: float = 84.0      # VIDEO: two segments
    max_length: float = 25_000.0    # limit of the fixed-size body arrays, not a game rule
    base_radius: float = 14.5       # CLIENT: half the drawn thickness of a new snake
    growth_per_scale: float = 106 * 42.0  # CLIENT: extra length that adds one base_radius
    max_scale: float = 6.0          # CLIENT: thickest snake is this many times base_radius
    min_turn_fraction: float = 0.13  # CLIENT: limits how slowly a thick snake turns

    # Body storage
    point_spacing: float = 10.0     # distance along the path between stored body points

    # Food
    n_food: int = 800               # GUESS: ordinary food items kept in the arena
    food_value: float = 2.8         # VIDEO: length per ordinary item, 1 point of game score
    food_radius: float = 5.0        # GUESS
    food_margin: float = 40.0       # GUESS: food appears at least this far from the edge
    death_food_fraction: float = 1.0  # VIDEO, rough: share of a dead snake's length that becomes food
    dropped_food_value: float = 28.0  # VIDEO, rough: length per item dropped by a dead snake
    n_dropped_food: int = 5000      # room for food from dead snakes; the oldest goes first

    # Collision grid: affects speed, never results
    cell_size: float = 60.0
