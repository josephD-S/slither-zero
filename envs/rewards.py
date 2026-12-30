"""Rewards. Swap in any function of (previous_length, world) that returns (N,) rewards.

`previous_length` is every snake's length before the tick. `world` is after the tick,
before anyone respawns, so world.state.alive shows who has just died.
"""


def length_change(previous_length, world):
    """Adds up to final length minus starting length over one life."""
    return world.state.length - previous_length
