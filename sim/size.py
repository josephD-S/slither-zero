"""How a snake's length sets its thickness, turn rate and speed."""

from numba import njit


@njit
def scale(cfg, length):
    """Thickness relative to a new snake: 1 at the start, rising linearly to max_scale."""
    grown = max(0.0, length - cfg.start_length)
    return min(cfg.max_scale, 1.0 + grown / cfg.growth_per_scale)


@njit
def radius(cfg, length):
    return cfg.base_radius * scale(cfg, length)


@njit
def turn_rate(cfg, length):
    """Radians per second. Thicker snakes turn more slowly."""
    thinness = (cfg.max_scale + 1.0 - scale(cfg, length)) / cfg.max_scale  # 1 when new
    fraction = cfg.min_turn_fraction + (1.0 - cfg.min_turn_fraction) * thinness**2
    return cfg.base_turn_rate * fraction


@njit
def speed(cfg, length, boosting):
    """Units per second."""
    if boosting:
        return cfg.boost_speed
    return cfg.base_speed + cfg.speed_per_scale * (scale(cfg, length) - 1.0)
