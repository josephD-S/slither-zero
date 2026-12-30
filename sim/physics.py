"""The game rules, compiled with Numba.

Functions change `state` in place. `i` is always a snake index.
Randomness only comes from the `rng` argument, a NumPy Generator. We never call
np.random.* in here, because Numba keeps separate hidden state for those.
"""

import math

import numpy as np
from numba import njit

from sim.collisions import find_collisions
from sim.size import radius, speed, turn_rate

LEFT, STRAIGHT, RIGHT = 0, 1, 2
BOOST = 3  # add to any of the above, so LEFT + BOOST is 3 and RIGHT + BOOST is 5


# --- Movement ---

@njit
def turn(state, cfg, i, action):
    direction = STRAIGHT - action  # LEFT -> +1 (anticlockwise), RIGHT -> -1
    angle = state.heading[i] + direction * turn_rate(cfg, state.length[i]) / cfg.ticks_per_second
    state.heading[i] = math.atan2(math.sin(angle), math.cos(angle))  # wrap to [-pi, pi]


@njit
def pay_for_boost(state, cfg, i, wants_boost):
    """Boosting costs length, so a snake at its starting length can't boost."""
    state.boosting[i] = wants_boost and state.length[i] > cfg.start_length
    if state.boosting[i]:
        cost = cfg.boost_cost / cfg.ticks_per_second
        state.length[i] = max(state.length[i] - cost, cfg.start_length)


@njit
def add_point(state, i, x, y):
    n_slots = state.body.shape[1]
    state.newest[i] = (state.newest[i] + 1) % n_slots
    state.body[i, state.newest[i], 0] = x
    state.body[i, state.newest[i], 1] = y
    state.n_points[i] = min(state.n_points[i] + 1, n_slots)


@njit
def move(state, cfg, i):
    """Move the head forward one tick, laying body points along the way."""
    distance = speed(cfg, state.length[i], state.boosting[i]) / cfg.ticks_per_second
    dx, dy = math.cos(state.heading[i]), math.sin(state.heading[i])
    x, y = state.head[i]

    next_point = cfg.point_spacing - state.since_point[i]  # distance ahead of the old head
    while next_point <= distance:
        add_point(state, i, x + dx * next_point, y + dy * next_point)
        next_point += cfg.point_spacing

    state.head[i, 0] = x + dx * distance
    state.head[i, 1] = y + dy * distance
    state.since_point[i] = cfg.point_spacing - (next_point - distance)
    trim_tail(state, cfg, i)


@njit
def trim_tail(state, cfg, i):
    """Drop points beyond the snake's length. After eating there are none to drop,
    so the tail waits while the body catches up."""
    allowed = int(state.length[i] / cfg.point_spacing) + 1
    state.n_points[i] = min(state.n_points[i], allowed)


# --- Food and death ---

@njit
def filled_slots(state):
    """The food slots in use. Most are empty, so listing them once per tick is quicker
    than every snake looking through all of them."""
    slots = np.empty(len(state.food_value), dtype=np.int64)
    n = 0
    for f in range(len(state.food_value)):
        if state.food_value[f] != 0.0:
            slots[n] = f
            n += 1
    return slots[:n]


@njit
def eat(state, cfg, i, slots):
    reach = radius(cfg, state.length[i]) + cfg.food_radius
    for f in slots:
        if state.food_value[f] == 0.0:
            continue  # another snake ate it earlier this tick
        dx = state.food_pos[f, 0] - state.head[i, 0]
        dy = state.food_pos[f, 1] - state.head[i, 1]
        if dx * dx + dy * dy <= reach * reach:
            state.length[i] = min(state.length[i] + state.food_value[f], cfg.max_length)
            state.food_value[f] = 0.0


@njit
def touches_edge(state, cfg, i):
    from_centre = math.hypot(state.head[i, 0], state.head[i, 1])
    return from_centre + radius(cfg, state.length[i]) >= cfg.arena_radius


@njit
def drop_food(state, cfg, i):
    """Turn part of a dead snake's length into food, spread evenly along its body.

    Dropped food uses the slots after the ordinary ones, as a ring buffer: once they
    are all used, the oldest dropped food is overwritten.
    """
    total = cfg.death_food_fraction * state.length[i]
    n_items = min(int(math.ceil(total / cfg.dropped_food_value)), cfg.n_dropped_food)
    n_slots = state.body.shape[1]
    for k in range(n_items):
        age = k * state.n_points[i] // n_items  # 0 is the newest point, by the head
        f = cfg.n_food + state.next_drop[0]
        state.food_pos[f] = state.body[i, (state.newest[i] - age) % n_slots]
        state.food_value[f] = total / n_items
        state.next_drop[0] = (state.next_drop[0] + 1) % cfg.n_dropped_food


# --- Random placement ---

@njit
def random_point(rng, max_radius):
    """Uniform over a disc. The square root stops points bunching up at the centre."""
    r = max_radius * math.sqrt(rng.random())
    angle = 2.0 * math.pi * rng.random()
    return r * math.cos(angle), r * math.sin(angle)


@njit
def restock_food(state, cfg, rng):
    """Refill the ordinary slots only. Food from dead snakes is never replaced."""
    for f in range(cfg.n_food):
        if state.food_value[f] == 0.0:
            state.food_pos[f] = random_point(rng, cfg.arena_radius - cfg.food_margin)
            state.food_value[f] = cfg.food_value


@njit
def place_snake(state, cfg, i, x, y, heading):
    """Start a new life with the body stretched out straight behind the head."""
    state.head[i, 0], state.head[i, 1] = x, y
    state.heading[i] = heading
    state.length[i] = cfg.start_length
    state.alive[i] = True
    state.boosting[i] = False
    state.killer[i] = -1

    state.n_points[i] = 0
    state.since_point[i] = 0.0
    oldest = int(cfg.start_length / cfg.point_spacing)
    for age in range(oldest, -1, -1):  # oldest first, ending with a point at the head
        back = age * cfg.point_spacing
        add_point(state, i, x - back * math.cos(heading), y - back * math.sin(heading))


@njit
def is_clear(state, x, y, distance):
    """True if no living snake has a body point within `distance` of (x, y)."""
    n_slots = state.body.shape[1]
    for j in range(len(state.alive)):
        if not state.alive[j]:
            continue
        for age in range(state.n_points[j]):
            px, py = state.body[j, (state.newest[j] - age) % n_slots]
            if (px - x) ** 2 + (py - y) ** 2 < distance**2:
                return False
    return True


@njit
def spawn(state, cfg, i, rng):
    """Place snake i somewhere random, away from other snakes if we can find room."""
    half = cfg.start_length / 2
    for _ in range(cfg.spawn_tries):
        x, y = random_point(rng, cfg.arena_radius - cfg.spawn_margin)
        heading = 2.0 * math.pi * rng.random() - math.pi
        middle_x = x - half * math.cos(heading)
        middle_y = y - half * math.sin(heading)
        if is_clear(state, middle_x, middle_y, half + cfg.spawn_clearance):
            break
    place_snake(state, cfg, i, x, y, heading)  # if nowhere was clear, use the last try


# --- One tick ---

@njit
def step(state, cfg, actions, rng):
    """Advance every living snake by one tick. Dead snakes stay as they were."""
    n = len(state.alive)
    for i in range(n):
        if state.alive[i]:
            pay_for_boost(state, cfg, i, actions[i] >= BOOST)
            turn(state, cfg, i, actions[i] % BOOST)
            move(state, cfg, i)
    slots = filled_slots(state)
    for i in range(n):
        if state.alive[i]:
            eat(state, cfg, i, slots)

    # Decide every death before applying any, so the order of snakes doesn't matter.
    hit = find_collisions(state, cfg)
    for i in range(n):
        if state.alive[i] and (hit[i] >= 0 or touches_edge(state, cfg, i)):
            state.alive[i] = False
            state.killer[i] = hit[i]
            drop_food(state, cfg, i)
    restock_food(state, cfg, rng)


@njit
def respawn_dead(state, cfg, rng):
    for i in range(len(state.alive)):
        if not state.alive[i]:
            spawn(state, cfg, i, rng)
