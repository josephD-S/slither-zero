import numpy as np
import pytest

from opponents.hunter_snake import HunterSnake
from opponents.random_snake import RandomSnake
from opponents.scripted_snake import ScriptedSnake
from sim import physics
from sim.collisions import find_collisions
from sim.config import Config
from sim.physics import STRAIGHT
from sim.size import radius
from sim.state import body_points
from sim.world import World


def world_with(*snakes, cfg=Config(start_length=300.0)):
    """A world with no food near it and one snake per (x, y, heading)."""
    world = World(cfg, n_snakes=len(snakes))
    world.state.food_pos[:] = (0.0, 10 * cfg.arena_radius)
    for i, (x, y, heading) in enumerate(snakes):
        physics.place_snake(world.state, world.cfg, i, x, y, heading)
    return world


def brute_force(state, cfg):
    """Check every head against every point of every other snake."""
    hit = np.zeros(len(state.alive), dtype=bool)
    for i in np.flatnonzero(state.alive):
        for j in np.flatnonzero(state.alive):
            if i != j:
                points = np.vstack([state.head[j], body_points(state, j)])
                gaps = np.linalg.norm(points - state.head[i], axis=1)
                touching = radius(cfg, state.length[i]) + radius(cfg, state.length[j])
                hit[i] |= gaps.min() <= touching
    return hit


def test_head_hitting_a_body_dies_and_the_other_survives():
    # Snake 0 drives up into the middle of snake 1, which is crossing in front of it.
    world = world_with((0.0, -60.0, np.pi / 2), (100.0, 0.0, 0.0))
    for _ in range(10):
        world.step([STRAIGHT, STRAIGHT])
    assert list(world.state.alive) == [False, True]
    assert list(world.state.killer) == [1, -1]


def test_head_on_kills_both():
    world = world_with((-60.0, 0.0, 0.0), (60.0, 0.0, np.pi))
    for _ in range(10):
        world.step([STRAIGHT, STRAIGHT])
    assert list(world.state.alive) == [False, False]


def test_a_dead_snake_no_longer_collides():
    world = world_with((0.0, -60.0, np.pi / 2), (100.0, 0.0, 0.0))
    world.state.alive[1] = False
    for _ in range(10):
        world.step([STRAIGHT, STRAIGHT])
    assert world.state.alive[0]


@pytest.mark.parametrize("dx, dy", [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)])
def test_collision_across_a_cell_border(dx, dy):
    cfg = Config()
    world = world_with((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    s = world.state
    corner = np.array([5.0, 5.0]) * cfg.cell_size  # where four cells meet
    offset = np.array([dx, dy])
    s.n_points[:] = 1
    s.head[0] = s.body[0, s.newest[0]] = corner - offset
    s.head[1] = s.body[1, s.newest[1]] = corner + offset
    # The grid starts at -arena_radius, so shift both points onto one of its corners.
    shift = np.ceil((corner + cfg.arena_radius) / cfg.cell_size) * cfg.cell_size
    shift = shift - cfg.arena_radius - corner
    s.head[:] += shift
    s.body[[0, 1], s.newest] += shift
    cells = np.floor((s.head + cfg.arena_radius) / cfg.cell_size)
    assert not np.array_equal(cells[0], cells[1]), "both snakes are in one cell"
    assert list(find_collisions(s, cfg)) == [1, 0]


def test_grid_matches_brute_force_on_random_arenas():
    rng = np.random.default_rng(0)
    n, total_hits, total = 30, 0, 0
    for _ in range(300):
        cfg = Config(cell_size=rng.uniform(15.0, 400.0))
        world = World(cfg, n_snakes=n)
        s = world.state
        s.alive[:] = rng.random(n) < 0.9
        s.length[:] = cfg.start_length + rng.exponential(4000.0, n)  # thin and thick
        s.head[:] = rng.normal(0.0, 0.4, (n, 2)) * cfg.arena_radius
        s.n_points[:] = rng.integers(1, 40, n)
        s.newest[:] = rng.integers(0, s.body.shape[1], n)  # some wrap round the buffer
        steps = rng.normal(0.0, 30.0, (n, 40, 2))
        for i in range(n):
            slots = (s.newest[i] - np.arange(40)) % s.body.shape[1]
            s.body[i, slots] = s.head[i] + np.cumsum(steps[i], axis=0)
        expected = brute_force(s, cfg)
        np.testing.assert_array_equal(find_collisions(s, cfg) >= 0, expected)
        total_hits += expected.sum()
        total += n
    assert 0.1 * total < total_hits < 0.9 * total, "too one-sided to be a real test"


def test_dead_snake_becomes_food_along_its_body():
    cfg = Config()
    world = world_with((cfg.arena_radius - 20.0, 0.0, 0.0))
    world.state.length[0] = 333.0
    world.step([STRAIGHT])
    s = world.state
    assert not s.alive[0]
    dropped = s.food_value[cfg.n_food:] > 0
    assert s.food_value[cfg.n_food:].sum() == pytest.approx(cfg.death_food_fraction * 333.0)
    gaps = s.food_pos[cfg.n_food:][dropped][:, None] - body_points(s, 0)[None]
    assert np.linalg.norm(gaps, axis=2).min(axis=1).max() == 0.0
    # Dropped food is not topped up.
    s.food_value[cfg.n_food:] = 0.0
    world.respawn_dead()
    world.step([STRAIGHT])
    assert s.food_value[cfg.n_food:].sum() == 0.0


def play(seed, n_ticks, n_snakes=20):
    world = World(n_snakes=n_snakes, seed=seed)
    kinds = [ScriptedSnake, HunterSnake, lambda: RandomSnake(seed)]
    snakes = [kinds[i % 3]() for i in range(n_snakes)]
    history, deaths = [], 0
    for _ in range(n_ticks):
        world.step([c.act(world, i) for i, c in enumerate(snakes)])
        s = world.state
        deaths += (~s.alive).sum()
        history.append(np.concatenate([s.head.ravel(), s.length, s.alive, s.food_value]))
        world.respawn_dead()
        assert s.alive.all() and len(s.alive) == n_snakes
    return np.array(history), deaths


def test_same_seed_gives_identical_crowded_episode():
    first, deaths = play(3, 1500)
    assert deaths > 0, "nobody died, so respawning was not tested"
    np.testing.assert_array_equal(first, play(3, 1500)[0])
    assert not np.array_equal(first, play(4, 1500)[0])


def test_new_snakes_spawn_away_from_others():
    world = World(n_snakes=20, seed=0)
    s, cfg = world.state, world.cfg
    for _ in range(100):
        s.alive[0] = False
        world.respawn_dead()
        others = np.vstack([body_points(s, j) for j in range(1, 20)])
        gaps = np.linalg.norm(others[:, None] - body_points(s, 0)[None], axis=2)
        assert gaps.min() > cfg.spawn_clearance
