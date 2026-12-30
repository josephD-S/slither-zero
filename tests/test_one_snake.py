import numpy as np
import pytest

from sim import size
from sim.config import Config
from sim.physics import BOOST, LEFT, RIGHT, STRAIGHT
from sim.state import body_points
from sim.world import World


def clear_food(world):
    """Move all food to one far corner so it can't affect the test."""
    world.state.food_pos[:] = (0.0, 10 * world.cfg.arena_radius)


def play(seed, actions):
    """Heads, lengths and food after every tick, respawning after each death."""
    world = World(Config(arena_radius=1000.0, n_food=200), seed=seed)  # small, so snakes die
    history = []
    for action in actions:
        world.step([action])
        s = world.state
        history.append(np.concatenate([s.head.ravel(), s.length, s.alive, s.food_pos.ravel()]))
        world.respawn_dead()
    return np.array(history)


def test_same_seed_and_actions_give_identical_episode():
    actions = np.random.default_rng(1).integers(6, size=3000)
    first = play(5, actions)
    alive = first[:, 3]
    assert (alive == 0).any(), "no death, so respawning was not tested"
    np.testing.assert_array_equal(first, play(5, actions))
    assert not np.array_equal(first, play(6, actions))


def test_edge_kills_on_the_first_tick_it_is_touched():
    world = World()
    clear_food(world)
    s, cfg = world.state, world.cfg
    limit = cfg.arena_radius - size.radius(cfg, cfg.start_length)
    while s.alive[0]:
        assert np.linalg.norm(s.head[0]) < limit
        world.step([STRAIGHT])
    assert np.linalg.norm(s.head[0]) >= limit


def test_crossing_own_body_is_harmless():
    world = World(Config(start_length=600.0))
    clear_food(world)
    s, cfg = world.state, world.cfg
    s.head[0] = 0.0
    crossed = False
    for _ in range(100):
        world.step([LEFT])
        far_back = body_points(s, 0)[10:]  # skip the neck, which always overlaps the head
        gaps = np.linalg.norm(far_back - s.head[0], axis=1)
        crossed |= gaps.min() < size.radius(cfg, s.length[0])
        assert s.alive[0]
    assert crossed, "the snake never reached its own body, so nothing was tested"


def test_food_adds_its_value_once_and_is_replaced():
    world = World()
    clear_food(world)
    s, cfg = world.state, world.cfg
    s.food_pos[0] = s.head[0]
    before = s.length[0]
    world.step([STRAIGHT])
    assert s.length[0] == before + cfg.food_value
    assert (s.food_value[: cfg.n_food] > 0).all()
    assert np.linalg.norm(s.food_pos[0]) <= cfg.arena_radius


def test_body_grows_gradually_to_match_length():
    world = World()
    clear_food(world)
    s, cfg = world.state, world.cfg
    s.head[0] = 0.0
    s.length[0] += 100.0
    target = int(s.length[0] / cfg.point_spacing) + 1
    counts = [int(s.n_points[0])]
    for _ in range(40):
        world.step([LEFT])
        counts.append(int(s.n_points[0]))
    assert max(np.diff(counts)) <= 1
    assert counts[-1] == target


def test_body_points_follow_the_path_at_fixed_spacing():
    world = World()
    clear_food(world)
    s, cfg = world.state, world.cfg
    s.heading[0] = np.arctan2(-s.head[0, 1], -s.head[0, 0])  # face the centre
    for _ in range(50):
        world.step([STRAIGHT])
    gaps = np.linalg.norm(np.diff(body_points(s, 0), axis=0), axis=1)
    np.testing.assert_allclose(gaps, cfg.point_spacing)
    to_newest = np.linalg.norm(s.head[0] - body_points(s, 0)[0])
    assert to_newest == pytest.approx(s.since_point[0])


@pytest.mark.parametrize("action, sign", [(LEFT, 1), (STRAIGHT, 0), (RIGHT, -1)])
def test_turning_is_limited(action, sign):
    world = World()
    s, cfg = world.state, world.cfg
    s.heading[0] = 0.0
    limit = size.turn_rate(cfg, s.length[0]) / cfg.ticks_per_second
    world.step([action])
    assert s.heading[0] == pytest.approx(sign * limit)


def test_longer_snakes_are_thicker_and_turn_more_slowly():
    cfg = Config()
    lengths = np.linspace(cfg.start_length, cfg.max_length, 50)
    radii = [size.radius(cfg, x) for x in lengths]
    turns = [size.turn_rate(cfg, x) for x in lengths]
    assert radii[0] == cfg.base_radius
    assert radii[-1] == cfg.base_radius * cfg.max_scale
    assert (np.diff(radii) >= 0).all() and (np.diff(turns) <= 0).all()


def test_bad_actions_are_rejected():
    with pytest.raises(ValueError):
        World().step([6])
    with pytest.raises(ValueError):
        World().step([1, 1])


def test_boost_is_faster_and_costs_length():
    world = World()
    clear_food(world)
    s, cfg = world.state, world.cfg
    s.head[0], s.heading[0], s.length[0] = 0.0, 0.0, 500.0
    for _ in range(cfg.ticks_per_second):
        world.step([STRAIGHT + BOOST])
    assert s.head[0, 0] == pytest.approx(cfg.boost_speed)
    assert s.length[0] == pytest.approx(500.0 - cfg.boost_cost)
    # Moving further than one spacing per tick must not stretch the body.
    points = body_points(s, 0)[:30]
    gaps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    np.testing.assert_allclose(gaps, cfg.point_spacing)


def test_boost_stops_at_starting_length():
    world = World()
    clear_food(world)
    s, cfg = world.state, world.cfg
    s.head[0], s.heading[0] = 0.0, 0.0
    s.length[0] = cfg.start_length + 0.1
    world.step([STRAIGHT + BOOST])
    assert s.boosting[0] and s.length[0] == cfg.start_length
    before = s.head[0, 0]
    world.step([STRAIGHT + BOOST])
    assert not s.boosting[0] and s.length[0] == cfg.start_length
    assert s.head[0, 0] - before == pytest.approx(cfg.base_speed / cfg.ticks_per_second)
