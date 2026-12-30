import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from envs.arena import Arena
from envs.observations import FeatureVector
from envs.single import SlitherEnv
from sim import physics
from sim.config import Config

SMALL = Config(arena_radius=700.0, n_food=150)  # crowded, so lives are short


def features_of(place, start_length=300.0):
    """Snake 0 at the origin facing +x, after `place(world)` has arranged the rest.
    Returns a dict from feature name to value."""
    arena = Arena(n_snakes=2, cfg=Config(start_length=start_length))
    arena.reset(seed=0)
    world = arena.world
    world.state.food_value[:] = 0.0
    physics.place_snake(world.state, world.cfg, 0, 0.0, 0.0, 0.0)
    physics.place_snake(world.state, world.cfg, 1, 1500.0, 0.0, 0.0)
    place(world)
    return dict(zip(arena.features.names, arena.features.observe(world)[0]))


def put_food(x, y, value=2.8):
    def place(world):
        world.state.food_pos[0] = x, y
        world.state.food_value[0] = value
    return place


def test_rewards_add_up_to_length_change_over_a_life():
    arena = Arena(n_snakes=10, cfg=SMALL, max_ticks=30)  # short enough to time out
    arena.reset(seed=0)
    rng = np.random.default_rng(0)
    total, lives = np.zeros(10), {"terminated": 0, "truncated": 0}
    for _ in range(3000):
        _, rewards, terminated, truncated, info = arena.step(rng.integers(6, size=10))
        total += rewards
        for i in np.flatnonzero(terminated | truncated):
            assert total[i] == pytest.approx(info["final_length"][i] - SMALL.start_length)
            total[i] = 0.0
        lives["terminated"] += terminated.sum()
        lives["truncated"] += truncated.sum()
    assert min(lives.values()) > 10, lives


def test_one_life_never_leaks_into_the_next():
    arena = Arena(n_snakes=10, cfg=SMALL, max_ticks=300)
    arena.reset(seed=1)
    rng = np.random.default_rng(1)
    length = arena.features.names.index("length")
    endings = 0
    for _ in range(1500):
        obs, _, terminated, truncated, info = arena.step(rng.integers(6, size=10))
        assert not (terminated & truncated).any()
        ended = terminated | truncated
        if ended.any():
            assert (obs[ended, length] == 0.0).all()  # a new snake
            assert np.isfinite(info["final_obs"][ended]).all()
            assert np.isnan(info["final_obs"][~ended]).all()
            grown = info["final_length"][ended] > SMALL.start_length
            assert ((info["final_obs"][ended, length] > 0) == grown).all()
            endings += ended.sum()
        assert (arena.age[ended] == 0).all() and (arena.age[~ended] > 0).all()
    assert endings > 20


def test_other_snakes_carry_on_when_one_restarts():
    env = SlitherEnv(n_snakes=5)
    env.reset(seed=0)
    for _ in range(50):
        env.step(1)
    state = env.arena.world.state
    heads, ages = state.head[1:].copy(), env.arena.age[1:].copy()
    env.reset()
    np.testing.assert_array_equal(state.head[1:], heads)
    np.testing.assert_array_equal(env.arena.age[1:], ages)
    assert env.arena.age[0] == 0


@pytest.mark.parametrize("x, y, wedge", [
    (100, 0, 0), (100, 30, 0), (100, -30, 0), (0, 100, 90), (-100, 1, 180), (-100, -1, 180), (0, -100, 270)])
def test_food_shows_up_in_the_right_wedge(x, y, wedge):
    seen = features_of(put_food(x, y))
    amounts = {name: v for name, v in seen.items() if name.startswith("food amount") and v > 0}
    assert list(amounts) == [f"food amount at {wedge} deg left"]
    distance = np.hypot(x, y)
    assert seen["nearest food ahead"] == pytest.approx((1 - distance / 350) * x / distance, abs=1e-6)
    assert seen["nearest food left"] == pytest.approx((1 - distance / 350) * y / distance, abs=1e-6)


def test_more_food_and_closer_food_read_higher():
    name = "food amount at 0 deg left"
    small, large = (features_of(put_food(100, 0, v))[name] for v in (2.8, 28.0))
    near, far = (features_of(put_food(x, 0))[name] for x in (50, 300))
    assert 0 < small < large < 1 and near > far > 0
    assert features_of(put_food(351, 0))[name] == 0.0


def test_body_closeness_is_between_skins():
    def snake_on_the_left(world):  # passes 100 units to the left, heading the same way
        physics.place_snake(world.state, world.cfg, 1, 150.0, 100.0, 0.0)
    seen = features_of(snake_on_the_left)
    gap = 100.0 - 2 * Config().base_radius
    assert seen["body closeness at 90 deg left"] == pytest.approx(1 - gap / 350, abs=1e-3)
    assert seen["body closeness at 270 deg left"] == 0.0


def test_edge_features_point_at_the_edge():
    def near_the_top(world):
        physics.place_snake(world.state, world.cfg, 0, 0.0, world.cfg.arena_radius - 100.0, 0.0)
    seen = features_of(near_the_top)
    gap = 100.0 - Config().base_radius
    assert seen["edge left"] == pytest.approx(1 - gap / 350, abs=1e-6)
    assert seen["edge ahead"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("n_wedges", [4, 8, 16])
def test_features_stay_in_range(n_wedges):
    arena = Arena(n_snakes=10, cfg=SMALL, features=FeatureVector(n_wedges))
    obs, _ = arena.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(500):
        assert obs.shape == (10, arena.features.size) and np.abs(obs).max() <= 1.0
        obs = arena.step(rng.integers(6, size=10))[0]


def test_gymnasium_accepts_the_wrapper():
    check_env(SlitherEnv(n_snakes=5), skip_render_check=True)


def test_wrapper_is_repeatable_across_several_lives():
    def play():
        env = SlitherEnv(n_snakes=8, cfg=SMALL)
        history = [env.reset(seed=3)[0]]
        actions = np.random.default_rng(0).integers(6, size=1500)
        lives = 0
        for a in actions:
            obs, _, terminated, truncated, _ = env.step(int(a))
            history.append(obs)
            if terminated or truncated:
                history.append(env.reset()[0])
                lives += 1
        return np.array(history), lives
    (first, lives), (second, _) = play(), play()
    assert lives > 2
    np.testing.assert_array_equal(first, second)


def test_observing_fewer_snakes_changes_nothing_else():
    everyone = Arena(n_snakes=6, cfg=SMALL)
    only_two = Arena(n_snakes=6, cfg=SMALL, n_observed=2)
    everyone.reset(seed=0), only_two.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(500):
        actions = rng.integers(6, size=6)
        full, rewards, *_ = everyone.step(actions)
        partial, same_rewards, *_ = only_two.step(actions)
        np.testing.assert_array_equal(partial[:2], full[:2])
        assert np.isnan(partial[2:]).all()
        np.testing.assert_array_equal(same_rewards, rewards)
