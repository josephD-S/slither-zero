"""How many ticks per second the single-agent environment runs, and where the time goes.

    python -m benchmarks.speed

The agent here is a scripted snake, so lives are about as long as a decent agent's.
Compiling is not counted: a short warm-up game runs first.
"""

import argparse
from collections import defaultdict
from time import perf_counter

import numpy as np

from envs.single import SlitherEnv
from opponents.scripted_snake import ScriptedSnake


def play(seed, n_ticks, after_reset=lambda env: None):
    """Play lives back to back. Returns (seconds spent, lives finished)."""
    env, agent = SlitherEnv(), ScriptedSnake()
    env.reset(seed=seed)
    after_reset(env)
    lives = 0
    started = perf_counter()
    for _ in range(n_ticks):
        _, _, terminated, truncated, _ = env.step(agent.act(env.arena.world, 0))
        if terminated or truncated:
            env.reset()
            lives += 1
    return perf_counter() - started, lives


def timed(function, name, seconds):
    def wrapper(*args, **kwargs):
        started = perf_counter()
        result = function(*args, **kwargs)
        seconds[name] += perf_counter() - started
        return result
    return wrapper


def breakdown(seed, n_ticks):
    """Seconds spent in each part of a game. The timers themselves add a little."""
    seconds = defaultdict(float)

    def add_timers(env):
        arena = env.arena
        arena.world.step = timed(arena.world.step, "physics", seconds)
        arena.features.observe = timed(arena.features.observe, "features", seconds)
        for bot in env.opponents:
            bot.act = timed(bot.act, f"{bot.name} bots", seconds)

    total, _ = play(seed, n_ticks, add_timers)
    seconds["everything else"] = total - sum(seconds.values())
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=10_000, help="per seed")
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    play(seed=0, n_ticks=500)  # compile everything
    speeds = []
    for seed in range(args.seeds):
        seconds, _ = play(seed, args.ticks)
        speeds.append(args.ticks / seconds)
    print(f"{np.mean(speeds):,.0f} ticks per second "
          f"(slowest seed {min(speeds):,.0f}, fastest {max(speeds):,.0f})")

    parts = breakdown(seed=0, n_ticks=args.ticks)
    for name, seconds in sorted(parts.items(), key=lambda part: -part[1]):
        print(f"  {name:16}{1e6 * seconds / args.ticks:8.0f} us per tick"
              f"{seconds / sum(parts.values()):7.0%}")


if __name__ == "__main__":
    main()
