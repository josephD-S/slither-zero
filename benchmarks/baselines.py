"""Episode scores of hand-written policies: the numbers a learning agent has to beat.

    python -m benchmarks.baselines

Score = final length - starting length over one life of at most 2 minutes, as snake 0
in the standard arena. Each seed is a separate arena and plays several lives in a row.
The error is worked out from the averages of whole seeds, because lives in the same
arena affect each other.
"""

import argparse
from multiprocessing import Pool

import numpy as np

from envs.single import SlitherEnv
from opponents.hunter_snake import HunterSnake
from opponents.random_snake import RandomSnake
from opponents.scripted_snake import ScriptedSnake


class UniformSnake:
    """Picks any of the six actions every tick, like a soft-max policy with zero weights."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, world, i):
        return int(self.rng.integers(6))


POLICIES = {
    "uniform": lambda seed: UniformSnake((seed, 99)),
    "random": lambda seed: RandomSnake((seed, 99)),
    "scripted": lambda seed: ScriptedSnake(),
    "hunter": lambda seed: HunterSnake(),
}


def play_seed(job):
    """Returns (lives, 3): score, ticks lived, and whether the time limit was reached."""
    name, seed, n_lives = job
    env, policy = SlitherEnv(), POLICIES[name](seed)
    env.reset(seed=seed)
    results = []
    while len(results) < n_lives:
        score, ended = 0.0, False
        while not ended:
            _, reward, terminated, truncated, info = env.step(policy.act(env.arena.world, 0))
            score += reward
            ended = terminated or truncated
        results.append((score, info["episode_ticks"], truncated))
        env.reset()
    return np.array(results, dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--lives", type=int, default=3, help="lives per seed")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    jobs = [(name, seed, args.lives) for name in POLICIES for seed in range(args.seeds)]
    with Pool(args.workers) as pool:
        results = pool.map(play_seed, jobs, chunksize=1)

    print(f"{args.seeds} seeds x {args.lives} lives")
    print(f"{'policy':10}{'mean':>8}{'+/-':>7}{'spread':>8}{'median':>8}{'seconds':>9}{'timed out':>11}")
    for k, name in enumerate(POLICIES):
        runs = np.array(results[k * args.seeds:(k + 1) * args.seeds])  # (seeds, lives, 3)
        score, ticks, timed_out = runs[..., 0], runs[..., 1], runs[..., 2]
        error = score.mean(axis=1).std(ddof=1) / np.sqrt(args.seeds)
        print(f"{name:10}{score.mean():8.0f}{error:7.0f}{score.std():8.0f}{np.median(score):8.0f}"
              f"{ticks.mean() / 20:9.0f}{timed_out.mean():11.0%}")


if __name__ == "__main__":
    main()
