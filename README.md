# Slither RL

## Setup

    conda create -n slither python=3.12 -y
    conda activate slither
    python -m pip install numpy numba pygame-ce pytest gymnasium matplotlib

## Run (from this folder)

    python -m viz.app            # play, or watch snakes
    python -m viz.app --seed 0   # same arena every run
    python -m pytest             # tests
    python -m benchmarks.baselines   # scores your agent has to beat
    python -m agents.linear_agent    # train the linear REINFORCE agent
    python -m benchmarks.speed       # ticks per second, and where the time goes

## Scores to beat

Length gained in one life of up to 2 minutes, over 60 lives each (`benchmarks.baselines`):

| Snake | Mean | Median |
|---|---|---|
| Any of the 6 actions, each tick (an untrained agent) | 1 ± 1 | 0 |
| Random steering, no boost | 23 ± 2 | 18 |
| Hunter | 529 ± 92 | 301 |
| Scripted | 622 ± 110 | 453 |

## Measured from the real game

One recorded minute, 23 December 2026, plus the game's browser code. In that window
1 unit was 1.11 screen pixels, from the code's zoom formula. Game score is not length:
1 point is about 2.8 units (15 points per 42-unit segment).

| What | Measured | Used in the simulator |
|---|---|---|
| Normal speed | 182 units/s | yes |
| Boost speed | about 430 units/s | yes |
| Boost cost | about 6 points (17 units) per second | yes |
| New snake | score 10, about 84 units long | yes |
| Ordinary food | about 1 point early on | yes |
| Food from a dead snake | at least its full length, maybe 1.5 times (one snake) | 1.0 |
| Deaths at the edge | not seen | assumed the same |
