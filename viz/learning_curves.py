"""Plots of how a policy changes during training."""

import matplotlib.pyplot as plt
import numpy as np

COLOURS = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]


def plot_p_right(results, best):
    """Plot p(right) against episode: a thin line per seed, a thick line for their mean.

    results: dict of label -> array (n_seeds, n_episodes) of p(right) after each episode
    best:    the known best p(right), drawn as a dashed line
    """
    fig, ax = plt.subplots()
    for colour, (label, runs) in zip(COLOURS, results.items()):
        runs = np.asarray(runs)
        if runs.ndim != 2:
            raise ValueError(f"{label}: expected (n_seeds, n_episodes), got shape {runs.shape}")
        episodes = np.arange(1, runs.shape[1] + 1)
        ax.plot(episodes, runs.T, color=colour, alpha=0.3, linewidth=0.8)
        ax.plot(episodes, runs.mean(axis=0), color=colour, linewidth=2, label=f"{label} (mean)")
    ax.axhline(best, color="grey", linestyle="--", label=f"best possible ({best:.2f})")
    ax.set(xlabel="Episode", ylabel="p(right)", ylim=(0, 1))
    ax.legend()
    return fig
