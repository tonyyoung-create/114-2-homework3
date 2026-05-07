import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curves(results, title, outpath):
    """results: dict variant -> list of runs, each run is list of per-episode rewards"""
    plt.figure(figsize=(8,5))
    for variant, runs in results.items():
        runs = np.array(runs)
        mean = runs.mean(axis=0)
        std = runs.std(axis=0)
        episodes = np.arange(1, len(mean)+1)
        plt.plot(episodes, mean, label=variant)
        plt.fill_between(episodes, mean-std, mean+std, alpha=0.2)
    plt.xlabel('Episode')
    plt.ylabel('Episode reward')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
