import os
import csv
import numpy as np
from collections import defaultdict

from src.envs.gridworld import GridWorld
from src.agents.dqn_agent import DQNAgent
from src.agents.prioritized_dqn_agent import PrioritizedDQNAgent
from src.utils.plotting import plot_learning_curves


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def save_csv(path, data):
    # data: list of lists (runs x episodes)
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        for run in data:
            writer.writerow(run)


def run(variants=('dqn','double','dueling'), modes=('player','random'), episodes=200, runs=3):
    artifacts = os.path.join(os.getcwd(), 'artifacts')
    ensure_dir(artifacts)

    for mode in modes:
        results = defaultdict(list)
        for variant in variants:
            for r in range(runs):
                env = GridWorld(size=4, mode=mode)
                if variant == 'prioritized':
                    agent = PrioritizedDQNAgent(env, device='cpu')
                else:
                    agent = DQNAgent(env, device='cpu', variant=variant)
                rewards = agent.train(episodes=episodes)
                results[variant].append(rewards)
            # save CSV for this variant+mode
            csv_path = os.path.join(artifacts, f'{variant}_{mode}.csv')
            save_csv(csv_path, results[variant])

        # plot combined
        plot_path = os.path.join(artifacts, f'learning_curves_{mode}.png')
        plot_learning_curves(results, f'Learning curves ({mode})', plot_path)


if __name__ == '__main__':
    # short run for quick validation; user can call with bigger params
    run(episodes=150, runs=2)
