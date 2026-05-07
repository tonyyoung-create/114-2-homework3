import os
from src.run_experiments import run


if __name__ == '__main__':
    # longer run for final report: moderate size to balance runtime
    variants = ('dqn', 'double', 'dueling', 'prioritized')
    modes = ('player', 'random')
    episodes = 250
    runs = 3
    run(variants=variants, modes=modes, episodes=episodes, runs=runs)
