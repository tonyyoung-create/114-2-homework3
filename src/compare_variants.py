import numpy as np
from src.envs.gridworld import GridWorld
from src.agents.dqn_agent import DQNAgent


def run_variant(variant, mode='static', episodes=100, runs=3):
    results = []
    for r in range(runs):
        env = GridWorld(size=5, mode=mode)
        agent = DQNAgent(env, device='cpu', variant=variant, buffer_size=2000, batch_size=32)
        rewards = agent.train(episodes=episodes)
        results.append(np.mean(rewards[-10:]))
    return results


def main():
    variants = ['dqn', 'double', 'dueling']
    mode = 'player'
    for v in variants:
        res = run_variant(v, mode=mode, episodes=150, runs=3)
        print(f"Variant={v:6} | mean last-10 reward across runs: {np.mean(res):.3f} | runs: {res}")


if __name__ == '__main__':
    main()
