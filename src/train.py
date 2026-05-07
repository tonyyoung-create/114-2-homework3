import argparse
import torch
from src.envs.gridworld import GridWorld
from src.agents.dqn_agent import DQNAgent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['dqn', 'double', 'dueling'], default='dqn')
    parser.add_argument('--mode', choices=['static', 'player', 'random'], default='static')
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    env = GridWorld(size=5, mode=args.mode)
    agent = DQNAgent(env, device=args.device, variant=args.variant)
    rewards = agent.train(episodes=args.episodes)
    print('Finished training. Last 10 episode rewards:', rewards[-10:])


if __name__ == '__main__':
    main()
