import argparse
from src.envs.gridworld import GridWorld
from src.agents.keras_dqn_agent import KerasDQNAgent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['dqn', 'double', 'dueling'], default='dqn')
    parser.add_argument('--mode', choices=['static', 'player', 'random'], default='random')
    parser.add_argument('--episodes', type=int, default=300)
    args = parser.parse_args()

    env = GridWorld(size=4, mode=args.mode)
    agent = KerasDQNAgent(env, variant=args.variant)
    rewards = agent.train(episodes=args.episodes)
    print('Keras training finished. Last 10 rewards:', rewards[-10:])


if __name__ == '__main__':
    main()
