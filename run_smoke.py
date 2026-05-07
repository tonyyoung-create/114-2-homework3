"""Simple smoke runner to verify training runs without long compute."""
from src.envs.gridworld import GridWorld
from src.agents.dqn_agent import DQNAgent


def smoke():
    env = GridWorld(size=4, mode='static', seed=123)
    agent = DQNAgent(env, device='cpu', variant='dqn', buffer_size=500, batch_size=16)
    rewards = agent.train(episodes=10)
    print('smoke rewards:', rewards)


if __name__ == '__main__':
    smoke()
