from src.envs.gridworld import GridWorld
from src.agents.prioritized_dqn_agent import PrioritizedDQNAgent


def smoke():
    env = GridWorld(size=4, mode='random', seed=42)
    agent = PrioritizedDQNAgent(env, device='cpu', buffer_size=500, batch_size=16)
    rewards = agent.train(episodes=10)
    print('prioritized smoke rewards:', rewards)


if __name__ == '__main__':
    smoke()
