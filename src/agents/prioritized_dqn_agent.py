import numpy as np
import torch
import torch.nn.functional as F

from src.replay_priority import SimplePrioritizedReplay
from src.models.dqn import DQN


class PrioritizedDQNAgent:
    def __init__(self, env, device='cpu', hidden=128, lr=1e-3, gamma=0.99,
                 buffer_size=5000, batch_size=32, target_update=50):
        self.env = env
        self.device = torch.device(device)
        self.gamma = gamma
        self.batch_size = batch_size
        self.buffer = SimplePrioritizedReplay(capacity=buffer_size)
        obs_size = env.size * env.size
        n_actions = env.action_space
        self.policy_net = DQN(obs_size, hidden, n_actions).to(self.device)
        self.target_net = DQN(obs_size, hidden, n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.target_update = target_update
        self.steps = 0

    def select_action(self, state, eps=0.1):
        if np.random.rand() < eps:
            return np.random.randint(0, self.env.action_space)
        with torch.no_grad():
            s = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
            q = self.policy_net(s)
            return int(q.argmax().item())

    def optimize(self, beta=0.4):
        sample = self.buffer.sample(self.batch_size, beta=beta)
        if sample is None:
            return None
        states, actions, rewards, next_states, dones, indices, weights = sample
        states = torch.from_numpy(states).float().to(self.device)
        actions = torch.from_numpy(actions).long().to(self.device)
        rewards = torch.from_numpy(rewards).float().to(self.device)
        next_states = torch.from_numpy(next_states).float().to(self.device)
        dones = torch.from_numpy(dones.astype(np.uint8)).float().to(self.device)
        weights = torch.from_numpy(weights).float().to(self.device)

        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            expected_q = rewards + (1 - dones) * self.gamma * next_q

        td_errors = (q_values - expected_q).detach().cpu().numpy()
        # update priorities
        self.buffer.update_priorities(indices, td_errors)

        loss = (weights * F.mse_loss(q_values, expected_q, reduction='none')).mean()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        return loss.item()

    def train(self, episodes=100, eps_start=1.0, eps_end=0.05, eps_decay=300):
        eps = eps_start
        all_rewards = []
        for ep in range(episodes):
            state = self.env.reset()
            total_r = 0.0
            done = False
            while not done:
                action = self.select_action(state, eps)
                res = self.env.step(action)
                next_state, reward, done = res.obs, res.reward, res.done
                # push with initial td_error = 1.0
                self.buffer.push(state, action, reward, next_state, done, td_error=1.0)
                state = next_state
                total_r += reward
                self.optimize()
                self.steps += 1
                if self.steps % self.target_update == 0:
                    self.target_net.load_state_dict(self.policy_net.state_dict())
                eps = max(eps_end, eps - (eps_start - eps_end) / eps_decay)
            all_rewards.append(total_r)
        return all_rewards
