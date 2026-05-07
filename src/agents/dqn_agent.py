import numpy as np
import torch
import torch.nn.functional as F

from src.replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(self, env, device='cpu', variant='dqn', hidden=128,
                 lr=1e-3, gamma=0.99, buffer_size=5000, batch_size=32,
                 target_update=50):
        self.env = env
        self.device = torch.device(device)
        self.variant = variant
        obs_size = env.size * env.size
        n_actions = env.action_space
        self.obs_size = obs_size
        self.n_actions = n_actions

        from src.models.dqn import DQN, DuelingDQN

        if variant == 'dueling':
            self.policy_net = DuelingDQN(obs_size, hidden, n_actions).to(self.device)
            self.target_net = DuelingDQN(obs_size, hidden, n_actions).to(self.device)
        else:
            self.policy_net = DQN(obs_size, hidden, n_actions).to(self.device)
            self.target_net = DQN(obs_size, hidden, n_actions).to(self.device)

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.gamma = gamma
        self.buffer = ReplayBuffer(buffer_size)
        self.batch_size = batch_size
        self.target_update = target_update
        self.steps_done = 0

    def select_action(self, state, eps=0.1):
        if np.random.rand() < eps:
            return np.random.randint(0, self.n_actions)
        with torch.no_grad():
            s = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
            q = self.policy_net(s)
            return int(q.argmax().item())

    def optimize_model(self):
        if len(self.buffer) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        states = torch.from_numpy(states).float().to(self.device)
        actions = torch.from_numpy(actions).long().to(self.device)
        rewards = torch.from_numpy(rewards).float().to(self.device)
        next_states = torch.from_numpy(next_states).float().to(self.device)
        dones = torch.from_numpy(dones.astype(np.uint8)).float().to(self.device)

        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.variant == 'double':
                # actions from policy_net, values from target_net
                next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target_net(next_states).max(1)[0]
            expected_q = rewards + (1 - dones) * self.gamma * next_q

        loss = F.mse_loss(q_values, expected_q)
        self.optimizer.zero_grad()
        loss.backward()
        # small gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        return loss.item()

    def train(self, episodes=200, eps_start=1.0, eps_end=0.05, eps_decay=300):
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
                self.buffer.push(state, action, reward, next_state, done)
                state = next_state
                total_r += reward
                loss = self.optimize_model()
                self.steps_done += 1
                if self.steps_done % self.target_update == 0:
                    self.target_net.load_state_dict(self.policy_net.state_dict())
                eps = max(eps_end, eps - (eps_start - eps_end) / eps_decay)
            all_rewards.append(total_r)
        return all_rewards
