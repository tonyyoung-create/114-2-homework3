import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.replay_buffer import ReplayBuffer
from src.keras_model import build_keras_dqn, build_keras_dueling


class KerasDQNAgent:
    def __init__(self, env, variant='dqn', lr=1e-3, gamma=0.99,
                 buffer_size=10000, batch_size=32, target_update=50):
        self.env = env
        self.variant = variant
        self.gamma = gamma
        self.batch_size = batch_size
        self.buffer = ReplayBuffer(buffer_size)
        self.target_update = target_update

        obs_dim = env.size * env.size
        n_actions = env.action_space

        if variant == 'dueling':
            self.model = build_keras_dueling(obs_dim, n_actions)
            self.target_model = build_keras_dueling(obs_dim, n_actions)
        else:
            self.model = build_keras_dqn(obs_dim, n_actions)
            self.target_model = build_keras_dqn(obs_dim, n_actions)

        # compile with gradient clipping via optimizer
        opt = keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
        self.model.compile(optimizer=opt, loss='mse')
        self.target_model.compile(optimizer=opt, loss='mse')
        self.update_target()
        self.steps = 0

    def update_target(self):
        self.target_model.set_weights(self.model.get_weights())

    def select_action(self, state, eps=0.1):
        if np.random.rand() < eps:
            return np.random.randint(0, self.env.action_space)
        q = self.model.predict(state.reshape(1, -1), verbose=0)[0]
        return int(np.argmax(q))

    def optimize(self):
        if len(self.buffer) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        # predict Q
        q_next_online = self.model.predict(next_states, verbose=0)
        q_next_target = self.target_model.predict(next_states, verbose=0)

        if self.variant == 'double':
            next_actions = np.argmax(q_next_online, axis=1)
            next_q = q_next_target[np.arange(self.batch_size), next_actions]
        else:
            next_q = q_next_target.max(axis=1)

        targets = self.model.predict(states, verbose=0)
        for i in range(self.batch_size):
            if dones[i]:
                targets[i, actions[i]] = rewards[i]
            else:
                targets[i, actions[i]] = rewards[i] + self.gamma * next_q[i]

        history = self.model.train_on_batch(states, targets)
        return history

    def train(self, episodes=200, eps_start=1.0, eps_end=0.05, eps_decay=300):
        eps = eps_start
        rewards = []
        for ep in range(episodes):
            s = self.env.reset()
            done = False
            total_r = 0.0
            while not done:
                a = self.select_action(s, eps)
                res = self.env.step(a)
                ns, r, done = res.obs, res.reward, res.done
                self.buffer.push(s, a, r, ns, done)
                s = ns
                total_r += r
                self.optimize()
                self.steps += 1
                if self.steps % self.target_update == 0:
                    self.update_target()
                eps = max(eps_end, eps - (eps_start - eps_end) / eps_decay)
            rewards.append(total_r)
        return rewards
