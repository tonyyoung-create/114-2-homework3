import random
import numpy as np


class SimplePrioritizedReplay:
    """A simple prioritized replay using proportional priority without sum-tree.

    Not optimized for large buffers but sufficient for homework experiments.
    """

    def __init__(self, capacity=10000, alpha=0.6):
        self.capacity = capacity
        self.buffer = []
        self.priorities = []
        self.pos = 0
        self.alpha = alpha

    def push(self, state, action, reward, next_state, done, td_error=1.0):
        p = (abs(td_error) + 1e-6) ** self.alpha
        data = (state, action, reward, next_state, done)
        if len(self.buffer) < self.capacity:
            self.buffer.append(data)
            self.priorities.append(p)
        else:
            self.buffer[self.pos] = data
            self.priorities[self.pos] = p
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        if len(self.buffer) == 0:
            return None
        probs = np.array(self.priorities, dtype=np.float64)
        probs = probs / probs.sum()
        idx = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[i] for i in idx]
        weights = (len(self.buffer) * probs[idx]) ** (-beta)
        weights = weights / weights.max()
        states, actions, rewards, next_states, dones = map(np.array, zip(*samples))
        return states, actions, rewards, next_states, dones, idx, weights

    def update_priorities(self, indices, td_errors):
        for i, td in zip(indices, td_errors):
            self.priorities[i] = (abs(td) + 1e-6) ** self.alpha

    def __len__(self):
        return len(self.buffer)
