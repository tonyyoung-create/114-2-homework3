import numpy as np
from dataclasses import dataclass


@dataclass
class StepResult:
    obs: np.ndarray
    reward: float
    done: bool
    info: dict


class GridWorld:
    """A tiny GridWorld matching instructor modes.

    Modes (per provided image):
    - static: all objects fixed
      Player: (0,3), Goal: (0,0), Pit: (0,1), Wall: (1,1)
    - player: Player random, other objects fixed
    - random: Player, Goal, Pit, Wall all randomized (distinct positions)

    Rules:
    - Goal: entering gives +1 and episode ends
    - Pit: entering gives -1 and episode ends
    - Wall: blocks movement (agent stays in place)
    - step limit: 50 steps
    """

    def __init__(self, size=4, mode='static', seed=None):
        self.size = size
        self.mode = mode
        self.rng = np.random.RandomState(seed)
        self.action_space = 4  # up,right,down,left
        # default object positions matching the attachment
        self.default_positions = {
            'player': (0, 3),
            'goal': (0, 0),
            'pit': (0, 1),
            'wall': (1, 1),
        }
        self.reset()

    def reset(self):
        # set fixed positions
        if self.mode == 'static':
            self.player_pos = list(self.default_positions['player'])
            self.goal_pos = list(self.default_positions['goal'])
            self.pit_pos = list(self.default_positions['pit'])
            self.wall_pos = list(self.default_positions['wall'])
        elif self.mode == 'player':
            # player random, others fixed
            self.goal_pos = list(self.default_positions['goal'])
            self.pit_pos = list(self.default_positions['pit'])
            self.wall_pos = list(self.default_positions['wall'])
            self.player_pos = list(self._random_empty_pos(exclude=[self.goal_pos, self.pit_pos, self.wall_pos]))
        else:  # random
            # randomize all distinct positions
            positions = []
            while len(positions) < 4:
                pos = (int(self.rng.randint(0, self.size)), int(self.rng.randint(0, self.size)))
                if pos not in positions:
                    positions.append(pos)
            self.player_pos, self.goal_pos, self.pit_pos, self.wall_pos = [list(p) for p in positions]

        self.steps = 0
        return self._get_obs()

    def _random_empty_pos(self, exclude=None):
        if exclude is None:
            exclude = []
        while True:
            pos = (int(self.rng.randint(0, self.size)), int(self.rng.randint(0, self.size)))
            if list(pos) not in exclude:
                return pos

    def _get_obs(self):
        obs = np.zeros((self.size, self.size), dtype=np.float32)
        # encode: player 1.0, goal 0.8, pit -0.8, wall -0.5
        obs[self.player_pos[0], self.player_pos[1]] = 1.0
        obs[self.goal_pos[0], self.goal_pos[1]] = 0.8
        obs[self.pit_pos[0], self.pit_pos[1]] = -0.8
        obs[self.wall_pos[0], self.wall_pos[1]] = -0.5
        return obs.flatten()

    def step(self, action):
        # actions: 0 up,1 right,2 down,3 left
        new_r, new_c = self.player_pos[0], self.player_pos[1]
        if action == 0:
            new_r = max(0, new_r - 1)
        elif action == 1:
            new_c = min(self.size - 1, new_c + 1)
        elif action == 2:
            new_r = min(self.size - 1, new_r + 1)
        elif action == 3:
            new_c = max(0, new_c - 1)

        # check wall: if target equals wall, block movement
        if [new_r, new_c] == self.wall_pos:
            # blocked, stay in place, small penalty
            self.steps += 1
            done = False
            reward = -0.05
            return StepResult(self._get_obs(), float(reward), done, {})

        # move
        self.player_pos = [new_r, new_c]
        self.steps += 1

        # check terminal conditions
        if self.player_pos == self.goal_pos:
            return StepResult(self._get_obs(), 1.0, True, {})
        if self.player_pos == self.pit_pos:
            return StepResult(self._get_obs(), -1.0, True, {})

        done = self.steps >= 50
        reward = -0.01
        return StepResult(self._get_obs(), float(reward), done, {})
