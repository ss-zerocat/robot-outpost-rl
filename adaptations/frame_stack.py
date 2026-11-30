from collections import deque

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class FrameStack(gym.Wrapper):
    def __init__(self, env, k):
        gym.Wrapper.__init__(self, env)
        self.k = k
        self.frames = deque([], maxlen=k)

        shp = env.observation_space.shape
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(shp[0] * k,) + shp[1:],
            dtype=env.observation_space.dtype,
        )

    def reset(self, *, seed=None, options=None):
        ob, info = self.env.reset(seed=seed, options=options)

        # self.frames.clear()
        for _ in range(self.k):
            self.frames.append(ob)

        return self._get_ob(), info

    def step(self, action):
        ob, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(ob)
        return self._get_ob(), reward, terminated, truncated, info

    def _get_ob(self):
        assert len(self.frames) == self.k
        return np.concatenate(list(self.frames), axis=0)
