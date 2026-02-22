import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame
import time
import os
import pickle

CELL_SIZE = 100
MARGIN = 10


def get_coords(row, col, loc="center"):
    xc = (col + 1.5) * CELL_SIZE
    yc = (row + 1.5) * CELL_SIZE

    if loc == "center":
        return xc, yc

    elif loc == "interior_corners":
        half_size = CELL_SIZE // 2 - MARGIN
        xl, xr = xc - half_size, xc + half_size
        yt, yb = yc - half_size, yc + half_size
        return [(xl, yt), (xr, yt), (xr, yb), (xl, yb)]

    elif loc == "interior_triangle":
        x1, y1 = xc, yc + CELL_SIZE // 3
        x2, y2 = xc + CELL_SIZE // 3, yc - CELL_SIZE // 3
        x3, y3 = xc - CELL_SIZE // 3, yc - CELL_SIZE // 3
        return [(x1, y1), (x2, y2), (x3, y3)]


class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, num_rows=4, num_cols=6, render_mode=None, delay=0.05):
        super().__init__()

        self.num_rows = num_rows
        self.num_cols = num_cols
        self.render_mode = render_mode
        self.delay = delay

        self.action_space = spaces.Discrete(4) # top right bottom left
        self.observation_space = spaces.Discrete(num_rows * num_cols)

        self.move_defs = {
            0: lambda r, c: (max(r - 1, 0), c),
            1: lambda r, c: (r, min(c + 1, num_cols - 1)),
            2: lambda r, c: (min(r + 1, num_rows - 1), c),
            3: lambda r, c: (r, max(c - 1, 0)),
        }
        self.nA = len(self.move_defs)


        self.grid2state = {
            (r, c): r * num_cols + c
            for r in range(num_rows)
            for c in range(num_cols)
        }

        self.state2grid = {
            v: k for k, v in self.grid2state.items()
        }

        gold_cell = (num_rows // 2, num_cols - 2)
        trap_cells = [
            (gold_cell[0] + 1, gold_cell[1]),
            (gold_cell[0], gold_cell[1] - 1),
            (gold_cell[0] - 1, gold_cell[1]),
        ]

        self.gold_state = self.grid2state[gold_cell]
        self.trap_states = [self.grid2state[c] for c in trap_cells]
        self.terminal_states = [self.gold_state] + self.trap_states

        self.window = None
        self.clock = None
        self.window_size = (
            (num_cols + 2) * CELL_SIZE,
            (num_rows + 2) * CELL_SIZE,
        )

        self.agent_state = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_state = 0
        return self.agent_state, {}

    def step(self, action):
        row, col = self.state2grid[self.agent_state]
        new_row, new_col = self.move_defs[action](row, col)
        next_state = self.grid2state[(new_row, new_col)]

        terminated = False
        reward = 0.0

        if next_state in self.terminal_states:
            terminated = True
            reward = 1.0 if next_state == self.gold_state else -1.0

        self.agent_state = next_state

        return next_state, reward, terminated 

    def render(self):
        if self.render_mode is None:
            return

        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode(self.window_size)
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface(self.window_size)
        canvas.fill((255, 255, 255))

        # Draw grid
        for c in range(self.num_cols + 1):
            pygame.draw.line(
                canvas,
                (0, 0, 0),
                ((c + 1) * CELL_SIZE, CELL_SIZE),
                ((c + 1) * CELL_SIZE, (self.num_rows + 1) * CELL_SIZE),
            )

        for r in range(self.num_rows + 1):
            pygame.draw.line(
                canvas,
                (0, 0, 0),
                (CELL_SIZE, (r + 1) * CELL_SIZE),
                ((self.num_cols + 1) * CELL_SIZE, (r + 1) * CELL_SIZE),
            )

        # Draw gold
        gold_r, gold_c = self.state2grid[self.gold_state]
        pygame.draw.polygon(
            canvas,
            (230, 150, 50),
            get_coords(gold_r, gold_c, "interior_triangle"),
        )

        # Draw traps
        for trap in self.trap_states:
            r, c = self.state2grid[trap]
            center = get_coords(r, c, "center")
            pygame.draw.circle(
                canvas,
                (50, 50, 50),
                (int(center[0]), int(center[1])),
                int(0.45 * CELL_SIZE),
            )

        # Draw agent
        r, c = self.state2grid[self.agent_state]
        pygame.draw.polygon(
            canvas,
            (100, 100, 255),
            get_coords(r, c, "interior_corners"),
        )

        if self.render_mode == "human":
            self.window.blit(canvas, (0, 0))
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
            time.sleep(self.delay)

        elif self.render_mode == "rgb_array":
            return np.transpose(
                pygame.surfarray.array3d(canvas),
                axes=(1, 0, 2),
            )

    def close(self):
        if self.window:
            pygame.quit()
            self.window = None


if __name__ == "__main__":
    env = GridWorldEnv(5, 6, render_mode="human")

    obs, _ = env.reset()

    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        env.render()
        done = terminated or truncated

    env.close()
