from typing import Optional
from collections import deque
import numpy as np
import gymnasium as gym

import pygame

#
# Coverage Path Planning (CPP) environment based on GridWorld with obstacles.
#
# The agent must visit as many free cells as possible while avoiding obstacles.
# The reward function is designed to encourage exploration of new cells and
# discourage revisiting already-visited cells.
#
# Reward function (defaults tuned for 10x10 / 20x20 with PPO + curriculum transfer):
#   - +1.0 for visiting a new (unvisited) cell
#   - -0.5 for revisiting an already-visited cell
#   - -0.05 step penalty (small; revisit/wall penalties carry the efficiency signal)
#   - -0.5 wall/obstacle bump (added on top of step penalty when the agent stays put)
#   - +20.0 terminal bonus for full coverage
#   - -2.0 truncation penalty when max_steps hit without full coverage
#
# Optional reward shaping (enabled by default, toggle with reward_shaping=False):
#   - Potential-based BFS: +/-shaping_coef (default 0.3) per step depending on whether
#     the agent moved toward or away from the nearest unvisited cell (BFS, respecting
#     obstacles). Preserves the optimal policy (Ng et al. 1999, "Policy invariance
#     under reward transformations"). The +/- 0.3 magnitude was raised from 0.1 so the
#     gradient is not dwarfed by the revisit penalty.
#   - Coverage milestones: one-time bonuses on first crossing (25%->1, 50%->2,
#     75%->3, 90%->5, 95%->7). Designed to attack end-game stagnation by giving a
#     strong "push" toward finishing the last cells. Not potential-based -- can
#     shift the optimal policy slightly in favor of higher coverage, which is
#     exactly what we want here.
#
# All scalar reward terms are constructor-parameterized so reward shaping can be
# tuned per training run without forking this file.
#
# The observation space includes:
#   - Agent's (x, y) location (normalized)
#   - Coverage ratio (proportion of free cells visited)
#   - A 3x3 matrix of neighboring cells centered on the agent,
#     where (1,1) is the agent's position and each cell is:
#       0 = free (not yet visited), 1 = obstacle or wall (including out-of-bounds),
#       2 = already visited position.
#     Cells outside the grid boundaries are treated as walls (1).
#
# The episode ends when all free cells are visited or max steps is reached.
#

class GridWorldCPPEnv(gym.Env):

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None, size: int = 5, obs_quantity: int = 3, max_steps: int = 200,
                 reward_shaping: bool = True, shaping_coef: float = 0.3, 
                 milestone_rewards: bool = True,
                 step_penalty: float = -0.05, revisit_penalty: float = -0.5,
                 wall_penalty: float = -0.5, new_cell_reward: float = 1.0,
                 full_coverage_bonus: float = 20.0, truncation_penalty: float = -2.0):
        self.size = size
        self.window_size = 512
        self.obs_quantity = obs_quantity
        self.obstacles_locations = []
        self.count_steps = 0
        self.max_steps = max_steps
        self.reward_shaping = reward_shaping
        self.shaping_coef = shaping_coef
        self.milestone_rewards = milestone_rewards
        self.step_penalty = step_penalty
        self.revisit_penalty = revisit_penalty
        self.wall_penalty = wall_penalty
        self.new_cell_reward = new_cell_reward
        self.full_coverage_bonus = full_coverage_bonus
        self.truncation_penalty = truncation_penalty
        # (threshold, bonus) pairs; paid once on first crossing per episode.
        self._milestones = [(0.25, 1.0), (0.5, 2.0), (0.75, 3.0), (0.9, 5.0), (0.95, 7.0), (0.99, 10.0)]
        self._obstacle_set: set = set()  # cached for fast BFS lookups

        # Track visited cells
        self.visited = set()

        self._agent_location = np.array([-1, -1], dtype=int)
        self._neighbors = np.zeros((3, 3), dtype=int)  # 3x3 matrix centered on agent

        # Observation: Dict with agent info (x, y, coverage) and 3x3 neighbor matrix
        self.observation_space = gym.spaces.Dict({
            "agent": gym.spaces.Box(
                low=np.array([0.0, 0.0, 0.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32
            ),
            "neighbors": gym.spaces.Box(
                low=np.zeros((3, 3), dtype=np.float32),
                high=np.full((3, 3), 2.0, dtype=np.float32),
                dtype=np.float32
            ),
        })

        # 4 actions: right, up, left, down
        self.action_space = gym.spaces.Discrete(4)
        self._action_to_direction = {
            0: np.array([1, 0]),   # right
            1: np.array([0, -1]),  # up
            2: np.array([-1, 0]),  # left
            3: np.array([0, 1]),   # down
        }

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        self.window = None
        self.clock = None

    @property
    def total_free_cells(self):
        return self.size * self.size - len(self.obstacles_locations)

    @property
    def coverage_ratio(self):
        return len(self.visited) / self.total_free_cells if self.total_free_cells > 0 else 1.0

    def _get_obs(self):
        return {
            "agent": np.array([
                self._agent_location[0] / self.size,
                self._agent_location[1] / self.size,
                self.coverage_ratio,
            ], dtype=np.float32),
            "neighbors": self._neighbors.astype(np.float32),
        }

    def _get_info(self):
        return {
            "coverage": self.coverage_ratio,
            "visited_cells": len(self.visited),
            "total_free_cells": self.total_free_cells,
            "steps": self.count_steps,
            "size": self.size,
        }

    def set_neighbors(self, obstacles_locations):
        # Create a 3x3 matrix centered on the agent's location.
        # Row index i corresponds to agent_y + (i-1), col index j to agent_x + (j-1).
        # 0 = free (not yet visited), 1 = obstacle or wall (out-of-bounds), 2 = already visited.
        matrix = np.zeros((3, 3), dtype=int)
        for i in range(3):
            for j in range(3):
                nx = self._agent_location[0] + (j - 1)
                ny = self._agent_location[1] + (i - 1)
                neighbor = np.array([nx, ny])
                if not (0 <= nx < self.size and 0 <= ny < self.size):
                    matrix[i][j] = 1
                elif any(np.array_equal(neighbor, loc) for loc in obstacles_locations):
                    matrix[i][j] = 1
                elif (nx, ny) in self.visited:
                    matrix[i][j] = 2
        self._neighbors = matrix

    def _nearest_unvisited_distance(self, start_pos):
        # BFS from start_pos to the closest unvisited free cell.
        # Returns the number of steps; float('inf') if none reachable.
        if len(self.visited) >= self.total_free_cells:
            return 0
        sx, sy = int(start_pos[0]), int(start_pos[1])
        seen = {(sx, sy)}
        queue = deque([(sx, sy, 0)])
        while queue:
            x, y, d = queue.popleft()
            if (x, y) not in self.visited and (x, y) not in self._obstacle_set:
                return d
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.size and 0 <= ny < self.size and (nx, ny) not in seen and (nx, ny) not in self._obstacle_set:
                    seen.add((nx, ny))
                    queue.append((nx, ny, d + 1))
        return float('inf')

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.count_steps = 0
        self.obstacles_locations = []
        self.visited = set()

        # Place agent randomly
        self._agent_location = self.np_random.integers(0, self.size, size=2, dtype=int)

        # Place obstacles
        for _ in range(self.obs_quantity):
            obstacle_location = self._agent_location.copy()
            while (np.array_equal(obstacle_location, self._agent_location) or
                   any(np.array_equal(obstacle_location, loc) for loc in self.obstacles_locations)):
                obstacle_location = self.np_random.integers(0, self.size, size=2, dtype=int)
            self.obstacles_locations.append(obstacle_location)

        # Mark starting position as visited
        self.visited.add(tuple(self._agent_location))

        # Cache obstacles as a tuple-set for O(1) BFS lookups
        self._obstacle_set = {tuple(loc) for loc in self.obstacles_locations}

        self.set_neighbors(self.obstacles_locations)

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):
        direction = self._action_to_direction[action]
        old_location = self._agent_location.copy()

        # Snapshot of distance to nearest unvisited cell BEFORE the move
        # (used by potential-based reward shaping below).
        old_dist = self._nearest_unvisited_distance(old_location) if self.reward_shaping else None

        # Snapshot of coverage BEFORE the move (used by milestone rewards below).
        old_coverage = self.coverage_ratio

        # Move agent (clip to grid bounds)
        self._agent_location = np.clip(
            self._agent_location + direction, 0, self.size - 1
        )

        # If the agent hits an obstacle, stay in place
        if any(np.array_equal(self._agent_location, loc) for loc in self.obstacles_locations):
            self._agent_location = old_location

        self.set_neighbors(self.obstacles_locations)
        self.count_steps += 1

        # --- CPP Reward Function ---
        current_pos = tuple(self._agent_location)
        is_new_cell = current_pos not in self.visited
        stayed_in_place = np.array_equal(self._agent_location, old_location)

        reward = self.step_penalty

        if stayed_in_place:
            reward += self.wall_penalty
        elif is_new_cell:
            reward += self.new_cell_reward
            self.visited.add(current_pos)
        else:
            reward += self.revisit_penalty

        if self.reward_shaping:
            new_dist = self._nearest_unvisited_distance(self._agent_location)
            if old_dist != float('inf') and new_dist != float('inf'):
                reward += self.shaping_coef * (old_dist - new_dist)


        if self.milestone_rewards and is_new_cell:
            new_coverage = self.coverage_ratio
            for threshold, bonus in self._milestones:
                if old_coverage < threshold <= new_coverage:
                    reward += bonus

        full_coverage = len(self.visited) >= self.total_free_cells
        terminated = full_coverage

        if full_coverage:
            reward += self.full_coverage_bonus

        if self.count_steps >= self.max_steps and not terminated:
            truncated = True
            reward += self.truncation_penalty
        else:
            truncated = False

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode(
                (self.window_size, self.window_size)
            )
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        pix_square_size = self.window_size / self.size

        # Draw visited cells in light green
        for cell in self.visited:
            cell_arr = np.array(cell)
            pygame.draw.rect(
                canvas,
                (144, 238, 144),  # light green
                pygame.Rect(
                    pix_square_size * cell_arr,
                    (pix_square_size, pix_square_size),
                ),
            )

        # Draw obstacles in black
        for obs in self.obstacles_locations:
            pygame.draw.rect(
                canvas,
                (0, 0, 0),
                pygame.Rect(
                    pix_square_size * obs,
                    (pix_square_size, pix_square_size),
                ),
            )

        # Draw agent as blue circle
        pygame.draw.circle(
            canvas,
            (0, 0, 255),
            (self._agent_location + 0.5) * pix_square_size,
            pix_square_size / 3,
        )

        # Draw coverage info text
        font = pygame.font.SysFont(None, 24)
        coverage_text = font.render(
            f"Coverage: {self.coverage_ratio:.1%} | Steps: {self.count_steps}",
            True, (0, 0, 0)
        )
        canvas.blit(coverage_text, (5, 5))

        # Draw gridlines
        for x in range(self.size + 1):
            pygame.draw.line(canvas, 0, (0, pix_square_size * x),
                             (self.window_size, pix_square_size * x), width=3)
            pygame.draw.line(canvas, 0, (pix_square_size * x, 0),
                             (pix_square_size * x, self.window_size), width=3)

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
