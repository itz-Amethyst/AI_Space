import numpy as np

class ExpertController:
    def __init__(self):
        self.hover_height = 0.15
        self.lift_height = 0.20
        self.threshold = 0.02
        self.gripper_open = 0.08
        self.gripper_closed = 0.0
        self.reset()

    def reset(self):
        self.phase = 1

    def _to_numpy(self, val):
        if hasattr(val, 'cpu'):
            return val.cpu().numpy()
        elif hasattr(val, 'numpy'):
            return val.numpy()
        return np.array(val)

    def get_action(self, obs):
        # Extract and cast defensively
        ee_pos = self._to_numpy(obs['ee_pos']).flatten()
        cube_pos = self._to_numpy(obs['cube_pos']).flatten()
        goal_pos = self._to_numpy(obs['goal_pos']).flatten()
        gripper = float(self._to_numpy(obs['gripper_width']))

        target_pos = ee_pos.copy()
        target_gripper = self.gripper_open

        if self.phase == 1:
            target_pos = cube_pos + np.array([0, 0, self.hover_height])
            if np.linalg.norm(ee_pos - target_pos) < self.threshold:
                self.phase = 2

        elif self.phase == 2:
            target_pos = cube_pos
            if np.linalg.norm(ee_pos - target_pos) < self.threshold:
                self.phase = 3

        elif self.phase == 3:
            target_pos = cube_pos
            target_gripper = self.gripper_closed
            if gripper < 0.01 or np.abs(gripper - self.gripper_closed) < 0.01:
                self.phase = 4

        elif self.phase == 4:
            target_pos = cube_pos + np.array([0, 0, self.lift_height])
            target_gripper = self.gripper_closed
            if cube_pos[2] > (self.lift_height - 0.02):
                self.phase = 5

        elif self.phase == 5:
            target_pos = goal_pos + np.array([0, 0, self.lift_height])
            target_gripper = self.gripper_closed
            if np.linalg.norm(ee_pos[:2] - target_pos[:2]) < self.threshold:
                self.phase = 6

        elif self.phase == 6:
            target_pos = goal_pos + np.array([0, 0, self.lift_height])
            target_gripper = self.gripper_open
            if gripper > (self.gripper_open - 0.01):
                pass 

        return np.array([target_pos[0], target_pos[1], target_pos[2], target_gripper])
