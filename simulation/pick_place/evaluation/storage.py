import zarr
import numpy as np
import os

class TrajectoryStorage:
    def __init__(self, path="data/expert_dataset.zarr"):
        self.path = path
        self.data = {
            "obs": [],
            "action": [],
            "next_obs": [],
            "reward": [],
            "done": []
        }

    def append(self, obs, action, next_obs, reward, done):
        flat_obs = np.concatenate([obs['ee_pos'], obs['cube_pos'], obs['goal_pos'], [obs['gripper_width']]])
        flat_next = np.concatenate([next_obs['ee_pos'], next_obs['cube_pos'], next_obs['goal_pos'], [next_obs['gripper_width']]])
        
        self.data["obs"].append(flat_obs)
        self.data["action"].append(action)
        self.data["next_obs"].append(flat_next)
        self.data["reward"].append(reward)
        self.data["done"].append(done)

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        root = zarr.open(self.path, mode='w')
        for key, val in self.data.items():
            root.create_dataset(key, data=np.array(val, dtype=np.float32), chunks=True)
