import numpy as np
import torch
import genesis as gs


def gs_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class PickCubeEnv:
    def __init__(self, num_envs, show_viewer=False, device="cuda"):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.max_episode_length = 250
        self.dt = 0.002
        self.pos_action_scale = 0.012

        gs.init(backend=gs.gpu)

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            show_viewer=show_viewer,
        )
        self.plane = self.scene.add_entity(gs.morphs.Plane())
        self.franka = self.scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))
        self.cube = self.scene.add_entity(
            gs.morphs.Box(size=(0.04, 0.04, 0.04)),
            surface=gs.surfaces.Plastic(color=(1.0, 0.2, 0.2)),
        )

        self.scene.build(n_envs=num_envs, env_spacing=(1.0, 1.0))

        joint_names = ["joint1","joint2","joint3","joint4","joint5","joint6","joint7","finger_joint1","finger_joint2"]
        self.dofs_idx = [self.franka.get_joint(n).dof_idx_local for n in joint_names]
        self.end_effector = self.franka.get_link("hand")

        self.franka.set_dofs_kp(np.array([4000]*7 + [120, 120]), self.dofs_idx)
        self.franka.set_dofs_kv(np.array([300]*7 + [30, 30]), self.dofs_idx)

        self.home_qpos = torch.tensor([0.0, -0.6, 0.0, -2.2, 0.0, 2.0, 0.8, 0.04, 0.04], device=self.device, dtype=gs.tc_float)
        self.home_ee_pos = torch.tensor([0.45, 0.0, 0.25], device=self.device)
        self.down_quat = torch.tensor([0.0, 1.0, 0.0, 0.0], device=self.device)

        self.cube_height = 0.02
        self.lift_target_height = 0.15
        self.goal_pos = torch.tensor([0.7, 0.2, 0.05], device=self.device)

        self.obs_buf = torch.zeros((num_envs, 30), device=self.device)
        self.rew_buf = torch.zeros(num_envs, device=self.device)
        self.reset_buf = torch.ones(num_envs, device=self.device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros(num_envs, device=self.device, dtype=torch.long)

        self.dof_targets = self.home_qpos.unsqueeze(0).repeat(num_envs, 1)
        self.target_ee_pos = self.home_ee_pos.unsqueeze(0).repeat(num_envs, 1)

        # Curriculum
        self.curriculum_level = 0
        self.cube_pos_range = torch.tensor([0.09, 0.09, 0.06], device=self.device)
        self._prev_dist = torch.zeros(num_envs, device=self.device) + 0.5

        self.reset_idx(torch.arange(num_envs, device=self.device))

    def reset(self):
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self._compute_observations()
        return self.obs_buf, None


    def _reset_cube(self, envs_idx):
        n = len(envs_idx)
        if n == 0: return
        base = torch.tensor([0.45, 0.0, 0.12], device=self.device)
        rand = torch.rand((n, 3), device=self.device) * 2 - 1
        pos = base + rand * self.cube_pos_range
        pos[:, 2].clamp_(0.04, 0.28)
        self.cube.set_pos(pos, envs_idx=envs_idx)
        self.cube.set_quat(torch.tensor([1.,0.,0.,0.], device=self.device).repeat(n, 1), envs_idx=envs_idx)

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0: return
        n = len(envs_idx)
        self.dof_targets[envs_idx] = self.home_qpos
        self.franka.set_dofs_position(self.home_qpos.unsqueeze(0).repeat(n, 1), self.dofs_idx, envs_idx)
        self.target_ee_pos[envs_idx] = self.home_ee_pos
        self._reset_cube(envs_idx)
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = False
        self._prev_dist[envs_idx] = 0.5

    def update_curriculum(self):
        self.curriculum_level += 1
        self.cube_pos_range += torch.tensor([0.05, 0.05, 0.03], device=self.device)
        print(f"→ [Curriculum] Level {self.curriculum_level} | Range={self.cube_pos_range.cpu().numpy()}")

    def get_mean_distance_to_cube(self):
        return torch.norm(self._rel_pos, dim=-1).mean().item() if hasattr(self, '_rel_pos') else 0.5

    def step(self, actions):
        self._last_actions = actions.clone()
        actions = torch.clamp(actions, -1.0, 1.0)

        ee_delta = actions[:, :3] * self.pos_action_scale
        self.target_ee_pos += ee_delta
        self.target_ee_pos.clamp_(torch.tensor([0.2, -0.35, 0.02], device=self.device),
                                  torch.tensor([0.7, 0.35, 0.5], device=self.device))

        target_quat = self.down_quat.unsqueeze(0).repeat(self.num_envs, 1)
        qpos = self.franka.inverse_kinematics(link=self.end_effector, pos=self.target_ee_pos, quat=target_quat)

        invalid = torch.isnan(qpos).any(dim=1)
        if invalid.any():
            self.reset_idx(invalid.nonzero(as_tuple=False).flatten())
        else:
            self.dof_targets[:, :7] = qpos[:, :7]

        grip = (actions[:, 3] > 0).float().unsqueeze(-1)
        self.dof_targets[:, 7:9] = grip * 0.04

        self.franka.control_dofs_position(self.dof_targets, self.dofs_idx)

        try:
            self.scene.step()
        except Exception:
            self.reset_idx(torch.arange(self.num_envs, device=self.device))

        self.episode_length_buf += 1
        self._compute_observations()
        self._compute_reward()
        self._check_termination()

        finished = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(finished) > 0:
            self.reset_idx(finished)

        return self.obs_buf, self.rew_buf, self.reset_buf, {}

    def _compute_observations(self):
        dof_pos = self.franka.get_dofs_position(self.dofs_idx)
        dof_vel = self.franka.get_dofs_velocity(self.dofs_idx)
        ee_pos = self.end_effector.get_pos()
        cube_pos = self.cube.get_pos()
        rel_pos = cube_pos - ee_pos

        self.obs_buf = torch.cat([dof_pos, dof_vel, ee_pos, cube_pos, rel_pos,
                                  self.goal_pos.repeat(self.num_envs, 1)], dim=-1)

        self._ee_pos = ee_pos
        self._cube_pos = cube_pos
        self._rel_pos = rel_pos

    def _compute_reward(self):
        dist = torch.norm(self._rel_pos, dim=-1)
        gripper_width = self.dof_targets[:, 7]
        lift_height = torch.clamp(self._cube_pos[:, 2] - self.cube_height, min=0.0)

        reach_reward = 25.0 * torch.exp(-3.0 * dist)

        # Progress reward
        progress = torch.clamp(self._prev_dist - dist, min=0.0)
        progress_reward = 10.0 * progress
        self._prev_dist = dist.clone()

        gripper_closed = torch.clamp(0.04 - gripper_width, min=0.0) / 0.04
        grasp_reward = (dist < 0.10).float() * gripper_closed * 15.0 + \
                       (dist < 0.05).float() * gripper_closed * 25.0

        lift_reward = lift_height * 25.0
        success = self._cube_pos[:, 2] > self.lift_target_height
        success_bonus = success.float() * 50.0

        penalty = 0.0 if self.curriculum_level <= 3 else 0.001 * torch.sum(self._last_actions**2, dim=-1)

        self.rew_buf = reach_reward + progress_reward + grasp_reward + lift_reward + success_bonus - penalty
        self.rew_buf = torch.clamp(self.rew_buf, -2.0, 120.0)
        self._success = success

    def _check_termination(self):
        self.reset_buf = (self.episode_length_buf >= self.max_episode_length) | \
                         (self._cube_pos[:, 2] < -0.05) | self._success
