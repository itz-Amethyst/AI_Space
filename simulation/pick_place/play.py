import torch
import time

from simulation.pick_place.env.pick_cube_env import PickCubeEnv
from simulation.pick_place.ppo_trainer import PPOTrainer
import genesis as gs


DEVICE = "cuda"
CHECKPOINT_PATH = "checkpoints/best.pt"

NUM_ENVS = 1
OBS_DIM = 30
ACTION_DIM = 4


env = PickCubeEnv(
    num_envs=NUM_ENVS,
    show_viewer=True,
    device=DEVICE,
)

obs, _ = env.reset()
obs = obs.to(DEVICE)


trainer = PPOTrainer(
    obs_dim=OBS_DIM,
    action_dim=ACTION_DIM,
    device=DEVICE,
)

trainer.load(CHECKPOINT_PATH)

actor_critic = trainer.actor_critic

actor_critic.eval()


# with torch.no_grad():
while True:
    actions, _, _ = actor_critic.act(obs)

    obs, rewards, dones, infos = env.step(actions)

    obs = obs.to(DEVICE)

    time.sleep(0.01)

    if dones.any():
        obs, _ = env.reset()
        obs = obs.to(DEVICE)
