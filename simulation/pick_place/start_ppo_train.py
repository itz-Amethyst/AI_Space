import os
import torch
import genesis as gs

from simulation.pick_place.env.pick_cube_env import PickCubeEnv
from simulation.pick_place.ppo_trainer import PPOTrainer
from simulation.pick_place.roll_buffer import RolloutBuffer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_ENVS = 256
NUM_STEPS_PER_ROLLOUT = 180
TOTAL_UPDATES = 20000
CHECKPOINT_INTERVAL = 100

OBS_DIM = 30
ACTION_DIM = 4

env = PickCubeEnv(
    num_envs=NUM_ENVS,
    show_viewer=False,
    device=DEVICE,
)

obs, _ = env.reset()
obs = obs.to(DEVICE)

trainer = PPOTrainer(
    obs_dim=OBS_DIM,
    action_dim=ACTION_DIM,
    device=DEVICE,
    learning_rate=1.2e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_coef=0.2,
    value_coef=0.5,
    entropy_coef=0.03,
    max_grad_norm=0.5,
    num_learning_epochs=5,
    mini_batch_size=4096,
    log_dir="runs/pick_cube",
)

rollout_buffer = RolloutBuffer(
    num_steps=NUM_STEPS_PER_ROLLOUT,
    num_envs=NUM_ENVS,
    obs_dim=OBS_DIM,
    action_dim=ACTION_DIM,
    device=DEVICE,
)

episode_rewards = torch.zeros(NUM_ENVS, device=DEVICE)
reward_history = []
best_reward = -float('inf')

os.makedirs("checkpoints", exist_ok=True)

print("Training Started")
print(f"Num Envs: {NUM_ENVS} | Curriculum Start: Very Easy")

for update in range(TOTAL_UPDATES):
    rollout_buffer.clear()

    for step in range(NUM_STEPS_PER_ROLLOUT):
        with torch.no_grad():
            actions, log_probs, values = trainer.act(obs)

        next_obs, rewards, dones, infos = env.step(actions)
        next_obs = next_obs.to(DEVICE)

        rollout_buffer.add(
            obs=obs,
            actions=actions,
            rewards=rewards,
            dones=dones,
            values=values,
            log_probs=log_probs,
        )

        episode_rewards += rewards
        obs = next_obs.clone()

        finished = dones.nonzero(as_tuple=False).flatten()
        if len(finished) > 0:
            reward_history.extend(episode_rewards[finished].cpu().tolist())
            episode_rewards[finished] = 0.0

    # Compute advantages
    with torch.no_grad():
        last_value = trainer.get_last_value(obs)

    rollout_buffer.compute_returns_and_advantages(
        last_value, trainer.gamma, trainer.gae_lambda
    )

    stats = trainer.update(rollout_buffer)

    if update % 20 == 0 and env.curriculum_level < 8:
        env.update_curriculum()

    mean_dist = env.get_mean_distance_to_cube()
    mean_reward = sum(reward_history[-300:]) / max(1, len(reward_history[-300:]))

    print(
        f"[Update {update:05d}] MeanR={mean_reward:.3f} | MeanDist={mean_dist:.4f} | "
        f"Actor={stats.get('actor_loss', 0):.3f} | Critic={stats.get('critic_loss', 0):.3f} | "
        f"Ent={stats.get('entropy', 0):.3f} | Curr={env.curriculum_level}"
    )

    if mean_reward > best_reward + 0.5:
        best_reward = mean_reward
        trainer.save("checkpoints/best.pt")

    if update % CHECKPOINT_INTERVAL == 0:
        trainer.save(f"checkpoints/checkpoint_{update}.pt")

print("Training Finished!")
