from simulation.pick_place.runner_mean_std import RunningMeanStd
import torch
import os
from torch.utils.tensorboard import SummaryWriter
from simulation.pick_place.ppo import ActorCritic


class PPOTrainer:
    def __init__(
        self,
        obs_dim,
        action_dim,
        device="cuda",
        actor_hidden_dims=(256, 256),
        critic_hidden_dims=(256, 256),
        learning_rate=1.2e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_coef=0.2,
        value_coef=0.5,
        entropy_coef=0.032,
        max_grad_norm=0.5,
        num_learning_epochs=5,
        mini_batch_size=4096,
        log_dir="runs",
    ):
        self.device = torch.device(device)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.num_learning_epochs = num_learning_epochs
        self.mini_batch_size = mini_batch_size

        self.actor_critic = ActorCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            actor_hidden_dims=actor_hidden_dims,
            critic_hidden_dims=critic_hidden_dims,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.actor_critic.parameters(), lr=learning_rate
        )
        self.writer = SummaryWriter(log_dir)
        self.update_step = 0

        # === OBSERVATION NORMALIZER ===
        self.obs_rms = RunningMeanStd(obs_dim, device=self.device)

    @torch.no_grad()
    def act(self, obs):
        obs_norm = self.obs_rms.normalize(obs)
        return self.actor_critic.act(obs_norm)

    @torch.no_grad()
    def get_last_value(self, obs):
        obs_norm = self.obs_rms.normalize(obs)
        return self.actor_critic.critic(obs_norm).squeeze(-1)

    def update(self, rollout_buffer):
        # Normalize advantages
        adv = rollout_buffer.advantages
        rollout_buffer.advantages.copy_((adv - adv.mean()) / (adv.std() + 1e-8))

        total_actor_loss = total_critic_loss = total_entropy = 0.0
        num_updates = 0

        for epoch in range(self.num_learning_epochs):
            for obs_b, act_b, _, ret_b, old_log_b, adv_b in rollout_buffer.get_batches(
                self.mini_batch_size
            ):
                obs_norm = self.obs_rms.normalize(obs_b)

                values, new_log_probs, entropy = self.actor_critic.evaluate_actions(
                    obs_norm, act_b
                )

                ratio = torch.exp(new_log_probs - old_log_b)
                surr1 = ratio * adv_b
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                    * adv_b
                )

                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = (ret_b - values).pow(2).mean()
                entropy_loss = entropy.mean()

                loss = (
                    actor_loss
                    + self.value_coef * critic_loss
                    - self.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.actor_critic.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy_loss.item()
                num_updates += 1

        stats = {
            "actor_loss": total_actor_loss / num_updates,
            "critic_loss": total_critic_loss / num_updates,
            "entropy": total_entropy / num_updates,
        }

        self.update_step += 1
        return stats

    # ... keep your log_training_stats and save/load methods unchanged

    def log_training_stats(
        self,
        stats,
        mean_reward,
    ):

        step = self.update_step

        self.writer.add_scalar(
            "train/mean_reward",
            mean_reward,
            step,
        )

        self.writer.add_scalar(
            "loss/actor",
            stats["actor_loss"],
            step,
        )

        self.writer.add_scalar(
            "loss/critic",
            stats["critic_loss"],
            step,
        )

        self.writer.add_scalar(
            "loss/entropy",
            stats["entropy"],
            step,
        )

        self.writer.add_scalar(
            "policy/action_std",
            self.actor_critic.action_std.mean().item(),
            step,
        )

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)

        torch.save(
            {
                "model": self.actor_critic.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "update_step": self.update_step,
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_critic.load_state_dict(checkpoint["model"])

        self.optimizer.load_state_dict(checkpoint["optimizer"])

        self.update_step = checkpoint["update_step"]
