import torch

class RolloutBuffer:
    def __init__(self, num_steps, num_envs, obs_dim, action_dim, device):
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.device = device
        self.step = 0

        # Generic buffer creation to avoid repetition (DRY)
        self.buffers = {}
        self._create_buffer("obs", (num_steps, num_envs, obs_dim))
        self._create_buffer("actions", (num_steps, num_envs, action_dim))
        self._create_buffer("rewards", (num_steps, num_envs))
        self._create_buffer("dones", (num_steps, num_envs))
        self._create_buffer("values", (num_steps, num_envs))
        self._create_buffer("log_probs", (num_steps, num_envs))
        self._create_buffer("advantages", (num_steps, num_envs))
        self._create_buffer("returns", (num_steps, num_envs))

    def _create_buffer(self, name: str, shape: tuple):
        self.buffers[name] = torch.zeros(shape, device=self.device)
        setattr(self, name, self.buffers[name])

    def clear(self):
        self.step = 0

    def add(self, obs, actions, rewards, dones, values, log_probs):
        idx = self.step
        self.obs[idx].copy_(obs)
        self.actions[idx].copy_(actions)
        self.rewards[idx].copy_(rewards)
        self.dones[idx].copy_(dones.float())
        self.values[idx].copy_(values)
        self.log_probs[idx].copy_(log_probs)
        self.step += 1

    def compute_returns_and_advantages(self, last_value, gamma, gae_lambda):
        gae = torch.zeros_like(last_value)
        for t in reversed(range(self.num_steps)):
            if t == self.num_steps - 1:
                next_value = last_value
            else:
                next_value = self.values[t + 1]

            not_done = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * not_done - self.values[t]
            gae = delta + gamma * gae_lambda * not_done * gae
            self.advantages[t] = gae

        self.returns = self.advantages + self.values

    def get_batches(self, mini_batch_size):
        total_samples = self.num_steps * self.num_envs
        indices = torch.randperm(total_samples, device=self.device)

        # Flatten all tensors
        flat = {
            k: v.reshape(total_samples, -1 if v.dim() > 2 else -1)
            for k, v in self.buffers.items()
        }

        for start in range(0, total_samples, mini_batch_size):
            end = start + mini_batch_size
            batch_idx = indices[start:end]
            yield (
                flat["obs"][batch_idx],
                flat["actions"][batch_idx],
                flat["values"][batch_idx],
                flat["returns"][batch_idx],
                flat["log_probs"][batch_idx],
                flat["advantages"][batch_idx],
            )
