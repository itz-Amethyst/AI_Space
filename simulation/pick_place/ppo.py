import torch
import torch.nn as nn
import numpy as np
from torch.distributions import Normal


def orthogonal_init(module, gain=np.sqrt(2)):
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain)
        nn.init.constant_(module.bias, 0.0)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, actor_hidden_dims=(256, 256), 
                 critic_hidden_dims=(256, 256), init_std=0.15):   # ← Lowered
        super().__init__()
        
        # Actor
        actor_layers = []
        last_dim = obs_dim
        for hidden_dim in actor_hidden_dims:
            actor_layers.append(nn.Linear(last_dim, hidden_dim))
            actor_layers.append(nn.ELU())
            last_dim = hidden_dim
        actor_layers.append(nn.Linear(last_dim, action_dim))
        self.actor = nn.Sequential(*actor_layers)

        # Critic
        critic_layers = []
        last_dim = obs_dim
        for hidden_dim in critic_hidden_dims:
            critic_layers.append(nn.Linear(last_dim, hidden_dim))
            critic_layers.append(nn.ELU())
            last_dim = hidden_dim
        critic_layers.append(nn.Linear(last_dim, 1))
        self.critic = nn.Sequential(*critic_layers)

        self.log_std = nn.Parameter(torch.ones(action_dim) * np.log(init_std))
        
        self.apply(orthogonal_init)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)   # Small gain for last layer

    @property
    def action_std(self):
        return torch.exp(self.log_std)

    def get_dist(self, obs):
        mean = self.actor(obs)
        std = self.action_std.expand_as(mean)
        return Normal(mean, std)

    def act(self, obs):
        dist = self.get_dist(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.critic(obs).reshape(-1)
        return action, log_prob, value

    def act_inference(self, obs):
        return self.actor(obs)

    def evaluate_actions(self, obs, actions):
        dist = self.get_dist(obs)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        values = self.critic(obs).reshape(-1)
        return values, log_probs, entropy
