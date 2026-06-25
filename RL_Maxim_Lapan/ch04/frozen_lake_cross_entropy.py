import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from collections import namedtuple
from tensorboardX import SummaryWriter

class DiscreteOneHotWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        assert isinstance(env.observation_space, gym.spaces.Discrete)
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(env.observation_space.n,), dtype=np.float32
        )

    def observation(self, observation):
        res = np.zeros(self.observation_space.shape, dtype=np.float32)
        res[observation] = 1.0
        return res

HIDDEN_SIZE = 128
BATCH_SIZE = 100
PERCENTILE = 70

Episode = namedtuple('Episode', ['reward', 'steps'])
EpisodeStep = namedtuple('EpisodeStep', ['observation', 'action'])


class Net(nn.Module):
    def __init__(self, obs_size, hidden_size, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions)
        )

    def forward(self, x):
        return self.net(x)


def filter_batch_frozen_lake(batch, percentile):
    """Filter episodes that are above the reward percentile"""
    rewards = list(map(lambda s: s.reward, batch))
    reward_bound = np.percentile(rewards, percentile)

    reward_mean = float(np.mean(rewards))

    train_obs = []
    train_act = []
    for episode in batch:
        if episode.reward < reward_bound:
            continue
        train_obs.extend([step.observation for step in episode.steps])
        train_act.extend([step.action for step in episode.steps])

    return batch, train_obs, train_act, reward_bound, reward_mean


def iterate_batches(env, net, batch_size):
    """Generate batches of episodes"""
    batch = []
    episode_steps = []
    episode_reward = 0.0

    obs, _ = env.reset()
    softmax = nn.Softmax(dim=1)

    while True:
        obs_v = torch.FloatTensor([obs])
        action_scores = net(obs_v)
        action_probs = softmax(action_scores)
        action = np.random.choice(len(action_probs[0]), p=action_probs.data.numpy()[0])

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        episode_steps.append(EpisodeStep(observation=obs, action=action))
        episode_reward += reward

        if done:
            batch.append(Episode(reward=episode_reward, steps=episode_steps))
            if len(batch) == batch_size:
                yield batch
                batch = []
            episode_steps = []
            episode_reward = 0.0
            obs, _ = env.reset()
        else:
            obs = next_obs


if __name__ == "__main__":
    env = gym.make("FrozenLake-v1", is_slippery=False, render_mode=None)
    env = DiscreteOneHotWrapper(env)

    obs_size = env.observation_space.shape[0]
    n_actions = env.action_space.n

    net = Net(obs_size, HIDDEN_SIZE, n_actions)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.1)

    writer = SummaryWriter(comment="-frozen-lake")

    for iter_no, batch in enumerate(iterate_batches(env, net, BATCH_SIZE)):
        full_batch, obs, acts, reward_bound, reward_mean = filter_batch_frozen_lake(batch, PERCENTILE)

        if not obs:  # No good episodes in this batch
            continue

        obs_v = torch.FloatTensor(obs)
        acts_v = torch.LongTensor(acts)

        optimizer.zero_grad()
        action_scores = net(obs_v)
        loss = loss_fn(action_scores, acts_v)
        loss.backward()
        optimizer.step()

        print(f"{iter_no:4d}: loss={loss.item():.3f}, "
              f"reward_mean={reward_mean:.2f}, reward_bound={reward_bound:.2f}")

        writer.add_scalar('loss', loss.item(), iter_no)
        writer.add_scalar('reward_mean', reward_mean, iter_no)
        writer.add_scalar('reward_bound', reward_bound, iter_no)

        if reward_mean > 0.8:
            print("Problem Solved!")
            break

    writer.close()
    env.close()