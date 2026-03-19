from numpy import isin
from RL_Maxim_Lapan.ch04.cartpole_cross_entropy import EpisodeStep, Episode
import numpy as np
import torch
import torch.nn as nn

def iterate_batches(env, net, batch_size):
    batch = []
    episode_reward = 0.0
    episode_steps = []
    obs, info = env.reset()
    sm = nn.Softmax(dim=1)
    # print(f"Current obs before tensor conversion: {obs}")
    # print(f"Type of obs: {type(obs)}")
    # if isinstance(obs, np.ndarray):
    #     print(f"Shape of obs: {obs.shape}")
    # else:
    #     print("obs is not a numpy array, cannot print shape.")
    while True:
        if isinstance(obs, tuple):
            obs = obs[0]
        obs_v = torch.FloatTensor([obs])
        # if obs_v.dim() == 1:
        #     obs_v = obs_v.unsqueeze(0) # Makes it (1, 4)
        act_probs_v = sm(net(obs_v))
        act_probs = act_probs_v.data.numpy()[0]

        action = np.random.choice(len(act_probs), p=act_probs)
        # print('action is', action)
        next_obs, reward, terminated, truncated, info = env.step(action)
        # print(next_obs, reward, terminated, truncated, info)

        is_done = terminated or truncated

        episode_reward += reward
        step = EpisodeStep(observation = obs, action=action)
        episode_steps.append(step)

        if is_done:
            e = Episode(reward=episode_reward, steps=episode_steps)
            batch.append(e)
            episode_reward = 0.0
            episode_steps = []
            next_obs = env.reset()

            if len(batch) == batch_size:
                yield batch
                batch = []
        obs = next_obs

def filter_batch(batch, percentile):
    rewards = list(map(lambda s: s.reward, batch))
    reward_bound = np.percentile(rewards, percentile)
    reward_mean = float(np.mean(rewards))

    train_obs = []
    train_act = []
    for reward, steps in batch:
        if reward < reward_bound:
            continue
        train_obs.extend(map(lambda step: step.observation, steps))
        train_act.extend(map(lambda step: step.action, steps))

    train_obs_v = torch.tensor(train_obs, dtype=torch.float32)
    train_act_v = torch.LongTensor(train_act)
    return train_obs_v, train_act_v, reward_bound, reward_mean

def filter_batch_frozen_lake(batch, percentile):
    filter_fun = lambda s: s.reward * (GAMMA ** len(s.steps))
    disc_rewards = list(map(filter_fun, batch))
    reward_bound = np.percentile(disc_rewards, percentile)

    train_obs = []
    train_act = []
    elite_batch = []
    for example, discounted_reward in zip(batch, disc_rewards):
        if discounted_reward > reward_bound:
            train_obs.extend(map(lambda step: step.observation, example.steps))
            train_act.extend(map(lambda step: step.action, example.steps))
            elite_batch.append(example)

    return elite_batch, train_obs, train_act, reward_bound
