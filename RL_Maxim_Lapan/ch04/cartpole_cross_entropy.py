import gymnasium as gym
import torch
from collections import namedtuple
from tensorboardX import SummaryWriter
import torch.nn as nn



HIDDEN_SIZE = 128
BATCH_SIZE = 16
PERCENTILE = 70

Episode = namedtuple('Episode', field_names=['reward', 'steps'])
EpisodeStep = namedtuple('EpisodeStep', field_names=['observation', 'action'])

class Net(nn.Module):
    def __init__(self,obs_size, hidden_size, n_actions):
        super(Net, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions)
        )

    def forward(self,x):
        return self.net(x)


if __name__ == "__main__":
    from RL_Maxim_Lapan.ch04.helper import filter_batch
    from RL_Maxim_Lapan.ch04.helper import iterate_batches
    env = gym.make('CartPole-v1', render_mode='human')
    # Uncomment for Visual monitoring
    # env = gym.wrappers.Monitor(env, directory='mon', force=True)
    obs_size = env.observation_space.shape[0]
    n_actions = env.action_space.n

    net = Net(obs_size, HIDDEN_SIZE, n_actions)
    loss_fn = nn.CrossEntropyLoss()
    optimizer =  torch.optim.Adam(params=net.parameters(), lr=0.01)
    writer = SummaryWriter(comment='-cartpole')

    for iter_no, batch in enumerate(iterate_batches(env, net,BATCH_SIZE)):
        obs_v, acts_v, reward_b, reward_m = filter_batch(batch, PERCENTILE)
        optimizer.zero_grad()
        action_score_v = net(obs_v)
        loss_v = loss_fn(action_score_v, acts_v)
        loss_v.backward()
        optimizer.step()

        print("%d: loss=%.3f, reward_mean=%.1f, rw_bound=%.1f" % (iter_no, loss_v.item(), reward_m, reward_b))
        writer.add_scalar('loss', loss_v.item(), iter_no)
        writer.add_scalar('reward_bound', reward_b, iter_no)
        writer.add_scalar('reward_mean', reward_m, iter_no)

        if reward_m > 199:
            print("Problem Solved!")
            break

    writer.close()
    env.close()
