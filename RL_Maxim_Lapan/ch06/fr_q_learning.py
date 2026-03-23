import collections
import gymnasium as gym
from tensorboardX import SummaryWriter


ENV_NAME = 'FrozenLake-v1'
GAMMA = 0.9
ALPHA=0.2
TEST_EPISODES = 20


class Agent:

    def __init__(self):
        self.env = gym.make(ENV_NAME, render_mode='human')
        self.state = self.env.reset()
        self.values = collections.defaultdict(float)


    def sample_env(self):
        action = self.env.action_space.sample()
        old_state = self.state[0] if isinstance(self.state, tuple) else self.state
        new_state, reward, terminated, truncated, info = self.env.step(action)
        is_done = truncated or terminated
        self.state = self.env.reset() if is_done else new_state
        return old_state, action,reward,new_state


    def best_value_and_action(self, state):
        best_action, best_value = None, None
        for action in range(self.env.action_space.n):
            # something is wrong here
            # because the self.values are 0.0 by default ! there is something wrong with the code in the book
            action_value = self.values[(state, action)]
            print("action value is", action_value)
            if best_value is None or best_value < action_value:
                best_value = action_value
                best_action = action

        return best_value, best_action

    # Base equation
    def value_update(self, s, a, r, next_s):
        best_v, _ = self.best_value_and_action(next_s)
        print(best_v)
        new_v = r + GAMMA * best_v
        print("new", new_v)
        old_v = self.values[(s, a)]
        self.values[(s,a)] = old_v * (1 - ALPHA) + new_v * ALPHA
        print("after update", self.values[(s,a)])

    def play_episode(self, env):
        total_reward = 0.0
        state = env.reset()
        if isinstance(self.state, tuple):
            state = self.state[0]
        else:
            state = self.state
        while True:
            _, action = self.best_value_and_action(state)
            # The reward is not working it seems like the env is not performing any movement
            new_state, reward, terminated, truncated, info = self.env.step(action)
            print(new_state, reward, terminated, truncated, info)
            is_done = truncated or terminated
            total_reward += reward
            if is_done:
                break
            state = new_state
        print('total reward', total_reward)
        return total_reward


if __name__ == "__main__":
    test_env = gym.make(ENV_NAME)
    agent = Agent()
    writer = SummaryWriter(comment='-q-learning')

    iter_no = 0
    best_reward = 0.0
    while True:
        iter_no += 1
        s, a, r, next_s = agent.sample_env()
        agent.value_update(s, a, r, next_s)
        reward = 0.0
        for _ in range(TEST_EPISODES):
            print("hi333")
            reward += agent.play_episode(test_env)
        reward /= TEST_EPISODES
        print("reward is2", reward)
        writer.add_scalar('reward', reward,iter_no)
        if reward > best_reward:
            print("Best reward updated %.3f -> %.3f" % (best_reward, reward)) # might be wrong
            best_reward = reward
        if reward > 0.8:
            print("Solved in %d iterations!" % (iter_no))
            break

    writer.close()
    test_env.close()
