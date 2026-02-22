# %%
import gymnasium as gym
env = gym.make('CartPole-v1')
env.observation_space

env.action_space

env.reset()

env.step(action=0)
env.step(action=1)


