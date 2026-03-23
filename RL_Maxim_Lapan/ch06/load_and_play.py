import gym
import time
import argparse
import numpy as np
import torch
import collections
from RL_Maxim_Lapan.ch06.lib import wrappers
from RL_Maxim_Lapan.ch06.dqn_model import DQN

DEFAULT_ENV_NAME = "PongNoFrameskip-v4"
FPS = 25

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", required=True, help="Model file to load")
    parser.add_argument(
        "-e",
        "--env",
        default=DEFAULT_ENV_NAME,
        help="Environment name to use, default=" + DEFAULT_ENV_NAME,
    )
    parser.add_argument("-r", "--record", help="Directory for video")
    parser.add_argument(
        "--no-vis",
        default=True,
        dest="vis",
        help="Disable visualization",
        action="store_false",
    )
    args = parser.parse_args()

    env = wrappers.make_env(args.env)
    if args.record:
        env = gym.wrappers.Monitor(env, args.record)
    net = DQN(env.observation_space.shape, env.action_space.n)
    # Map_location is used to move the loaded tensor locations from GPU to CPU, if you demand to load the model on GPU, remove this part
    state = torch.load(args.model, map_location=lambda stg, _: stg)
    net.load_state_dict(state)
    state = env.reset()
    total_reward = 0.0
    c = collections.Counter()

    while True:
        start_ts = time.time()

        if args.vis:
            env.render()

        state_v = torch.tensor(np.array([state], copy=False))
        q_vals = net(state_v).data.numpy()[0]
        action = np.argmax(q_vals)
        c[action] += 1

        new_state, reward, terminated, truncated, info = env.step(action)
        is_done = truncated or terminated
        total_reward += reward
        if is_done:
            break
        if args.vis:
            delta = 1 / FPS - (time.time() - start_ts)
            if delta > 0:
                time.sleep(delta)
    print(f"Total Reward: {total_reward}.2f", total_reward)
    print("Action counts: ", c)
    if args.record:
        env.close()
