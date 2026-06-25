from collections import deque, namedtuple
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import matplotlib.pyplot as plt

np.random.seed(1)
torch.manual_seed(1)
random.seed(1)

Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "done"))
device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
print("DEVICE: ", device)

class DQNAgent:
    def __init__(self, env, discount_factor=0.99, epsilon_start=0.9,
                 epsilon_min=0.05, epsilon_decay=0.995, learning_rate=1e-3,
                 max_memory_size=10000):
        self.device = device
        self.env = env
        self.action_size = env.action_space.n
        self.state_size = env.observation_space.shape[0]
        
        self.memory = deque(maxlen=max_memory_size)
        self.gamma = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.lr = learning_rate
        
        self._build_model()
        self.model = self.model.to(self.device)

    def _build_model(self):
        self.model = nn.Sequential(
            nn.Linear(self.state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, self.action_size)
        )
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.loss_fn = nn.MSELoss()

    def remember(self, transition):
        self.memory.append(transition)

    def choose_action(self, state):
        # state is shape (1, state_size) or just (state_size,)
        if np.random.rand() < self.epsilon:
            return random.randrange(self.action_size)
        
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32, device=self.device)
            if state_t.dim() == 1:
                state_t = state_t.unsqueeze(0)  # add batch dim
            q_values = self.model(state_t)
            return q_values.argmax(1).item()

    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return None

        minibatch = random.sample(self.memory, batch_size)
        
        states = []
        targets = []

        for s, a, r, ns, done in minibatch:
            s_t = torch.tensor(s, dtype=torch.float32, device= self.device)
            ns_t = torch.tensor(ns, dtype=torch.float32, device=self.device)
            
            if s_t.dim() == 1:
                s_t = s_t.unsqueeze(0)
            if ns_t.dim() == 1:
                ns_t = ns_t.unsqueeze(0)

            with torch.no_grad():
                next_q = self.model(ns_t)
                max_next_q = next_q.max(1, keepdim=True)[0]
                target = r + self.gamma * max_next_q * (1.0 - float(done))

            current_q = self.model(s_t)
            target_f = current_q.clone()
            target_f[0, a] = target.squeeze()

            states.append(s_t)
            targets.append(target_f)

        states_t = torch.cat(states, dim=0)
        targets_t = torch.cat(targets, dim=0)

        self.optimizer.zero_grad()
        pred = self.model(states_t)
        loss = self.loss_fn(pred, targets_t)
        loss.backward()
        self.optimizer.step()

        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return loss.item()


def plot_learning_history(rewards):
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(rewards) + 1), rewards, label='Total reward per episode')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Training History - CartPole DQN')
    plt.grid(True)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    agent = DQNAgent(env, discount_factor=0.99, epsilon_start=1.0,
                     epsilon_min=0.01, epsilon_decay=0.995, learning_rate=2e-3)

    EPISODES = 400
    BATCH_SIZE = 64
    WARMUP_STEPS = 1000   # random actions to fill memory first

    print("Filling replay memory with random actions...")
    state, _ = env.reset()
    state = np.array(state, dtype=np.float32)

    steps = 0
    while steps < WARMUP_STEPS:
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        next_state = np.array(next_state, dtype=np.float32)
        
        agent.remember(Transition(state, action, reward, next_state, done))
        
        state = next_state
        steps += 1
        if done:
            state, _ = env.reset()
            state = np.array(state, dtype=np.float32)

    print(f"Memory filled with {len(agent.memory)} transitions. Starting training...\n")

    total_rewards = []
    losses = []

    for episode in range(EPISODES):
        state, _ = env.reset()
        state = np.array(state, dtype=np.float32)
        total_reward = 0
        done = False
        step = 0

        while not done:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = np.array(next_state, dtype=np.float32)

            agent.remember(Transition(state, action, reward, next_state, done))

            total_reward += reward
            state = next_state
            step += 1

            # Train on every step after warmup (you can also do it every 4 steps)
            if len(agent.memory) >= BATCH_SIZE:
                loss = agent.replay(BATCH_SIZE)
                if loss is not None:
                    losses.append(loss)

            if done:
                total_rewards.append(total_reward)
                print(f"Episode {episode+1:4d}/{EPISODES} | "
                      f"Reward: {total_reward:4.0f} | "
                      f"Steps: {step:4d} | "
                      f"Epsilon: {agent.epsilon:.3f}")
                break

    env.close()

    # Plot results
    plot_learning_history(total_rewards)
