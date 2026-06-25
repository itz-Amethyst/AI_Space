from simulation.pick_place.evaluation.storage import TrajectoryStorage
from simulation.pick_place.env.pick_cube_env import PickCubeEnv
from simulation.pick_place.controllers.expert_pick_cube import ExpertController

def collect_dataset(target_transitions=50000):
    env = PickCubeEnv()
    expert = ExpertController()
    storage = TrajectoryStorage()

    transitions = 0
    episodes = 0
    obs = env.reset()

    while transitions < target_transitions:
        action = expert.get_action(obs)
        next_obs, reward, done, _ = env.step(action)
        
        storage.append(obs, action, next_obs, reward, done)
        obs = next_obs
        transitions += 1

        if done or expert.phase == 6:
            obs = env.reset()
            expert.reset()
            episodes += 1
            if episodes % 10 == 0:
                print(f"Progress: {transitions}/{target_transitions} transitions collected.")

    storage.save()
    print(f"Successfully saved {transitions} transitions across {episodes} episodes.")

if __name__ == "__main__":
    collect_dataset(50000)
