import numpy as np
from simulation.pick_place.env.pick_cube_env import PickCubeEnv
from simulation.pick_place.controllers.expert_pick_cube import ExpertController


def verify_task(num_episodes=100):
    env = PickCubeEnv()
    expert = ExpertController()

    metrics = {
        "success": 0,
        "lift_heights": [],
        "times_to_grasp": [],
        "times_to_goal": [],
        "episode_lengths": []
    }

    max_steps = 500

    for _ in range(num_episodes):
        obs = env.reset()
        expert.reset()
        
        grasped_step = -1
        max_height = 0.0
        step = 0
        done = False

        while step < max_steps and not done:
            action = expert.get_action(obs)
            obs, _, done, _ = env.step(action)
            
            cube_z = obs['cube_pos'][2]
            max_height = max(max_height, cube_z)

            if expert.phase == 4 and grasped_step == -1:
                grasped_step = step

            if expert.phase == 6:
                done = True

            step += 1

        metrics["lift_heights"].append(max_height)
        metrics["episode_lengths"].append(step)
        
        if grasped_step != -1:
            metrics["times_to_grasp"].append(grasped_step)
        
        if expert.phase == 6:
            metrics["success"] += 1
            metrics["times_to_goal"].append(step)

    print(f"Success Rate:           {(metrics['success'] / num_episodes) * 100:.2f}%")
    print(f"Average Lift Height:    {np.mean(metrics['lift_heights']):.4f} m")
    print(f"Average Time to Grasp:  {np.mean(metrics['times_to_grasp']):.1f} steps" if metrics['times_to_grasp'] else "N/A")
    print(f"Average Time to Goal:   {np.mean(metrics['times_to_goal']):.1f} steps" if metrics['times_to_goal'] else "N/A")
    print(f"Average Episode Length: {np.mean(metrics['episode_lengths']):.1f} steps")

if __name__ == "__main__":
    verify_task(100)
