import random

import numpy as np

import metaworld


def test_randomized_reset_observes_the_final_drawer_position():
    env = metaworld.ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[
        "drawer-open-v3-goal-observable"
    ](seed=10000)
    try:
        env.seeded_rand_vec = True
        env._freeze_rand_vec = False
        obs, _ = env.reset()
        # The drawer moves along y, so its handle and goal share the cabinet's x.
        cabinet_x = env.model.body("drawer").pos[0]
        np.testing.assert_allclose(obs[[4, 22]], cabinet_x)
        np.testing.assert_allclose(env.data.site("goal").xpos, obs[-3:])
        next_obs, *_ = env.step(np.zeros(4))
        np.testing.assert_allclose(next_obs[18:36], obs[:18])
    finally:
        env.close()


def test_reset_returns_same_obj_and_goal():
    benchmark = metaworld.MT50()
    env_dict = benchmark.train_classes
    tasks = benchmark.train_tasks
    initial_obj_poses = {name: [] for name in env_dict.keys()}
    goal_poses = {name: [] for name in env_dict.keys()}

    # Execute rollout for each environment in benchmark.
    for env_name, env_cls in env_dict.items():
        # Create environment and set task.
        env = env_cls()
        env_tasks = [t for t in tasks if t.env_name == env_name]
        env.set_task(random.choice(env_tasks))

        # Step through environment for a fixed number of episodes.
        for _ in range(2):
            # Reset environment and extract initial object position.
            obs, info = env.reset()
            goal = obs[-3:]
            goal_poses[env_name].append(goal)
            initial_obj_pos = obs[3:9]
            initial_obj_poses[env_name].append(initial_obj_pos)

    # Display initial object positions and find environments with non-unique positions.
    violating_envs_obs = []
    for env_name, task_initial_pos in initial_obj_poses.items():
        if len(np.unique(np.array(task_initial_pos), axis=0)) > 1 and not np.allclose(
            task_initial_pos[0], task_initial_pos[1], rtol=1e-1, atol=1e-1
        ):
            violating_envs_obs.append(env_name)
    violating_envs_goals = []
    for env_name, target_pos in goal_poses.items():
        if len(np.unique(np.array(target_pos), axis=0)) > 1 and not np.allclose(
            target_pos[0], target_pos[1], rtol=1e-2, atol=1e-3
        ):
            violating_envs_goals.append(env_name)
    assert not violating_envs_obs
    assert not violating_envs_goals
