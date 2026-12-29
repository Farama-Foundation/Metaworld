import random

import numpy as np
import pytest

import metaworld


@pytest.mark.parametrize("task", ["coffee-button", "coffee-pull", "coffee-push"])
def test_coffee_mug_velocity_reset(task):
    env_cls = metaworld.ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[
        f"{task}-v3-goal-observable"
    ]
    with env_cls(seed=42) as env:
        env.reset()
        mug = env.data.joint(env.model.body("obj").jntadr[0])
        np.testing.assert_array_equal(mug.qvel, 0)

        # Moving the mug should not change the arm, gripper or button velocities.
        env.data.qvel[:] = np.arange(1, env.model.nv + 1)
        expected = env.data.qvel.copy()
        expected[:6] = 0
        env._set_obj_xyz(mug.qpos[:3].copy())
        np.testing.assert_array_equal(env.data.qvel, expected)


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
