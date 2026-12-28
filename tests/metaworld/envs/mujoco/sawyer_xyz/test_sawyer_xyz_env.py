import copy
import pickle
import random

import numpy as np
import pytest

import metaworld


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


@pytest.mark.parametrize("env_name", ["reach-v3", "door-lock-v3"])
@pytest.mark.parametrize(
    "copy_fn",
    [copy.deepcopy, lambda env: pickle.loads(pickle.dumps(env))],
    ids=["deepcopy", "pickle"],
)
def test_copied_env_continues_like_the_original(env_name, copy_fn):
    benchmark = metaworld.MT1(env_name, seed=42)
    env = benchmark.train_classes[env_name](
        render_mode="rgb_array", camera_name="corner", width=64
    )
    env.set_task(benchmark.train_tasks[0])
    env.reset()
    action = np.array([0.3, 0.5, -0.2, 1.0], dtype=np.float32)
    for _ in range(20):
        env.step(action)

    env_copy = copy_fn(env)

    assert env_copy.action_space == env.action_space
    assert env_copy.observation_space == env.observation_space
    assert env_copy.render_mode == "rgb_array"
    for name in ("width", "height", "camera_id"):
        expected = getattr(env.mujoco_renderer, name)
        assert getattr(env_copy.mujoco_renderer, name) == expected
    for _ in range(20):
        obs, reward, _, _, info = env.step(action)
        copy_obs, copy_reward, _, _, copy_info = env_copy.step(action)
        np.testing.assert_array_equal(copy_obs, obs)
        assert copy_reward == reward
        assert copy_info == info
    np.testing.assert_array_equal(env_copy.reset()[0], env.reset()[0])


def test_copied_env_keeps_views_into_data():
    benchmark = metaworld.MT1("basketball-v3", seed=42)
    env = benchmark.train_classes["basketball-v3"]()
    env.set_task(benchmark.train_tasks[0])
    env.reset()
    env.all_positions = env.data.xpos

    env_copy = copy.deepcopy(env)

    assert np.shares_memory(env_copy._target_pos, env_copy.data.site_xpos)
    assert np.shares_memory(env_copy.init_left_pad, env_copy.data.xpos)
    np.testing.assert_array_equal(env_copy.all_positions, env.all_positions)
