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


@pytest.mark.parametrize(
    "env_name, geom_name",
    [
        ("assembly-v3", "WrenchHandle"),
        ("basketball-v3", "objGeom"),
        ("bin-picking-v3", "objGeom"),
        ("box-close-v3", "BoxHandleGeom"),
        ("button-press-topdown-v3", "btnGeom"),
        ("button-press-topdown-wall-v3", "btnGeom"),
        ("button-press-v3", "btnGeom"),
        ("button-press-wall-v3", "btnGeom"),
        ("disassemble-v3", "WrenchHandle"),
        ("drawer-open-v3", "objGeom"),
        ("hammer-v3", "HammerHandle"),
        ("lever-pull-v3", "objGeom"),
        ("pick-out-of-hole-v3", "objGeom"),
    ],
)
def test_touching_main_object(env_name, geom_name):
    benchmark = metaworld.MT1(env_name, seed=0)
    env = benchmark.train_classes[env_name]()
    env.set_task(benchmark.train_tasks[0])
    env.reset()

    assert env._get_id_main_object() == env.model.geom(geom_name).id
    # The gripper starts away from the object.
    assert not env.touching_main_object
    env.close()
