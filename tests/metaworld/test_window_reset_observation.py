import mujoco
import numpy as np
import pytest

import metaworld


@pytest.mark.parametrize("env_name", ["window-close-v3", "window-open-v3"])
def test_reset_observation_matches_simulator_state(env_name):
    benchmark = metaworld.MT1(env_name, seed=0)
    env = benchmark.train_classes[env_name]()

    for task in benchmark.train_tasks[:3]:
        env.set_task(task)
        obs, _ = env.reset()
        mujoco.mj_forward(env.model, env.data)

        np.testing.assert_allclose(obs[4:7], env._get_pos_objects(), atol=1e-6)


@pytest.mark.parametrize("env_name", ["window-close-v3", "window-open-v3"])
def test_first_step_previous_frame_holds_true_handle_position(env_name):
    benchmark = metaworld.MT1(env_name, seed=0)
    env = benchmark.train_classes[env_name]()
    env.set_task(benchmark.train_tasks[0])
    env.reset()
    mujoco.mj_forward(env.model, env.data)
    handle_position = env._get_pos_objects().copy()

    step_obs, *_ = env.step(np.zeros(env.action_space.shape))

    np.testing.assert_allclose(step_obs[22:25], handle_position, atol=1e-6)
