"""The goal cabinet of the plate slide tasks must sit where success is scored."""

import numpy as np
import pytest

import metaworld


@pytest.mark.parametrize("env_name", ["plate-slide-v3", "plate-slide-side-v3"])
def test_goal_cabinet_follows_target(env_name):
    benchmark = metaworld.MT1(env_name, seed=0)
    env = benchmark.train_classes[env_name]()
    targets = []
    for task in benchmark.train_tasks[:5]:
        env.set_task(task)
        env.reset()
        env.step(np.zeros(4, dtype=np.float32))
        np.testing.assert_allclose(
            env.data.body("puck_goal").xpos, env._target_pos, atol=1e-9
        )
        targets.append(env._target_pos.copy())
    env.close()
    # The tasks must differ, or a cabinet that never moves would pass.
    assert np.ptp(targets, axis=0).max() > 0.01
