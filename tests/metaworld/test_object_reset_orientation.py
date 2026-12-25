import numpy as np
import pytest

import metaworld


@pytest.mark.parametrize("env_name", ("disassemble-v3", "box-close-v3"))
def test_reset_restores_object_orientation(env_name):
    """A task sets the object's position, its orientation comes from the model."""
    benchmark = metaworld.MT1(env_name, seed=0)
    env = benchmark.train_classes[env_name]()

    quats = []
    for task in benchmark.train_tasks:
        env.set_task(task)
        env.reset()
        quats.append(env.data.qpos[12:16].copy())
    model_quat = env.model.qpos0[12:16]
    env.close()

    np.testing.assert_allclose(quats, np.tile(model_quat, (50, 1)), atol=1e-3)
