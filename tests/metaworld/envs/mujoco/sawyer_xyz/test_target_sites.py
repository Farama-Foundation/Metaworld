import numpy as np
import pytest

from metaworld import MT1


@pytest.mark.parametrize(
    "env_name,active,inactive",
    [
        ("door-lock-v3", "goal_lock", "goal_unlock"),
        ("door-unlock-v3", "goal_unlock", "goal_lock"),
        ("faucet-open-v3", "goal_open", "goal_close"),
        ("faucet-close-v3", "goal_close", "goal_open"),
    ],
)
def test_paired_target_sites(env_name, active, inactive):
    mt1 = MT1(env_name, seed=0)
    env = mt1.train_classes[env_name]()

    def check_sites(obs):
        hidden = dict(env._target_site_config)[inactive]
        np.testing.assert_allclose(env.data.site(active).xpos, obs[-3:])
        np.testing.assert_allclose(env.data.site(inactive).xpos, hidden)

    try:
        # A full reset can call reset_model twice with the same goal.
        env.set_task(mt1.train_tasks[0])
        check_sites(env.reset_model())

        env.set_task(mt1.train_tasks[1])
        obs, _ = env.reset()
        check_sites(obs)
        obs, *_ = env.step(np.zeros(4))
        check_sites(obs)
    finally:
        env.close()
