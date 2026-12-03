import random

import numpy as np
import pytest

from metaworld import MT1
from metaworld.policies import ENV_POLICY_MAP


@pytest.mark.parametrize("env_name", MT1.ENV_NAMES)
def test_policy(env_name):
    SEED = 42
    random.seed(SEED)
    np.random.random(SEED)

    mt1 = MT1(env_name, seed=SEED)
    env = mt1.train_classes[env_name]()
    env.seed(SEED)
    p = ENV_POLICY_MAP[env_name]()
    completed = 0
    for task in mt1.train_tasks:
        env.set_task(task)
        obs, info = env.reset()
        done = False
        count = 0
        while count < 500 and not done:
            count += 1
            a = p.get_action(obs)
            next_obs, _, trunc, termn, info = env.step(a)
            done = trunc or termn
            obs = next_obs
            if int(info["success"]) == 1:
                completed += 1
                break
    assert (float(completed) / 50) >= 0.80


def test_hand_insert_v1_reports_success_at_goal():
    env_name = "hand-insert-v3"
    seed = 42
    benchmark = MT1(env_name, seed=seed)
    policy = ENV_POLICY_MAP[env_name]()

    with benchmark.train_classes[env_name](reward_function_version="v1") as env:
        env.seed(seed)
        env.set_task(benchmark.train_tasks[0])
        obs, _ = env.reset()

        for _ in range(env.max_path_length):
            obs, _, _, _, info = env.step(policy.get_action(obs))
            distance = np.linalg.norm(obs[4:7] - obs[-3:])
            if distance <= env.TARGET_RADIUS:
                assert info["success"]
                assert info["obj_to_target"] == pytest.approx(distance)
                return

            assert not info["success"]

        pytest.fail("The scripted policy did not bring the object to its goal")
