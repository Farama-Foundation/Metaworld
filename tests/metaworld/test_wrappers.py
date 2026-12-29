from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

import metaworld  # noqa: F401
from metaworld.wrappers import OneHotWrapper, RNNBasedMetaRLWrapper


def _make_env() -> gym.Env:
    return gym.make("Meta-World/MT1", env_name="reach-v3", seed=0)


@pytest.mark.parametrize("task_select", ["pseudorandom", "random"])
def test_checkpoint_restores_selected_goal(task_select):
    """Between adaptation episodes, reset should reuse the goal at save time."""
    env = metaworld.make_mt_envs("reach-v3", seed=7, task_select=task_select)
    try:
        env.get_wrapper_attr("toggle_sample_tasks_on_reset")(False)
        sample = env.get_wrapper_attr("sample_tasks")
        first, _ = sample()
        checkpoint = env.get_checkpoint()
        second, _ = sample()
        assert not np.array_equal(first[-3:], second[-3:])

        env.load_checkpoint([checkpoint])
        restored, _ = env.reset()
        np.testing.assert_array_equal(restored[-3:], first[-3:])
        following, _ = sample()
        np.testing.assert_array_equal(following[-3:], second[-3:])
    finally:
        env.close()


@pytest.mark.parametrize("task_select", ["pseudorandom", "random"])
def test_checkpoint_before_first_task(task_select):
    env = metaworld.make_mt_envs("reach-v3", seed=7, task_select=task_select)
    try:
        env_id, checkpoint = env.get_checkpoint()
        if task_select == "random":
            # Older checkpoints only stored the tasks and RNG, not the selection.
            checkpoint.pop("current_task_idx", None)
        env.load_checkpoint([(env_id, checkpoint)])
        assert not env.unwrapped._set_task_called
        env.get_wrapper_attr("sample_tasks")()
        assert env.unwrapped._set_task_called
    finally:
        env.close()


@pytest.mark.parametrize(
    "wrap",
    [
        lambda env: OneHotWrapper(env, task_idx=0, num_tasks=10),
        lambda env: RNNBasedMetaRLWrapper(env),
    ],
    ids=["OneHotWrapper", "RNNBasedMetaRLWrapper"],
)
def test_wrapper_observation_space_keeps_dtype(wrap):
    """A wrapper must declare the dtype of the observations it hands back.

    Both wrappers built their `Box` without a dtype, which falls back to
    float32, while the Sawyer observation space is float64 and both wrappers
    concatenate float64 arrays. The declared space could not hold its own
    observations.
    """
    env = _make_env()
    wrapped = wrap(env)

    assert wrapped.observation_space.dtype == env.observation_space.dtype

    obs, _ = wrapped.reset(seed=0)
    assert np.can_cast(obs.dtype, wrapped.observation_space.dtype)

    obs, _, _, _, _ = wrapped.step(wrapped.action_space.sample())
    assert np.can_cast(obs.dtype, wrapped.observation_space.dtype)

    env.close()


def test_one_hot_wrapper_keeps_the_wrapped_bounds():
    """The bounds of the wrapped space must survive unrounded.

    Casting them to float32 moved every finite bound the environment declared.
    """
    env = _make_env()
    wrapped = OneHotWrapper(env, task_idx=0, num_tasks=10)

    env_dim = env.observation_space.shape[0]
    assert np.array_equal(
        wrapped.observation_space.low[:env_dim], env.observation_space.low
    )
    assert np.array_equal(
        wrapped.observation_space.high[:env_dim], env.observation_space.high
    )

    env.close()


def test_rnn_wrapper_observation_is_inside_its_space():
    """The recurrent observation is unbounded, so it must lie in its own space."""
    env = _make_env()
    wrapped = RNNBasedMetaRLWrapper(env)

    obs, _ = wrapped.reset(seed=0)
    assert wrapped.observation_space.contains(obs)

    obs, _, _, _, _ = wrapped.step(wrapped.action_space.sample())
    assert wrapped.observation_space.contains(obs)

    env.close()
