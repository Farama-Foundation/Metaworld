from __future__ import annotations

import random

import gymnasium as gym
import numpy as np
import numpy.typing as npt
import pytest

import metaworld  # noqa: F401
from metaworld import evaluation
from metaworld.policies import ENV_POLICY_MAP


class ScriptedPolicyAgent(evaluation.MetaLearningAgent):
    def __init__(
        self,
        envs: gym.vector.SyncVectorEnv | gym.vector.AsyncVectorEnv,
        num_rollouts: int | None = None,
        max_episode_steps: int | None = None,
    ):
        env_task_names = evaluation._get_task_names(envs)
        self.policies = [ENV_POLICY_MAP[task]() for task in env_task_names]  # type: ignore
        self.num_rollouts = num_rollouts
        self.max_episode_steps = max_episode_steps
        self.adapt_calls = 0
        self.step_calls = 0
        self.resets = 0

    def reset(self, env_mask: npt.NDArray[np.bool_]) -> None:
        self.resets += np.sum(env_mask)  # type: ignore

    def init(self) -> None:
        return

    def adapt_action(
        self, observations: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], dict[str, npt.NDArray]]:
        actions: list[npt.NDArray[np.float32]] = []
        num_envs = len(self.policies)
        for env_idx in range(num_envs):
            actions.append(self.policies[env_idx].get_action(observations[env_idx]))
        stacked_actions = np.stack(actions, axis=0, dtype=np.float64)
        return stacked_actions, {
            "log_probs": np.ones((num_envs,)),
            "means": stacked_actions,
            "stds": np.zeros((num_envs,)),
        }

    def step(self, timestep: evaluation.Timestep) -> None:
        assert "log_probs" in timestep.aux_policy_outputs
        assert "means" in timestep.aux_policy_outputs
        assert "stds" in timestep.aux_policy_outputs
        self.step_calls += 1

    def eval_action(
        self, observations: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        actions: list[npt.NDArray[np.float32]] = []
        num_envs = len(self.policies)
        for env_idx in range(num_envs):
            actions.append(self.policies[env_idx].get_action(observations[env_idx]))
        stacked_actions = np.stack(actions, axis=0, dtype=np.float64)
        return stacked_actions

    def adapt(self) -> None:
        self.adapt_calls += 1


class RemovePartialObservabilityWrapper(gym.vector.VectorWrapper):
    def get_attr(self, name):
        return self.env.get_attr(name)

    def set_attr(self, name, values):
        return self.env.set_attr(name, values)

    def call(self, name, *args, **kwargs):
        return self.env.call(name, *args, **kwargs)

    def step(self, actions):
        self.env.set_attr("_partially_observable", False)
        return super().step(actions)


def test_evaluation_visits_each_goal():
    envs = gym.make_vec(
        "Meta-World/custom-mt-envs",
        envs_list=["reach-v3", "push-v3"],
        vector_strategy="sync",
        max_episode_steps=1,
        seed=42,
    )
    goals = []

    class RecordingAgent(ScriptedPolicyAgent):
        def eval_action(self, observations):
            goals.append(observations[:, -3:].copy())
            return super().eval_action(observations)

    try:
        agent = RecordingAgent(envs)
        for episodes in (50, 51):
            goals.clear()
            _, _, _, returns = evaluation.evaluation(agent, envs, episodes)
            assert all(len(r) == episodes for r in returns.values())
            for env_goals in np.swapaxes(goals, 0, 1):
                assert len(np.unique(env_goals, axis=0)) == 50
        np.testing.assert_array_equal(goals[0], goals[-1])

        goals.clear()
        evaluation.evaluation(agent, envs, iterate_goals=False)
        for env_goals in np.swapaxes(goals, 0, 1):
            assert len(np.unique(env_goals, axis=0)) < 50
    finally:
        envs.close()


def test_metalearning_keeps_the_adaptation_goal():
    envs = gym.make_vec(
        "Meta-World/ML1-test",
        env_name="reach-v3",
        meta_batch_size=1,
        max_episode_steps=1,
        seed=42,
    )
    adaptation_goals = []
    evaluation_goals = []

    class RecordingAgent(ScriptedPolicyAgent):
        def adapt_action(self, observations):
            adaptation_goals.append(envs.get_attr("_last_rand_vec")[0].copy())
            return super().adapt_action(observations)

        def eval_action(self, observations):
            evaluation_goals.append(envs.get_attr("_last_rand_vec")[0].copy())
            return super().eval_action(observations)

    try:
        envs.reset()
        initial_goals = envs.get_attr("_last_rand_vec")
        envs.reset()
        np.testing.assert_array_equal(initial_goals, envs.get_attr("_last_rand_vec"))

        evaluation.metalearning_evaluation(
            RecordingAgent(envs),
            envs,
            num_evals=2,
            adaptation_episodes=1,
            evaluation_episodes=2,
        )
        assert len(np.unique(adaptation_goals, axis=0)) == 2
        np.testing.assert_array_equal(
            evaluation_goals, np.repeat(adaptation_goals, 2, axis=0)
        )
    finally:
        envs.close()


def test_evaluation():
    SEED = 42
    num_episodes = 50

    random.seed(SEED)
    np.random.seed(SEED)
    envs = gym.make_vec(
        "Meta-World/MT50",
        seed=SEED,
        vector_strategy="async",
    )
    try:
        agent = ScriptedPolicyAgent(envs)
        (
            mean_success_rate,
            mean_returns,
            success_rate_per_task,
            _,
        ) = evaluation.evaluation(agent, envs, num_episodes=num_episodes)
        assert isinstance(mean_returns, float)
        assert mean_success_rate >= 0.80
        assert len(success_rate_per_task) == envs.num_envs
        failing_tasks = {
            task: rate for task, rate in success_rate_per_task.items() if rate < 0.80
        }
        assert not failing_tasks, failing_tasks
    finally:
        envs.close()


# @pytest.mark.skip
@pytest.mark.parametrize("benchmark", ("ML10", "ML45"))
def test_metalearning_evaluation(benchmark):
    SEED = 42

    max_episode_steps = 300
    meta_batch_size = 10  # Number of parallel envs

    adaptation_steps = 2  # Number of adaptation iterations
    adaptation_episodes = 2  # Number of train episodes per task in meta_batch_size per adaptation iteration
    num_evals = 50  # Number of different task vectors tested for each task
    num_episodes = 1  # Number of test episodes per task vector

    random.seed(SEED)
    np.random.seed(SEED)
    envs = gym.make_vec(
        f"Meta-World/{benchmark}-test",
        seed=SEED,
        vector_strategy="async",
        meta_batch_size=meta_batch_size,
        max_episode_steps=max_episode_steps,
    )
    envs = RemovePartialObservabilityWrapper(envs)
    agent = ScriptedPolicyAgent(envs, adaptation_episodes, max_episode_steps)
    (
        mean_success_rate,
        mean_returns,
        success_rate_per_task,
    ) = evaluation.metalearning_evaluation(
        agent,
        envs,
        evaluation_episodes=num_episodes,
        adaptation_episodes=adaptation_episodes,
        adaptation_steps=adaptation_steps,
        num_evals=num_evals,
    )
    assert isinstance(mean_returns, float)
    assert mean_success_rate >= 0.80
    assert len(success_rate_per_task) == len(set(evaluation._get_task_names(envs)))
    assert np.all(np.array(list(success_rate_per_task.values())) >= 0.80)
    assert agent.adapt_calls == num_evals * adaptation_steps
    assert (
        agent.step_calls
        == num_evals * adaptation_steps * adaptation_episodes * max_episode_steps
    )
