[![Python](https://img.shields.io/pypi/pyversions/metaworld.svg)](https://pypi.org/project/metaworld/)
[![PyPI version](https://img.shields.io/pypi/v/metaworld.svg)](https://pypi.org/project/metaworld/)
[![Tests](https://img.shields.io/github/actions/workflow/status/Farama-Foundation/Metaworld/build.yml?branch=main&label=tests)](https://github.com/Farama-Foundation/Metaworld/actions/workflows/build.yml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

<p align="center">
  <a href="https://metaworld.farama.org/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/_static/img/metaworld-text-transparent-white.png">
      <source media="(prefers-color-scheme: light)" srcset="docs/_static/img/metaworld-text-transparent.png">
      <img alt="Meta-World" src="https://raw.githubusercontent.com/Farama-Foundation/Metaworld/main/docs/_static/img/metaworld-text-transparent.png" width="500px">
    </picture>
  </a>
</p>

Meta-World is a benchmark for multi-task and meta-reinforcement learning across 50 robotic manipulation tasks. Its [Gymnasium](https://gymnasium.farama.org/) environments let you evaluate how well a policy transfers to new tasks and goals.

[Documentation](https://metaworld.farama.org/) · [PyPI](https://pypi.org/project/metaworld/) · [arXiv](https://arxiv.org/pdf/2505.11289) · [Contributing](CONTRIBUTING.md) · [Issues](https://github.com/Farama-Foundation/Metaworld/issues) · [Farama Discord](https://discord.gg/PfR7a79FpQ)

## Installation

To install Meta-World, use `pip install metaworld`

## API

The Meta-World API follows the [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) API for environment creation and environment interactions.

To create a benchmark and interact with it:

```python
import gymnasium as gym
import metaworld


env = gym.make("Meta-World/MT1", env_name="reach-v3")

observation, info = env.reset()
for _ in range(500):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        observation, info = env.reset()

env.close()
```

## Available Benchmarks

### Multi-Task Benchmarks
The MT1, MT10, MT25, and MT50 benchmarks are the Multi-Task Benchmarks. These benchmarks are used to learn a multi-task policy that can learn 1, 10, 25, or 50 training tasks simultaneously. MT1 benchmarks can be created with any of the 50 tasks available in Meta-World.
In the MT10, MT25, and MT50 benchmarks, the observations returned by the benchmark will come with one-hot task IDs appended to the state.

### Meta-Learning Benchmarks
Meta-World provides four meta-reinforcement learning benchmarks: ML1, ML10, ML25, and ML45. The ML1 benchmark can be used with any of the 50 tasks available in Meta-World.
The ML1 benchmark tests for few-shot adaptation to goal variations within a single task. ML10, ML25, and ML45 test few-shot adaptation to new tasks. ML10, ML25, and ML45 have 10, 25, and 45 training tasks respectively, each with 5 test tasks.

## Creating Multi-Task Benchmarks

### MT1
```python
import gymnasium as gym
import metaworld

seed = 42 # for reproducibility

env = gym.make('Meta-World/MT1', env_name='reach-v3', seed=seed) # MT1 with the reach environment

obs, info = env.reset()

a = env.action_space.sample() # randomly sample an action
obs, reward, terminated, truncated, info = env.step(a) # apply the randomly sampled action
```

### MT10
MT10 has two different versions that can be returned by `gym.make_vec`. The first version is the synchronous version of the benchmark where all environments are contained within the same process.
For users with limited compute resources, the synchronous option needs the least resources.
```python
import gymnasium as gym
import metaworld

seed = 42

envs = gym.make_vec('Meta-World/MT10', vector_strategy='sync', seed=seed) # this returns a Synchronous Vector Environment with 10 environments

obs, info = envs.reset() # reset all 10 environments

a = envs.action_space.sample() # sample an action for each environment

obs, reward, terminated, truncated, info = envs.step(a) # step all 10 environments
```
Alternatively, for users with more compute we also provide the asynchronous version of the MT10 benchmark where each environment is isolated in its own process and must use inter-process messaging via pipes to communicate.

```python
envs = gym.make_vec('Meta-World/MT10', vector_strategy='async', seed=seed) # this returns an Asynchronous Vector Environment with 10 environments
```

### MT50
MT50 also contains two different versions, a synchronous and an asynchronous version, of the environments.
```python
import gymnasium as gym
import metaworld

seed = 42

envs = gym.make_vec('Meta-World/MT50', vector_strategy='sync', seed=seed) # this returns a Synchronous Vector Environment with 50 environments

obs, info = envs.reset() # reset all 50 environments

a = envs.action_space.sample() # sample an action for each environment

obs, reward, terminated, truncated, info = envs.step(a) # step all 50 environments
```

```python
envs = gym.make_vec('Meta-World/MT50', vector_strategy='async', seed=seed) # this returns an Asynchronous Vector Environment with 50 environments
```

## Meta-Learning Benchmarks
Each Meta-reinforcement learning benchmark has training and testing environments. These environments must be created separately as follows.

### ML1
```python
import gymnasium as gym
import metaworld

seed = 42


# ML1 is a vector environment, so it is created with gym.make_vec.
# meta_batch_size is the number of sub-environments and must split the task's goals evenly.
train_envs = gym.make_vec('Meta-World/ML1-train', env_name='reach-v3', meta_batch_size=10, seed=seed)
test_envs = gym.make_vec('Meta-World/ML1-test', env_name='reach-v3', meta_batch_size=10, seed=seed)

# training procedure use train_envs
# testing procedure use test_envs

```


### ML10
Similar to the Multi-Task benchmarks, the ML10, ML25, and ML45 environments can be run in synchronous or asynchronous modes.


```python
import gymnasium as gym
import metaworld

seed = 42

train_envs = gym.make_vec('Meta-World/ML10-train', vector_strategy='sync', seed=seed) # or vector_strategy='async'
# 40 test goals for each of the 5 test tasks
test_envs = gym.make_vec('Meta-World/ML10-test', vector_strategy='sync', seed=seed, total_tasks_per_cls=40) # or vector_strategy='async'
```


### ML45
```python
import gymnasium as gym
import metaworld

seed = 42

# meta_batch_size must be a multiple of the number of tasks (45 train tasks, 5 test tasks)
train_envs = gym.make_vec('Meta-World/ML45-train', vector_strategy='sync', seed=seed, meta_batch_size=45, total_tasks_per_cls=45) # or vector_strategy='async'
test_envs = gym.make_vec('Meta-World/ML45-test', vector_strategy='sync', seed=seed, meta_batch_size=45, total_tasks_per_cls=45) # or vector_strategy='async'
```

## Custom Benchmarks
Finally, we also provide support for creating custom benchmarks by combining any number of Meta-World environments.

The prefix 'mt' will return environments that are goal observable for Multi-Task reinforcement learning, while the prefix 'ml' will return environments that are partially observable for Meta-reinforcement learning.
Like the included MT and ML benchmarks, these environments can also be run in synchronous or asynchronous mode.
In order to create a custom benchmark, the user must provide a list of environment names with the suffix '-v3'.
A custom multi-task benchmark takes one list (`envs_list`), while a custom meta-learning benchmark takes separate `train_envs` and `test_envs` lists that must not share any task.

```python
import gymnasium as gym
import metaworld

seed = 42

envs = gym.make_vec('Meta-World/custom-mt-envs',vector_strategy='sync', envs_list=['reach-v3', 'push-v3', 'pick-place-v3'], seed=seed) # or vector_strategy='async'
envs = gym.make_vec('Meta-World/custom-ml-envs',vector_strategy='sync', train_envs=['reach-v3', 'push-v3'], test_envs=['pick-place-v3'], seed=seed) # or vector_strategy='async'
```

## Development Roadmap

We have a roadmap for future development work for Meta-World available here: https://github.com/Farama-Foundation/Metaworld/issues/500

## Benchmark Code

Code for producing results found in the paper can be found at: https://github.com/rainx0r/metaworld-algorithms

## Citation

You can cite Meta-World using our related paper (https://openreview.net/forum?id=1de3azE606) as:

```
@inproceedings{
mclean2025metaworld,
title={Meta-World+: An Improved, Standardized, {RL} Benchmark},
author={Reginald McLean and Evangelos Chatzaroulas and Luc McCutcheon and Frank R{\"o}der and Tianhe Yu and Zhanpeng He and K.R. Zentner and Ryan Julian and J K Terry and Isaac Woungang and Nariman Farsad and Pablo Samuel Castro},
booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
year={2025},
url={https://openreview.net/forum?id=1de3azE606}
}
```
