---
hide-toc: true
firstpage:
lastpage:
---

```{project-logo} _static/metaworld-text-transparent.png
:alt: Meta-World Logo
:class: farama-black-logo-invert
```

```{project-heading}
A benchmark for multi-task and meta-reinforcement learning across 50 robotic manipulation tasks.
```

```{figure} _static/mt10.gif
   :alt: Meta-World MT10 robotic manipulation tasks
   :width: 500
```

**Basic example:**

```{code-block} python
import gymnasium as gym
import metaworld

env = gym.make('Meta-World/MT1', env_name='reach-v3')

obs, info = env.reset()
a = env.action_space.sample()
next_obs, reward, terminated, truncated, info = env.step(a)

```

```{toctree}
:hidden:
:caption: Introduction

introduction/basic_usage
evaluation/evaluation
installation/installation
rendering/rendering
```

```{toctree}
:hidden:
:caption: Benchmark Information
benchmark/environment_creation
benchmark/action_space
benchmark/state_space
benchmark/benchmark_descriptions
benchmark/task_descriptions.md
benchmark/reward_functions
benchmark/expert_trajectories
benchmark/resetting
```

```{toctree}
:hidden:
:caption: Development

citation
release_notes/index
GitHub <https://github.com/Farama-Foundation/Metaworld>
Contribute to the Docs <https://github.com/Farama-Foundation/Metaworld/blob/main/docs/README.md>
Farama Discord <https://discord.gg/PfR7a79FpQ>
```
