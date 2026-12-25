![Meta-World MT10 robotic manipulation tasks](_static/mt10.gif)

**Basic example:**

```python
import gymnasium as gym
import metaworld

env = gym.make('Meta-World/MT1', env_name='reach-v3')

obs, info = env.reset()
a = env.action_space.sample()
next_obs, reward, terminated, truncated, info = env.step(a)
```
