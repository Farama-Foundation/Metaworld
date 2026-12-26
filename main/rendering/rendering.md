# Rendering

Each Meta-World environment uses Gymnasium to handle the rendering functions following the [`gymnasium.MujocoEnv`](https://github.com/Farama-Foundation/Gymnasium/blob/94a7909042e846c496bcf54f375a5d0963da2b31/gymnasium/envs/mujoco/mujoco_env.py#L184) interface.

Upon environment creation a user can select a render mode in `('rgb_array', 'human')`.

For example:

```python
import gymnasium as gym
import metaworld

env_name = 'reach-v3' # Pick an environment name

render_mode = 'rgb_array' # set a render mode: 'rgb_array' or 'human'

env = gym.make('Meta-World/MT1', env_name=env_name, render_mode=render_mode)

obs, info = env.reset()  # Reset environment
a = env.action_space.sample()  # Sample an action
obs, reward, terminate, truncate, info = env.step(a)  # Step the environment with the sampled random action
```

## Render from a specific camera

In addition to the base render functions, Meta-World supports multiple camera positions.

```python
camera_name = 'corner' # one of: ['corner', 'corner2', 'corner3', 'corner4', 'topview', 'behindGripper', 'gripperPOV']

env = gym.make('Meta-World/MT1', env_name=env_name, render_mode=render_mode, camera_name=camera_name)

```

The ID of the camera (from Mujoco) can also be passed.

```python

camera_id = 1 # this is an integer that represents the camera ID from Mujoco

env = gym.make('Meta-World/MT1', env_name=env_name, render_mode=render_mode, camera_id=camera_id)

```

> Camera views may be rotated in this documentation for optimal presentation.

**corner** or **id: 1**

![Camera Name Corner](_static/rendering/corner.png)

**corner2** or **id: 2**

![Camera Name Corner2](_static/rendering/corner2.png)

**corner3** or **id: 3**

![Camera Name Corner3](_static/rendering/corner3.png)

**topview** or **id: 0**

![Camera Name Topview](_static/rendering/topview.png)

**behindGripper** or **id: 4**

![Camera Name BehindGripper](_static/rendering/behindGripper.png)

**gripperPOV** or **id: 5**

![Camera Name GripperPOV](_static/rendering/gripperPOV.png)
