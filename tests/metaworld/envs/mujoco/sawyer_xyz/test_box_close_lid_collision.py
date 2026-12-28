import mujoco
import numpy as np

from metaworld import MT1

# Pose from a SawyerBoxCloseV3Policy rollout (issue #648). The right finger pad
# sits inside the opening under the lid handle, clear of the handle capsules.
POSE_INSIDE_HANDLE = np.array(
    [
        1.976121571,
        -0.498693122,
        -1.049878347,
        1.787524746,
        1.154476402,
        1.000945595,
        2.174879761,
        0.039384246,
        -0.030077172,
        -0.020260569,
        0.549477855,
        0.035015049,
        0.706493960,
        -0.024756327,
        0.103942176,
        0.699606628,
    ]
)


def _box_close_env():
    mt1 = MT1("box-close-v3", seed=0)
    env = mt1.train_classes["box-close-v3"]()
    env.set_task(mt1.train_tasks[0])
    env.reset()
    return env


def test_box_handle_mesh_is_visual_only():
    env = _box_close_env()
    handle_id = env.model.geom("BoxHandleGeom").id
    assert env.model.geom_contype[handle_id] == 0
    assert env.model.geom_conaffinity[handle_id] == 0


def test_gripper_fits_inside_box_lid_handle():
    env = _box_close_env()
    env.data.qpos[:] = POSE_INSIDE_HANDLE
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)

    handle_id = env.model.geom("BoxHandleGeom").id
    pad_ids = {
        env.model.geom("leftpad_geom").id,
        env.model.geom("rightpad_geom").id,
    }
    handle_contacts = [
        c
        for c in env.data.contact[: env.data.ncon]
        if handle_id in c.geom and pad_ids & set(c.geom)
    ]
    assert not handle_contacts
