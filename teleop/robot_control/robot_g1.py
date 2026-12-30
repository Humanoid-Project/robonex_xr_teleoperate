"""Unitree G1 + Dex1 gripper values for the teleop. URDF path in G1_URDF."""
import os

import mujoco
import numpy as np

SIDES = ("left", "right")

# 5 joints driven per arm, in RoboNex order.
# wrist_roll turns about the forearm.
ARM_JOINTS = {s: [f"{s}_shoulder_pitch_joint", f"{s}_shoulder_roll_joint",
                  f"{s}_shoulder_yaw_joint", f"{s}_elbow_joint", f"{s}_wrist_roll_joint"]
              for s in SIDES}
ELBOW_BODY = {s: f"{s}_elbow_link" for s in SIDES}       # origin at the elbow joint
ARM_ROOT = "shoulder_pitch_link"   # this link and everything below it belongs to the arm

# g1_29dof_mode_15_with_dex1_1.urdf from Unitree's assets, with its meshes/ folder beside it.
URDF = os.environ.get("G1_URDF")
if not URDF:
    raise SystemExit("--arm g1 needs G1_URDF=/path/to/g1_29dof_mode_15_with_dex1_1.urdf")
# G1 wrist_pitch / wrist_yaw stay locked so the G1 arm behaves like the 5-joint RoboNex arm.
HAND_BODY = {s: f"{s}_wrist_yaw_link" for s in SIDES}
SHOULDER_BODY = {s: f"{s}_shoulder_roll_link" for s in SIDES}   # origin at the shoulder centre
# Dex1 gripper: two slide joints per hand. Finger gap 9.5 cm at 0.0245, 0.6 cm at -0.02 (measured).
GRIPPER_JOINTS = {s: [f"{s}_dex1_finger_joint_1", f"{s}_dex1_finger_joint_2"] for s in SIDES}
GRIPPER_OPEN, GRIPPER_CLOSED = 0.0245, -0.02
# Shoulder pitch/roll links are left out: they sit 0.9-1.0 cm from the torso at every pose
# (measured 2026-11-26).
ARM_COLLISION_BODIES = {s: [f"{s}_{n}" for n in (
    "shoulder_yaw_link", "elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link",
    "dex1_finger_link_1", "dex1_finger_link_2")] for s in SIDES}
HEADSET_CAMERA = {"lookat": [0.25, 0, 0.15], "distance": 1.4, "elevation": -45}   # behind the robot, looking down


def load_model():
    """Load the URDF with a fixed base (MuJoCo drops its floating joint)."""
    spec = mujoco.MjSpec.from_file(URDF)
    # The URDF sets meshdir="meshes" and its paths already start with meshes/.
    spec.meshdir = os.path.dirname(URDF)
    return spec.compile()


if __name__ == "__main__":
    m = load_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for s in SIDES:
        sh, el, wr = (d.body(b).xpos for b in (SHOULDER_BODY[s], ELBOW_BODY[s], HAND_BODY[s]))
        print(f"g1 {s}: shoulder {sh.round(3)} upper {np.linalg.norm(el - sh):.3f} m "
              f"forearm {np.linalg.norm(wr - el):.3f} m")
        for j in ARM_JOINTS[s]:
            assert m.jnt_limited[m.joint(j).id]
    print("OK")
