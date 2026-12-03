"""Robot-specific values. Swapping robots should only touch this file.

ROBOT=g1 (default): Unitree G1 + Dex1 gripper, URDF path in G1_URDF.
ROBOT=ver3: RoboNex Ver.3 full body from a robonex_description checkout
  (ROBONEX_DESCRIPTION_ROOT, else the sibling folder next to this repo).
"""
import json
import os

import mujoco
import numpy as np

ROBOT = os.environ.get("ROBOT", "g1")
SIDES = ("left", "right")
ROOT = os.path.dirname(os.path.abspath(__file__))

# 5 joints driven per arm, in RoboNex order (motor IDs 16-20 left, 21-25 right on ver3).
# wrist_roll turns about the forearm; the SDK calls it wrist_yaw.
ARM_JOINTS = {s: [f"{s}_shoulder_pitch_joint", f"{s}_shoulder_roll_joint",
                  f"{s}_shoulder_yaw_joint", f"{s}_elbow_joint", f"{s}_wrist_roll_joint"]
              for s in SIDES}
ELBOW_BODY = {s: f"{s}_elbow_link" for s in SIDES}       # origin at the elbow joint
ARM_ROOT = "shoulder_pitch_link"   # this link and everything below it belongs to the arm

if ROBOT == "g1":
    # g1_29dof_mode_15_with_dex1_1.urdf from Unitree's assets, with its meshes/ folder beside it.
    URDF = os.environ.get("G1_URDF")
    if not URDF:
        raise SystemExit("ROBOT=g1 needs G1_URDF=/path/to/g1_29dof_mode_15_with_dex1_1.urdf")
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
    JOINT_LIMITS = {}
    HEADSET_CAMERA = {"lookat": [0.25, 0, 0.15], "distance": 1.4, "elevation": -45}   # behind the robot, looking down
else:
    DESCRIPTION = os.environ.get("ROBONEX_DESCRIPTION_ROOT",
                                 os.path.join(ROOT, "..", "..", "..", "robonex_description"))
    PKG = os.path.join(DESCRIPTION, "robots", "ver3_description")
    URDF = os.path.join(PKG, "urdf", "ver3_description.urdf")
    HAND_BODY = {s: f"{s}_wrist_roll_link" for s in SIDES}      # last arm link, origin at the wrist joint
    # The shoulder roll and yaw axes cross 4 cm behind the roll link origin; load_model() puts an
    # empty body there so the posture copy pivots about the real shoulder centre.
    SHOULDER_BODY = {s: f"{s}_shoulder_center" for s in SIDES}
    GRIPPER_JOINTS = {s: [] for s in SIDES}                    # no hand yet
    GRIPPER_OPEN = GRIPPER_CLOSED = 0.0
    ARM_COLLISION_BODIES = {s: [f"{s}_{n}" for n in ("shoulder_yaw_link", "elbow_link", "wrist_roll_link")]
                            for s in SIDES}
    # URDF limits are +-180 deg placeholders; the SDK command limits live in ver3_constants.json.
    with open(os.path.join(PKG, "config", "ver3_constants.json")) as f:
        JOINT_LIMITS = json.load(f)["provisional_limits"]
    HEADSET_CAMERA = {"lookat": [0.2, 0, 0.0], "distance": 1.1, "elevation": -65}


def _shoulder_centre(model, data, side):
    """Point on the shoulder yaw axis at the height of the shoulder roll axis (world, zero pose)."""
    roll, yaw = model.joint(f"{side}_shoulder_roll_joint").id, model.joint(f"{side}_shoulder_yaw_joint").id
    a = data.xanchor[roll]
    p, d = data.xanchor[yaw], data.xaxis[yaw]
    return p + ((a - p) @ d) * d


def load_model():
    """Load the URDF with a fixed base (MuJoCo drops its floating joint)."""
    spec = mujoco.MjSpec.from_file(URDF)
    if ROBOT == "g1":
        # The URDF sets meshdir="meshes" and its paths already start with meshes/.
        spec.meshdir = os.path.dirname(URDF)
        return spec.compile()
    for name, (lo, hi) in JOINT_LIMITS.items():
        j = spec.joint(name)
        j.range, j.limited = [lo, hi], mujoco.mjtLimited.mjLIMITED_TRUE
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for s in SIDES:
        body = model.body(f"{s}_shoulder_roll_link").id
        local = data.xmat[body].reshape(3, 3).T @ (_shoulder_centre(model, data, s) - data.xpos[body])
        spec.body(f"{s}_shoulder_roll_link").add_body(name=SHOULDER_BODY[s], pos=local)
    spec.compiler.fusestatic = False   # URDF import would merge the empty bodies into their parent
    return spec.compile()


if __name__ == "__main__":
    m = load_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for s in SIDES:
        sh, el, wr = (d.body(b).xpos for b in (SHOULDER_BODY[s], ELBOW_BODY[s], HAND_BODY[s]))
        print(f"{ROBOT} {s}: shoulder {sh.round(3)} upper {np.linalg.norm(el - sh):.3f} m "
              f"forearm {np.linalg.norm(wr - el):.3f} m")
        for j in ARM_JOINTS[s]:
            assert m.jnt_limited[m.joint(j).id]
    if ROBOT != "g1":
        r = m.jnt_range[m.joint("left_elbow_joint").id]
        assert np.allclose(r, JOINT_LIMITS["left_elbow_joint"]), r
        # Shoulder centre lies on the yaw axis (x 0.01) at roll-axis height (z 0.166) at zero pose.
        assert np.allclose(d.body("left_shoulder_center").xpos[[0, 2]], [0.0099, 0.1658], atol=2e-3)
    print("OK")
