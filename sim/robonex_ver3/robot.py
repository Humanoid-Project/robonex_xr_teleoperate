"""RoboNex Ver.3 values for the teleop, read from a robonex_description checkout
(ROBONEX_DESCRIPTION_ROOT, else the robonex_description folder next to this repo).
"""
import json
import os

import mujoco
import numpy as np

SIDES = ("left", "right")
ROOT = os.path.dirname(os.path.abspath(__file__))
DESCRIPTION = os.environ.get("ROBONEX_DESCRIPTION_ROOT",
                             os.path.join(ROOT, "..", "..", "..", "robonex_description"))
PKG = os.path.join(DESCRIPTION, "robots", "ver3_description")
URDF = os.path.join(PKG, "urdf", "ver3_description.urdf")

# 5 joints per arm, motor IDs 16-20 left, 21-25 right.
# wrist_roll turns about the forearm; the SDK calls it wrist_yaw.
ARM_JOINTS = {s: [f"{s}_shoulder_pitch_joint", f"{s}_shoulder_roll_joint",
                  f"{s}_shoulder_yaw_joint", f"{s}_elbow_joint", f"{s}_wrist_roll_joint"]
              for s in SIDES}
ELBOW_BODY = {s: f"{s}_elbow_link" for s in SIDES}         # origin at the elbow joint
HAND_BODY = {s: f"{s}_wrist_roll_link" for s in SIDES}     # last arm link, origin at the wrist joint
# The shoulder roll and yaw axes cross 4 cm behind the roll link origin; load_model() puts an
# empty body there so the posture copy pivots about the real shoulder centre.
SHOULDER_BODY = {s: f"{s}_shoulder_center" for s in SIDES}
ARM_ROOT = "shoulder_pitch_link"   # this link and everything below it belongs to the arm
ARM_COLLISION_BODIES = {s: [f"{s}_{n}" for n in ("shoulder_yaw_link", "elbow_link", "wrist_roll_link")]
                        for s in SIDES}
# URDF limits are +-180 deg placeholders; the SDK command limits live in ver3_constants.json.
# NO_LIMITS=1 keeps the +-180 deg placeholders: a sim-only test of the motion without the provisional
# limits (elbow +-35 deg, shoulder pitch +-100 deg). Arm-body collision avoidance still applies.
NO_LIMITS = os.environ.get("NO_LIMITS") == "1"
with open(os.path.join(PKG, "config", "ver3_constants.json")) as f:
    JOINT_LIMITS = {} if NO_LIMITS else json.load(f)["provisional_limits"]
HEADSET_CAMERA = {"lookat": [0.2, 0, 0.0], "distance": 1.1, "elevation": -65}   # behind the robot, looking down


def _shoulder_centre(model, data, side):
    """Point on the shoulder yaw axis at the height of the shoulder roll axis (world, zero pose)."""
    roll, yaw = model.joint(f"{side}_shoulder_roll_joint").id, model.joint(f"{side}_shoulder_yaw_joint").id
    a = data.xanchor[roll]
    p, d = data.xanchor[yaw], data.xaxis[yaw]
    return p + ((a - p) @ d) * d


def load_model():
    """URDF with a fixed base (MuJoCo drops its floating joint) and the SDK joint limits."""
    spec = mujoco.MjSpec.from_file(URDF)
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
        print(f"{s}: shoulder {sh.round(3)} upper {np.linalg.norm(el - sh):.3f} m "
              f"forearm {np.linalg.norm(wr - el):.3f} m")
        for j in ARM_JOINTS[s]:
            r = m.jnt_range[m.joint(j).id]
            assert m.jnt_limited[m.joint(j).id]
            assert np.allclose(r, [-np.pi, np.pi], atol=1e-3) if NO_LIMITS else np.allclose(r, JOINT_LIMITS[j]), (j, r)
    # Shoulder centre lies on the yaw axis (x 0.01) at roll-axis height (z 0.166) at zero pose.
    assert np.allclose(d.body("left_shoulder_center").xpos[[0, 2]], [0.0099, 0.1658], atol=2e-3)
    print("OK (joint limits off: +-180 deg)" if NO_LIMITS else "OK")
