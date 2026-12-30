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
# wrist_roll turns about the forearm.
ARM_JOINTS = {s: [f"{s}_shoulder_pitch_joint", f"{s}_shoulder_roll_joint",
                  f"{s}_shoulder_yaw_joint", f"{s}_elbow_joint", f"{s}_wrist_roll_joint"]
              for s in SIDES}
ELBOW_BODY = {s: f"{s}_elbow_link" for s in SIDES}         # origin at the elbow joint
HAND_BODY = {s: f"{s}_wrist_roll_link" for s in SIDES}     # last arm link, origin at the wrist joint
# The shoulder roll and yaw axes cross 4 cm behind the roll link origin; load_model() puts an
# empty body there so the posture copy pivots about the real shoulder centre.
SHOULDER_BODY = {s: f"{s}_shoulder_center" for s in SIDES}
GRIPPER_JOINTS = {s: [] for s in SIDES}                    # no hand yet
GRIPPER_OPEN = GRIPPER_CLOSED = 0.0
ARM_ROOT = "shoulder_pitch_link"   # this link and everything below it belongs to the arm
ARM_COLLISION_BODIES = {s: [f"{s}_{n}" for n in ("shoulder_yaw_link", "elbow_link", "wrist_roll_link")]
                        for s in SIDES}
# URDF limits are +-180 deg placeholders; the SDK command limits live in ver3_constants.json
# (arms measured on the robot since robonex_description 4b36c18). They are single-joint ranges, so the
# IK's arm-body collision avoidance still matters.
with open(os.path.join(PKG, "config", "ver3_constants.json")) as f:
    JOINT_LIMITS = json.load(f)["provisional_limits"]
HEADSET_CAMERA = {"lookat": [0.35, 0, 0.05], "distance": 1.25, "elevation": -40}   # camera ~0.6 m behind, ~0.4 m above the head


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
    _add_scenery(spec, min(data.geom_xpos[:, 2] - model.geom_rbound))
    model = spec.compile()
    # MuJoCo's URDF import paints each link with its last visual's colour, so frames come out black or grey
    # at random. This repo shows the whole robot in the URDF grey (robonex_description is unchanged).
    model.geom_rgba[model.geom_type == mujoco.mjtGeom.mjGEOM_MESH] = [0.647, 0.647, 0.647, 1.0]
    return model


def _add_scenery(spec, floor_z):
    """Light sky, grey checker floor and a light (the URDF has none, so the viewer is black). Visual only."""
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.85, 0.88, 0.92], rgb2=[0.55, 0.6, 0.68], width=512, height=3072)
    spec.add_texture(name="floor", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.78, 0.8, 0.82], rgb2=[0.7, 0.72, 0.75], width=300, height=300)
    floor = spec.add_material(name="floor", texrepeat=[6, 6], reflectance=0.05)
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor"
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05],
                            pos=[0, 0, floor_z], material="floor", contype=0, conaffinity=0)   # no IK collision
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6])
    spec.compiler.discardvisual = False   # URDF default True drops the floor and textures (robot geoms: 67 either way)
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]


if __name__ == "__main__":
    m = load_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for s in SIDES:
        sh, el, wr = (d.body(b).xpos for b in (SHOULDER_BODY[s], ELBOW_BODY[s], HAND_BODY[s]))
        print(f"{s}: shoulder {sh.round(3)} upper {np.linalg.norm(el - sh):.3f} m "
              f"forearm {np.linalg.norm(wr - el):.3f} m")
        for j in ARM_JOINTS[s]:
            assert m.jnt_limited[m.joint(j).id]
            assert np.allclose(m.jnt_range[m.joint(j).id], JOINT_LIMITS[j])
    # Shoulder centre lies on the yaw axis (x 0.01) at roll-axis height (z 0.166) at zero pose.
    assert np.allclose(d.body("left_shoulder_center").xpos[[0, 2]], [0.0099, 0.1658], atol=2e-3)
    print("OK")
