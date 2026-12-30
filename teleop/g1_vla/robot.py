"""Robot values and model loading for G1 VLA data collection.

Unitree G1 + Dex1-1 two-finger gripper, physics. MJCF path in G1_MJCF: assets/scene_33dof.xml of
lerobot/unitree-g1-mujoco (Hugging Face). Right arm (7 joints) and its gripper only; base, legs,
waist and left arm are fixed.
"""
import os

import mujoco
import numpy as np

MJCF = os.environ.get("G1_MJCF")
if not MJCF:
    raise SystemExit("needs G1_MJCF=/path/to/lerobot unitree-g1-mujoco/assets/scene_33dof.xml")

SIDES = ("left", "right")
ACTIVE_SIDES = ("right",)          # arms the teleop drives
ARM_JOINTS = {s: [f"{s}_{n}_joint" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                              "wrist_roll", "wrist_pitch", "wrist_yaw")] for s in SIDES}
ARM_ROOT = "shoulder_pitch_link"   # this link and everything below it belongs to the arm
ORIENTATION_COST = 1.0             # IK hand orientation weight; 7 joints can hold it (ik_demo)
HAND_BODY = {s: f"{s}_wrist_yaw_link" for s in SIDES}
ELBOW_BODY = {s: f"{s}_elbow_link" for s in SIDES}                 # origin at the elbow joint
SHOULDER_BODY = {s: f"{s}_shoulder_roll_link" for s in SIDES}      # origin at the shoulder centre
# Dex1-1 gripper: two slide joints per hand. Collision-mesh gap 9.5 cm at 0.0245, 0 at -0.023
# (mj_geomDistance, 2026-12-19).
GRIPPER_JOINTS = {s: [f"{s}_dex1_finger_joint_1", f"{s}_dex1_finger_joint_2"] for s in SIDES}
GRIPPER_OPEN, GRIPPER_CLOSED = 0.0245, -0.023
# Shoulder pitch/roll links are left out: they sit 0.9-1.0 cm from the torso at every pose
# (measured 2026-11-26).
ARM_COLLISION_BODIES = {s: [f"{s}_{n}" for n in (
    "shoulder_yaw_link", "elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link",
    "dex1_base_link", "dex1_finger_link_1", "dex1_finger_link_2")] for s in SIDES}
# Position servo stiffness (Nm/rad, N/m for fingers), critically damped. Force limits stay the MJCF
# motor limits: 25 Nm arm, 5 Nm wrist pitch/yaw, 20 N fingers. Arm tuned with ik_demo.py --headless.
# Fingers 700: a 5 cm cube is squeezed at ~17 N, under the 20 N limit. At 1000 both fingers sat at the
# limit, nothing centred the cube between them, and it drifted 0.75 cm sideways when shaken (grasp_test).
KP = {**{j: 150.0 for s in ACTIVE_SIDES for j in ARM_JOINTS[s][:5]},
      **{j: 30.0 for s in ACTIVE_SIDES for j in ARM_JOINTS[s][5:]},
      **{j: 700.0 for s in ACTIVE_SIDES for j in GRIPPER_JOINTS[s]}}
# Fixed joints are frozen at 0 except these (rad): the idle left arm hangs down instead of holding its
# forearm forward at hand height (0.888 m, inside a 0.90 m table).
FIXED_POSE = {"left_shoulder_roll_joint": 0.15, "left_elbow_joint": 1.4}
# Behind the robot, looking down. The MJCF pelvis sits at 0.793 m.
HEADSET_CAMERA = {"lookat": [0.25, 0, 0.943], "distance": 1.4, "elevation": -45}


def load_spec():
    """G1 MJCF with only the active arm and gripper joints left; their torque motors become position servos.

    Deleting a joint welds its body to the parent, so the pelvis (free joint gone) hangs fixed at
    0.793 m and the legs, waist and other arm stay at their zero pose.
    """
    spec = mujoco.MjSpec.from_file(MJCF)
    # Default pyramidal cone, impratio 1: a held cube crept 2.1 cm down the fingers in 10 s. Elliptic +
    # impratio 10: 0.11 cm (grasp_test, 2026-12-19). noslip_iterations 10 would remove the rest.
    spec.option.cone, spec.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    for a in list(spec.actuators):
        if a.target not in KP:
            spec.delete(a)
    for j in list(spec.joints):
        if j.name not in KP:
            if j.name in FIXED_POSE:             # bake the angle into the child body, then weld it
                body = spec.body(j.name.replace("_joint", "_link"))
                turn = np.zeros(4)
                mujoco.mju_axisAngle2Quat(turn, j.axis, FIXED_POSE[j.name])
                mujoco.mju_mulQuat(body.quat, body.quat.copy(), turn)
            spec.delete(j)
    for site in list(spec.sites):
        if site.name == "com_marker":            # red ball on the floor from the LeRobot scene
            spec.delete(site)
    for a in spec.actuators:
        torque = a.ctrlrange.copy()              # MJCF motors: ctrlrange is the torque / force limit
        a.set_to_position(kp=KP[a.target], dampratio=1.0)
        a.forcerange, a.forcelimited = torque, mujoco.mjtLimited.mjLIMITED_TRUE
        j = spec.joint(a.target)
        a.ctrlrange, a.ctrllimited = j.range.copy(), mujoco.mjtLimited.mjLIMITED_TRUE
        # Gravity feed-forward through the motor (counts against its force limit): without it the
        # kp 150 servos sag 0.8 cm under the arm's weight (ik_demo, 2026-12-19).
        j.actgravcomp = True
    for s in ACTIVE_SIDES:
        arm = spec.body(f"{s}_{ARM_ROOT}")
        for body in [arm, *arm.find_all(mujoco.mjtObj.mjOBJ_BODY)]:
            body.gravcomp = 1.0
    return spec


def load_model():
    return load_spec().compile()


if __name__ == "__main__":
    m = load_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for s in ACTIVE_SIDES:
        sh, el, wr = (d.body(b).xpos for b in (SHOULDER_BODY[s], ELBOW_BODY[s], HAND_BODY[s]))
        print(f"g1 {s}: shoulder {sh.round(3)} upper {np.linalg.norm(el - sh):.3f} m "
              f"forearm {np.linalg.norm(wr - el):.3f} m")
        for j in ARM_JOINTS[s]:
            assert m.jnt_limited[m.joint(j).id]
    # One position servo per remaining joint, force-limited to the MJCF motor torque.
    assert m.nu == m.njnt == 9, (m.nu, m.njnt)   # 7 arm + 2 finger
    assert m.actuator_forcerange[m.actuator("right_wrist_pitch").id][1] == 5.0
    assert np.isclose(m.body("pelvis").pos[2], 0.793)
    print("OK")
