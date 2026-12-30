"""Task scene: pick the cube and place it on the green target square (G1 pelvis fixed at 0.793 m).

reset() starts an episode: arm at HOME, gripper open, cube and target at random places.
success() says whether the cube rests inside the target with the fingers off it.
"""
import mujoco
import numpy as np

import robot

# Table height: the shoulder is at 1.082 m and the arm (shoulder to wrist) is 0.37 m. With the hand level,
# a 0.80 m table left almost nothing reachable for cube yaw +-45 deg; 0.90 m reaches the AREA below
# (IK reach map, 2026-12-19).
TABLE_TOP = 0.90             # m, world z
TABLE_X = (0.20, 0.70)       # m, front and back edge (robot faces +x)
TABLE_HALF_Y = 0.40
CUBE_HALF = 0.025            # 5 cm cube: fits the 9.5 cm open gripper
CUBE_MASS = 0.1              # kg
CUBE_XY = (0.32, -0.18)      # default place, in front of the right hand
FRICTION = [1.0, 0.005, 0.0001]   # same as the Dex1 finger geoms
TARGET_HALF = 0.05           # 10 cm target square, visual only
# Random placement (world x, y) for the cube and the target centre, inside the reach map; checked with
# pick_place_test.py. The G1 arm is short, so the area is small.
AREA_X, AREA_Y = (0.27, 0.37), (-0.28, -0.12)
MIN_APART = 0.10             # m between cube and target centres at reset
CUBE_YAW = np.radians(45)    # cube yaw drawn from +-this (the cube looks the same every 90 deg)
# Episode start pose (rad), keyframe "home": hand level, 10 cm above the middle of the work area (IK,
# 2026-12-19). The zero pose puts the hand at 0.888 m, inside the table. Gripper open.
HOME = {"right_shoulder_pitch_joint": -0.131, "right_shoulder_roll_joint": -0.247,
        "right_shoulder_yaw_joint": -0.323, "right_elbow_joint": -0.854, "right_wrist_roll_joint": 0.38,
        "right_wrist_pitch_joint": 1.023, "right_wrist_yaw_joint": -0.007,
        **{j: robot.GRIPPER_OPEN for j in robot.GRIPPER_JOINTS["right"]}}


def load_model():
    spec = robot.load_spec()
    w = spec.worldbody
    hx = (TABLE_X[1] - TABLE_X[0]) / 2
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, TABLE_HALF_Y, TABLE_TOP / 2],
               pos=[TABLE_X[0] + hx, 0, TABLE_TOP / 2], rgba=[0.55, 0.42, 0.3, 1], friction=FRICTION)
    cube = w.add_body(name="cube", pos=[*CUBE_XY, TABLE_TOP + CUBE_HALF])
    cube.add_freejoint(name="cube")
    cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, mass=CUBE_MASS,
                  rgba=[0.85, 0.15, 0.1, 1], friction=FRICTION, condim=4)
    target = w.add_body(name="target", mocap=True, pos=[CUBE_XY[0], CUBE_XY[1] + 0.2, TABLE_TOP])
    target.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_BOX, size=[TARGET_HALF, TARGET_HALF, 0.001],
                    pos=[0, 0, 0.001], rgba=[0.2, 0.75, 0.3, 1], contype=0, conaffinity=0)
    model = spec.compile()
    qpos = model.qpos0.copy()
    for j, q in HOME.items():
        qpos[model.jnt_qposadr[model.joint(j).id]] = q
    spec.add_key(name="home", qpos=qpos, ctrl=[HOME[model.joint(model.actuator_trnid[i, 0]).name]
                                               for i in range(model.nu)])
    return spec.compile()


def sample(rng):
    """Random cube (x, y, yaw) and target (x, y) inside the work area, MIN_APART apart."""
    while True:
        cube, target = (rng.uniform([AREA_X[0], AREA_Y[0]], [AREA_X[1], AREA_Y[1]]) for _ in range(2))
        if np.linalg.norm(cube - target) >= MIN_APART:
            return cube, rng.uniform(-CUBE_YAW, CUBE_YAW), target


def reset(model, data, rng):
    """New episode: robot at HOME (gripper open), cube and target placed at random."""
    cube, yaw, target = sample(rng)
    place(model, data, cube, yaw, target)
    return cube, yaw, target


def place(model, data, cube, yaw, target):
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    adr = model.jnt_qposadr[model.joint("cube").id]
    data.qpos[adr:adr + 7] = [*cube, TABLE_TOP + CUBE_HALF, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.mocap_pos[model.body("target").mocapid[0]] = [*target, TABLE_TOP]
    mujoco.mj_forward(model, data)


def success(model, data):
    """Cube resting inside the target square (centre within it, on the table) and not touched by a finger."""
    c = data.body("cube").xpos
    t = data.mocap_pos[model.body("target").mocapid[0]]
    inside = np.all(np.abs(c[:2] - t[:2]) <= TARGET_HALF)
    resting = abs(c[2] - (TABLE_TOP + CUBE_HALF)) < 0.01
    cube = model.geom("cube").id
    fingers = {model.body(f"right_dex1_finger_link_{i}").id for i in (1, 2)}
    touched = any({model.geom_bodyid[k.geom1], model.geom_bodyid[k.geom2]} & fingers
                  and cube in (k.geom1, k.geom2) for k in data.contact[:data.ncon])
    return bool(inside and resting and not touched)
