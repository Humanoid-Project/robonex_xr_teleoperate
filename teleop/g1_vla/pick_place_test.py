"""Step 4 check: scripted pick and place on random scenes (scene.reset), success counted by scene.success.
Shows the work area is reachable and the reset and success check work. No Quest.

  python pick_place_test.py [N]        # N random episodes, default 30
  python pick_place_test.py --show     # watch episodes in the viewer until it is closed
"""
import sys

import mink
import mujoco
import mujoco.viewer
import numpy as np

import scene
from grasp_test import APPROACH, PINCH, follow
from ik import ArmIK
from robot import GRIPPER_CLOSED, GRIPPER_OPEN
from teleop_g1_vla import HEADSET_EVERY, aim, overlay, views

LIFT = 0.10   # m


def segments(cube, yaw, target):
    """Wrist waypoints for one pick and place; the hand turns with the cube so the fingers meet two faces."""
    r = mink.SO3.from_rpy_radians(0, 0, yaw)
    pinch, above, up = r.as_matrix() @ PINCH, np.array([0, 0, APPROACH]), np.array([0, 0, LIFT])
    grasp = np.r_[cube, scene.TABLE_TOP + scene.CUBE_HALF + 0.005] - pinch   # fingertips clear the table
    place = np.r_[target, scene.TABLE_TOP + scene.CUBE_HALF + 0.01] - pinch
    return r, [(1.5, grasp + above, GRIPPER_OPEN),      # above the cube
               (1.0, grasp, GRIPPER_OPEN),              # fingers down around it
               (0.7, grasp, GRIPPER_CLOSED),            # close
               (1.0, grasp + up, GRIPPER_CLOSED),       # lift
               (1.5, place + up, GRIPPER_CLOSED),       # over the target
               (1.0, place, GRIPPER_CLOSED),            # lower
               (0.7, place, GRIPPER_OPEN),              # release
               (1.0, place + above, GRIPPER_OPEN),      # up and away
               (0.5, None, GRIPPER_OPEN)]               # settle


def episode(model, data, rng, viewer=None, render=None):
    """render: teleop_g1_vla.views(model), to show the robot cameras in the viewer."""
    cube, yaw, target = scene.reset(model, data, rng)
    rot, segs = segments(cube, yaw, target)
    for i, _ in enumerate(follow(model, data, ArmIK(model, q=data.qpos), rot, segs, viewer)):
        if render is not None and i % HEADSET_EVERY == 0:
            overlay(viewer, render(data, main=False)[1])
    return scene.success(model, data), cube, yaw, target


if __name__ == "__main__":
    model = scene.load_model()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    if "--show" in sys.argv:
        render = views(model)
        with mujoco.viewer.launch_passive(model, data) as viewer:
            aim(viewer.cam)
            while viewer.is_running():
                ok, *_ = episode(model, data, rng, viewer, render)
                print("success" if ok else "FAILED")
        raise SystemExit
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    fails = []
    for i in range(n):
        ok, cube, yaw, target = episode(model, data, rng)
        if not ok:
            fails.append((cube.round(3), round(np.degrees(yaw)), target.round(3), data.body("cube").xpos.round(3)))
    print(f"{n - len(fails)}/{n} episodes succeeded")
    for f in fails:
        print(f"  failed: cube {f[0]} yaw {f[1]} deg, target {f[2]}, cube ended at {f[3]}")
    assert not fails, "every random scene in the work area should be picked and placed"
    print("OK")
