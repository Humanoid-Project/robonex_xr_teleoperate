"""IK alone, no Quest.  The right hand follows a 5 cm circle, then an unreachable point.

  python ik_demo.py              # viewer (--arm g1 for the G1)
  python ik_demo.py --headless   # numbers only
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_control import ROBOTS, load_robot
from robot_control.robot_arm_ik import ArmIK, collision_pairs, pose

RATE = 50           # Hz, same loop rate the teleop will use
RADIUS = 0.05       # m (10 cm: max error 2.65 cm with the 4b36c18 limits, 2026-12-03)
PERIOD = 4.0        # s per circle
CIRCLE_S = 8.0      # two circles
FAR_S = 3.0         # then reach for a point 1 m ahead


def run(robot, show=False):
    model = robot.load_model()
    data = mujoco.MjData(model)
    viewer = None
    if show:
        viewer = mujoco.viewer.launch_passive(model, data)
    ik = ArmIK(model, robot, sides=("right",))
    home = ik.hand_pose("right")
    center, wxyz = home.translation(), home.rotation().wxyz
    frozen_q0 = ik.config.q.copy()

    errors, steps, prev = [], [], ik.config.q.copy()
    n = int((CIRCLE_S + FAR_S) * RATE)
    for k in range(n):
        t = k / RATE
        if t < CIRCLE_S:  # circle in the y-z plane, starting at the home position
            a = 2 * np.pi * t / PERIOD
            goal = center + RADIUS * np.array([0, np.cos(a) - 1, np.sin(a)])   # outward from home
        else:
            goal = center + np.array([1.0, 0, 0])
        q = ik.step({"right": pose(goal, wxyz)}, 1 / RATE)
        err = np.linalg.norm(ik.hand_pose("right").translation() - goal)
        errors.append((t, err))
        steps.append(np.abs(q - prev).max())
        prev = q.copy()
        if viewer is not None:
            if not viewer.is_running():
                return
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(1 / RATE)

    e = np.array(errors)
    circle = e[(e[:, 0] > 1.0) & (e[:, 0] < CIRCLE_S), 1]  # skip the first second (start-up)
    far = e[e[:, 0] >= CIRCLE_S + 1.0, 1]
    moved = np.flatnonzero(np.abs(ik.config.q - frozen_q0) > 1e-9)
    names = sorted({model.joint(int(np.searchsorted(model.jnt_qposadr, i, "right") - 1)).name
                    for i in moved})
    print(f"circle error   mean {circle.mean()*100:.2f} cm  max {circle.max()*100:.2f} cm")
    print(f"far target     error {far[-1]*100:.1f} cm (unreachable, expect large), "
          f"spread over last 2 s {np.ptp(far)*100:.2f} cm")
    print(f"largest joint step per tick {max(steps):.3f} rad (limit {3.0/RATE:.3f})")
    print(f"joints that moved: {names}")
    return circle, far, names


def body_clearance(robot):
    """Drive the right hand into the left chest; the arm must stop outside the body."""
    model = robot.load_model()
    data = mujoco.MjData(model)
    ik = ArmIK(model, robot)
    wxyz = ik.hand_pose("right").rotation().wxyz
    arm, body = collision_pairs(model, robot, ik.sides)[0]
    worst, ft = 1.0, np.zeros(6)
    for _ in range(150):
        data.qpos[:] = ik.step({"right": pose([0.05, 0.10, 0.20], wxyz)}, 1 / RATE)
        mujoco.mj_forward(model, data)
        worst = min(worst, min(mujoco.mj_geomDistance(model, data, i, j, 0.2, ft)
                               for i in arm for j in body))
    print(f"right hand pushed into chest: closest arm-body gap {worst*100:+.2f} cm")
    return worst


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=ROBOTS, default="ver3")
    parser.add_argument("--headless", action="store_true", help="numbers only")
    args = parser.parse_args()
    robot = load_robot(args.arm)
    if args.headless:
        assert body_clearance(robot) > 0, "arm must not enter the body"
        circle, far, names = run(robot)
        assert circle.max() < 0.02, "hand should stay within 2 cm on the circle"
        assert np.ptp(far) < 0.005, "hand should settle, not jitter, at an unreachable target"
        assert set(names) <= set(robot.ARM_JOINTS["right"]), "only the 5 driven right-arm joints may move"
        print("OK")
    else:
        run(robot, show=True)
