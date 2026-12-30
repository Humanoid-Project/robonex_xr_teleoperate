"""Show the robot and swing each driven arm joint in turn, to check names and directions.

Kinematic only (qpos + mj_forward, no physics).  Run:  python view_robot.py [--arm g1]
"""
import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_control import ROBOTS, load_robot

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--arm", choices=ROBOTS, default="ver3")
robot = load_robot(parser.parse_args().arm)
model = robot.load_model()
data = mujoco.MjData(model)
joints = robot.ARM_JOINTS["left"] + robot.ARM_JOINTS["right"]
qadr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in joints]
SECONDS_PER_JOINT = 3

with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()
    shown = None
    while viewer.is_running():
        t = time.time() - start
        k = int(t // SECONDS_PER_JOINT) % len(joints)
        if k != shown:
            print(f"moving {joints[k]}")
            shown = k
        data.qpos[:] = 0
        data.qpos[qadr[k]] = 0.6 * math.sin(2 * math.pi * t / SECONDS_PER_JOINT)
        mujoco.mj_forward(model, data)
        viewer.sync()
        time.sleep(1 / 60)
