"""Step 2: show G1 and swing each driven arm joint in turn, to check names and directions.

Kinematic only (qpos + mj_forward, no physics).  Run:  python view_g1.py
"""
import math
import time

import mujoco
import mujoco.viewer

from robot import ARM_JOINTS, load_model

model = load_model()
data = mujoco.MjData(model)
joints = ARM_JOINTS["left"] + ARM_JOINTS["right"]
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
