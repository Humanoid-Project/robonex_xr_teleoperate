"""Step 3 check: the right gripper picks up the cube and keeps it while the arm lifts, shakes and carries it.
No Quest: the hand follows scripted waypoints through the same IK and servos as the teleop.

  python grasp_test.py           # numbers only
  python grasp_test.py --show    # watch it in the viewer
"""
import sys
import time

import mink
import mujoco
import mujoco.viewer
import numpy as np

from ik import ArmIK
from robot import GRIPPER_CLOSED, GRIPPER_JOINTS, GRIPPER_OPEN, HAND_BODY
import scene
from scene import load_model
from teleop_g1_vla import RATE, apply

PINCH = np.array([0.155, 0.0, 0.0])   # hand frame, between the finger pads (collision meshes, 2026-12-19)
APPROACH = 0.08                       # m, come down from this far above the grasp pose


def waypoints(cube):
    """(duration s, wrist position at the end, gripper) segments. Hand orientation stays the zero pose."""
    grasp = cube + [0, 0, 0.005] - PINCH                       # fingertips clear the table
    lift = grasp + [0, 0, 0.15]
    return [(0.5, None, GRIPPER_OPEN),                         # settle
            (1.5, grasp + [0, 0, APPROACH], GRIPPER_OPEN),     # above the cube
            (1.0, grasp, GRIPPER_OPEN),                        # lower the fingers around it
            (0.7, grasp, GRIPPER_CLOSED),                      # close
            (1.0, lift, GRIPPER_CLOSED),                       # lift 15 cm
            (1.0, lift, GRIPPER_CLOSED),                       # hold
            (2.0, "shake", GRIPPER_CLOSED),                    # +-5 cm sideways at 1 Hz
            (1.0, lift + [0, -0.10, 0], GRIPPER_CLOSED)]       # carry 10 cm right, inside the work area


def follow(model, data, ik, rot, segments, viewer=None):
    """Drive the right hand through (duration s, wrist position at the end, gripper) segments with the
    hand rotation `rot`; end None holds, "shake" swings +-5 cm sideways at 1 Hz. Yields the segment index
    after every control tick; stops early if the viewer is closed."""
    grip_adr = [model.jnt_qposadr[model.joint(j).id] for j in GRIPPER_JOINTS["right"]]
    pos = ik.hand_pose("right").translation()
    for phase, (dur, end, grip) in enumerate(segments):
        start = pos.copy()
        n = int(dur * RATE)
        for k in range(1, n + 1):
            a = k / n
            if end is None:
                pos = start
            elif isinstance(end, str):
                pos = start + [0, 0.05 * np.sin(2 * np.pi * a * dur), 0]
            else:
                pos = start + a * (np.asarray(end) - start)
            q = ik.step({"right": mink.SE3.from_rotation_and_translation(rot, pos)}, 1 / RATE).copy()
            q[grip_adr] = grip
            apply(model, data, q)
            yield phase
            if viewer is not None:
                if not viewer.is_running():
                    return
                viewer.sync()
                time.sleep(1 / RATE)


def run(show=False):
    model = load_model()
    data = mujoco.MjData(model)
    scene.place(model, data, np.array(scene.CUBE_XY), 0.0, np.array(scene.CUBE_XY) + [0.0, 0.2])
    viewer = mujoco.viewer.launch_passive(model, data) if show else None
    ik = ArmIK(model, q=data.qpos)
    grip_adr = [model.jnt_qposadr[model.joint(j).id] for j in GRIPPER_JOINTS["right"]]
    cube0 = data.body("cube").xpos.copy()
    log = []   # phase, cube world pos, cube pos in hand frame, finger q
    for phase in follow(model, data, ik, ik.hand_pose("right").rotation(), waypoints(cube0), viewer):
        hand = data.body(HAND_BODY["right"])
        local = hand.xmat.reshape(3, 3).T @ (data.body("cube").xpos - hand.xpos)
        log.append((phase, data.body("cube").xpos.copy(), local, data.qpos[grip_adr].copy()))
    if viewer is not None and not viewer.is_running():
        return None

    phase = np.array([r[0] for r in log])
    world, local, fingers = (np.array([r[i] for r in log]) for i in (1, 2, 3))
    settle = np.linalg.norm(world[phase <= 2] - cube0, axis=1).max()     # before the fingers close
    ref = local[np.flatnonzero(phase == 4)[0]]                           # in hand at lift start
    slip_still = np.linalg.norm(local[(phase == 4) | (phase == 5)] - ref, axis=1).max()
    slip = np.linalg.norm(local[phase >= 4] - ref, axis=1).max()
    lifted = world[phase == 5][-1, 2] - cube0[2]
    gap_q = fingers[phase == 5][-1]
    print(f"cube before grasp: moved {settle*100:.2f} cm (approach must not push it)")
    print(f"closed fingers q {gap_q.round(4)} (open {GRIPPER_OPEN}, closed {GRIPPER_CLOSED})")
    print(f"lifted {lifted*100:.1f} cm (hand +15); slip in hand: lift/hold max {slip_still*100:.2f} cm, "
          f"with shake/carry max {slip*100:.2f} cm")
    print(f"cube final {world[-1].round(3)} (start {cube0.round(3)})")
    return {"settle": settle, "slip_still": slip_still, "slip": slip, "lifted": lifted}


if __name__ == "__main__":
    r = run(show="--show" in sys.argv)
    if r is not None:
        assert r["settle"] < 0.01, "the approach should not knock the cube"
        assert r["lifted"] > 0.12, "the cube should go up with the hand"
        assert r["slip_still"] < 0.005, "a held cube should not creep down the fingers"
        # Shaking moves the cube ~0.8 cm along the fingers, then it stays (friction and noslip do not
        # change it, 2026-12-19); the limit catches it working loose.
        assert r["slip"] < 0.015, "the cube should stay in the hand while shaken and carried"
        print("OK")
