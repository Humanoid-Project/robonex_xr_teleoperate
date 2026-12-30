"""IK + servo check, no Quest.  The right hand holds, follows a 10 cm circle, then an unreachable point.
The IK pose drives the position servos; the real hand is measured against it.

  python ik_demo.py              # viewer
  python ik_demo.py --headless   # numbers only
"""
import sys
import time

import mink
import mujoco
import mujoco.viewer
import numpy as np

from ik import ArmIK, pose
from robot import ARM_JOINTS, HAND_BODY, load_model
from teleop_g1_vla import apply

RATE = 50           # Hz, same loop rate the teleop will use
RADIUS = 0.05       # m
PERIOD = 4.0        # s per circle
HOLD_S = 1.0        # hold the start pose first (gravity sag)
CIRCLE_S = 8.0      # two circles
FAR_S = 3.0         # then reach for a point 1 m ahead


def run(show=False):
    model = load_model()
    data = mujoco.MjData(model)
    viewer = None
    if show:
        viewer = mujoco.viewer.launch_passive(model, data)
    ik = ArmIK(model, sides=("right",))
    home = ik.hand_pose("right")
    center, wxyz = home.translation(), home.rotation().wxyz
    frozen_q0 = ik.config.q.copy()

    rows, steps, prev = [], [], ik.config.q.copy()   # rows: t, goal, IK hand, real hand, IK orientation error
    n = int((HOLD_S + CIRCLE_S + FAR_S) * RATE)
    for k in range(n):
        t = k / RATE - HOLD_S
        if t < 0:
            goal = center
        elif t < CIRCLE_S:  # circle in the y-z plane, starting at the home position
            a = 2 * np.pi * t / PERIOD
            goal = center + RADIUS * np.array([0, np.cos(a) - 1, np.sin(a)])
        else:
            goal = center + np.array([1.0, 0, 0])
        q = ik.step({"right": pose(goal, wxyz)}, 1 / RATE)
        apply(model, data, q)
        hand = ik.hand_pose("right")
        ori = np.linalg.norm((home.rotation().inverse() @ hand.rotation()).log())
        rows.append((t, goal, hand.translation(), data.body(HAND_BODY["right"]).xpos.copy(), ori))
        steps.append(np.abs(q - prev).max())
        prev = q.copy()
        if viewer is not None:
            if not viewer.is_running():
                return
            viewer.sync()
            time.sleep(1 / RATE)

    t = np.array([r[0] for r in rows])
    goal, ik_hand, real = (np.array([r[i] for r in rows]) for i in (1, 2, 3))
    ori = np.array([r[4] for r in rows])
    on_circle = (t > 1.0) & (t < CIRCLE_S)   # skip the first second (start-up)
    circle = np.linalg.norm(ik_hand - goal, axis=1)[on_circle]
    far = np.linalg.norm(ik_hand - goal, axis=1)[t >= CIRCLE_S + 1.0]
    moved = np.flatnonzero(np.abs(ik.config.q - frozen_q0) > 1e-9)
    names = sorted({model.joint(int(np.searchsorted(model.jnt_qposadr, i, "right") - 1)).name
                    for i in moved})
    print(f"circle error   mean {circle.mean()*100:.2f} cm  max {circle.max()*100:.2f} cm")
    print(f"far target     error {far[-1]*100:.1f} cm (unreachable, expect large), "
          f"spread over last 2 s {np.ptp(far)*100:.2f} cm")
    print(f"hand orientation drift on circle, max {np.degrees(ori[on_circle].max()):.2f} deg")
    print(f"largest joint step per tick {max(steps):.3f} rad (limit {3.0/RATE:.3f})")
    print(f"joints that moved: {names}")
    sag = np.linalg.norm(real - ik_hand, axis=1)[np.flatnonzero(t < 0)[-1]]
    # Lag: shift of the real hand path that best matches the IK hand path on the circle.
    idx = np.flatnonzero(on_circle)
    err = [np.linalg.norm(real[idx] - ik_hand[idx - k], axis=1).mean() for k in range(10)]
    lag = int(np.argmin(err))
    track = np.linalg.norm(real - ik_hand, axis=1)[idx]
    print(f"physics: gravity sag at hold {sag*100:.2f} cm, real vs IK hand on circle "
          f"mean {track.mean()*100:.2f} max {track.max()*100:.2f} cm, lag {lag * 1000 / RATE:.0f} ms "
          f"(error after shift {err[lag]*100:.2f} cm)")
    result = {"circle": circle, "far": far, "names": names, "sag": sag, "lag_s": lag / RATE}
    return result


def body_clearance():
    """Drive the right hand into the left chest; the arm must stop outside the body."""
    from ik import collision_pairs
    model = load_model()
    data = mujoco.MjData(model)
    ik = ArmIK(model)
    mujoco.mj_forward(model, data)
    chest = data.body("pelvis").xpos + [0.05, 0.10, 0.20]
    wxyz = ik.hand_pose("right").rotation().wxyz
    arm, body = collision_pairs(model, ik.sides)[0]
    worst, ft = 1.0, np.zeros(6)
    for _ in range(150):
        data.qpos[:] = ik.step({"right": pose(chest, wxyz)}, 1 / RATE)
        mujoco.mj_forward(model, data)
        worst = min(worst, min(mujoco.mj_geomDistance(model, data, i, j, 0.2, ft)
                               for i in arm for j in body))
    print(f"right hand pushed into chest: closest arm-body gap {worst*100:+.2f} cm")
    return worst


if __name__ == "__main__":
    if "--headless" in sys.argv:
        assert body_clearance() > 0, "arm must not enter the body"
        r = run()
        assert r["circle"].max() < 0.02, "hand should stay within 2 cm on the circle"
        assert np.ptp(r["far"]) < 0.005, "hand should settle, not jitter, at an unreachable target"
        assert all(n in ARM_JOINTS["right"] for n in r["names"]), "only the driven right-arm joints may move"
        assert r["sag"] < 0.002, "servos + gravity feed-forward should hold the arm within 2 mm"
        assert r["lag_s"] <= 0.1, "real hand should follow the IK pose within 100 ms"
        print("OK")
    else:
        run(show=True)
