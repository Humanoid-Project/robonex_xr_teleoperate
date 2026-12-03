"""Quest 3 -> real RoboNex Ver.3 arms.

Runs the sim/robonex_ver3 teleop on this computer and sends its arm joint angles (= motor positions, same
joints, axes and zeros as the deploy model) over UDP to robonex_rl_lab's mujoco_to_real.py --remote.
That program owns the CAN buses and every motor safety step: preflight zero check, Enter confirmation,
move to zero, speed / acceleration limiter, joint limits, hold when targets stop, brake and stop.
This file opens no CAN bus.

  robot computer:  python3 deploy/etc/mujoco_real_bridge/mujoco_to_real.py --motor-id arms \
                       --allow-placeholder-limits --remote <this computer>
  this computer:   python quest_to_real.py --robot-host <robot computer>
  check, no robot: python quest_to_real.py --self-test
"""
import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "sim" / "robonex_ver3"))
RL_LAB = Path(os.environ.get("ROBONEX_RL_LAB_ROOT", REPO.parent / "robonex_rl_lab"))
sys.path.insert(0, str(RL_LAB / "deploy" / "etc" / "mujoco_real_bridge"))

import mujoco
import mujoco.viewer

import teleop
from robot import ARM_JOINTS, load_model
from slider_link import TargetSender

VARIANT = "ver3"       # robot_defs VER3.name; mujoco_to_real.py drops packets of another variant
STATUS_FRESH_S = 0.5   # robot status older than this is ignored (it is sent every 0.1 s)


class RealLink:
    """on_tick for teleop.control_loop: send the arm joints, follow the robot's sync requests."""

    def __init__(self, host, model, out=print):
        self.sender = TargetSender(host, VARIANT)
        self.adr = {j.removesuffix("_joint"): int(model.jnt_qposadr[model.joint(j).id])
                    for side in ARM_JOINTS for j in ARM_JOINTS[side]}   # actuator name -> qpos index
        self.status, self.status_at, self.printed = None, -1e9, 0.0
        self.out = out

    def __call__(self, t, qpos):
        status = self.sender.poll_status()
        now = time.monotonic()
        if status is not None:
            self.status, self.status_at = status, now
        fresh = self.status if now - self.status_at < STATUS_FRESH_S else None
        sync = (fresh or {}).get("sync")
        if sync:
            # The robot holds until our targets match its current command (0.5 deg). Put the sim arms
            # there and hold them; once the robot tracks again, grip-press moves the arms as usual.
            q = t.ik.config.q.copy()
            for name, value in sync.items():
                if name in self.adr:
                    q[self.adr[name]] = value
            t.ik.config.update(q)
            for side in t.ik.sides:
                t.hold[side], t.engaged[side] = t.ik.hand_pose(side), False
            qpos[:] = q
        self.sender.send({name: float(qpos[a]) for name, a in self.adr.items()})
        if now - self.printed >= 1.0:
            self.printed = now
            self.out("robot: no status" if fresh is None else f"robot {fresh.get('state')}: {fresh.get('note')}")


def self_test():
    """Loopback against slider_link's own receiver: packet names and values, then a sync request."""
    import numpy as np
    from slider_link import TargetBox, TargetReceiver

    box = TargetBox()
    rx = TargetReceiver("127.0.0.1", VARIANT, box)
    rx.start()
    model = load_model()
    t = teleop.Teleop(model)
    link = RealLink("127.0.0.1", model, out=lambda _: None)
    try:
        q = t.step({}, False)
        link(t, q)
        time.sleep(0.2)
        targets = box.latest()[0]
        assert set(targets) == set(link.adr) and len(targets) == 10, sorted(targets)
        assert all(abs(targets[n] - q[a]) < 1e-9 for n, a in link.adr.items())

        sync = {name: 0.0 for name in link.adr}
        sync["left_elbow"], sync["right_shoulder_pitch"] = -0.5, 0.4
        rx.send_status("syncing", "test", [], sync)
        time.sleep(0.2)
        q = t.step({}, False)
        link(t, q)
        time.sleep(0.2)
        targets = box.latest()[0]
        assert np.isclose(targets["left_elbow"], -0.5) and np.isclose(targets["right_shoulder_pitch"], 0.4)
        assert np.isclose(t.ik.config.q[link.adr["left_elbow"]], -0.5)
        # Next IK step holds the synced pose instead of springing back.
        q = t.step({}, False)
        assert abs(q[link.adr["left_elbow"]] + 0.5) < 0.01, q[link.adr["left_elbow"]]
    finally:
        rx.close()
        link.sender.close()
    print("OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot-host", help="computer running mujoco_to_real.py --remote <this computer>")
    parser.add_argument("--self-test", action="store_true", help="loopback check, no robot, no Quest")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not args.robot_host:
        parser.error("--robot-host is required")
    teleop.self_check()
    stop = teleop.start_server_thread()
    model = load_model()
    data = mujoco.MjData(model)
    link = RealLink(args.robot_host, model)
    print(f"sending arm targets to {args.robot_host} (UDP {link.sender.address[1]}); "
          "closing the viewer makes the robot hold its position")
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            teleop.control_loop(model, data, viewer, on_tick=link)
    finally:
        link.sender.close()
        stop.set()
        sys.stdout.flush()
        os._exit(0)   # same MuJoCo 4.0.1 viewer shutdown segfault as teleop.py


if __name__ == "__main__":
    main()
