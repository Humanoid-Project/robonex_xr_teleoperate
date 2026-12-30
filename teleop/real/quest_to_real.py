"""Quest 3 -> real RoboNex Ver.3 arms.

Runs the teleop_arm.py Ver.3 teleop on this computer and sends its arm joint angles (= motor positions, same
joints, axes and zeros as the robonex_description model) over UDP to arm_bridge.py on the robot computer.
arm_bridge.py owns the CAN buses and every motor safety step: preflight check, Enter confirmation,
move to zero, speed / acceleration limiter, joint limits, hold when targets stop, return to zero and stop.
This file opens no CAN bus.

  robot computer:  python arm_bridge.py --remote <this computer>
  this computer:   python quest_to_real.py --robot-host <robot computer>
  check, no robot: python quest_to_real.py --self-test
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import mujoco.viewer

import teleop_arm as teleop
from robot_control import robot_ver3 as robot
from udp_link import TargetSender

VARIANT = "ver3"       # arm_bridge.py (and mujoco_to_real.py) drop packets of another variant
STATUS_FRESH_S = 0.5   # robot status older than this is ignored (it is sent every 0.1 s)


class RealLink:
    """on_tick for teleop.control_loop: send the arm joints, follow the robot's sync requests."""

    def __init__(self, host, model, out=print, log_file=None):
        self.sender = TargetSender(host, VARIANT)
        self.adr = {j.removesuffix("_joint"): int(model.jnt_qposadr[model.joint(j).id])
                    for side in robot.ARM_JOINTS for j in robot.ARM_JOINTS[side]}   # actuator name -> qpos index
        self.status, self.status_at, self.printed = None, -1e9, 0.0
        self.out = out
        self.log, self.t0 = None, time.monotonic()
        if log_file is not None:
            # One row per sent tick ("sent": target = what this computer sent) and per robot status packet
            # ("robot": target the robot uses, limited command, measured position, temperature). Radians.
            names = list(self.adr)
            self.log = csv.writer(log_file)
            self.log.writerow(["t", "kind", "state"] + [f"{n}_{c}" for c in ("target", "cmd", "actual", "temp")
                                                         for n in names])

    def __call__(self, t, qpos):
        status = self.sender.poll_status()
        now = time.monotonic()
        if status is not None:
            self.status, self.status_at = status, now
            self._log_status(now, status)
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
        sent = {name: float(qpos[a]) for name, a in self.adr.items()}
        self.sender.send(sent)
        if self.log:
            self.log.writerow([f"{now - self.t0:.4f}", "sent", ""] + [f"{v:.5f}" for v in sent.values()]
                              + [""] * (3 * len(sent)))
        if now - self.printed >= 1.0:
            self.printed = now
            self.out("robot: no status" if fresh is None else f"robot {fresh.get('state')}: {fresh.get('note')}")

    def _log_status(self, now, status):
        rows = {row[1]: row for row in status.get("rows") or []}   # [id, joint, name, target, cmd, actual, temp]
        if not self.log or not rows:
            return
        cells = [[f"{v:.5f}" if (v := rows.get(n, [None] * 7)[i]) is not None else "" for n in self.adr]
                 for i in (3, 4, 5)]
        temps = [rows[n][6] if n in rows and rows[n][6] is not None else "" for n in self.adr]
        self.log.writerow([f"{now - self.t0:.4f}", "robot", status.get("state", "")] + sum(cells, []) + temps)


def self_test():
    """Loopback against udp_link's own receiver: packet names and values, then a sync request."""
    import numpy as np
    from udp_link import TargetBox, TargetReceiver

    box = TargetBox()
    rx = TargetReceiver("127.0.0.1", VARIANT, box)
    rx.start()
    model = robot.load_model()
    t = teleop.Teleop(model, robot)
    import io
    log = io.StringIO()
    link = RealLink("127.0.0.1", model, out=lambda _: None, log_file=log)
    try:
        q = t.step({}, False)
        link(t, q)
        time.sleep(0.2)
        targets = box.latest()[0]
        assert set(targets) == set(link.adr) and len(targets) == 10, sorted(targets)
        assert all(abs(targets[n] - q[a]) < 1e-9 for n, a in link.adr.items())

        sync = {name: 0.0 for name in link.adr}
        sync["left_elbow"], sync["right_shoulder_pitch"] = -0.5, 0.4
        rx.send_status("syncing", "test", [[19, "left_elbow", "left_elbow", -0.5, -0.4, -0.3, 31.0]], sync)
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
        rows = list(csv.DictReader(io.StringIO(log.getvalue())))
        robot = [r for r in rows if r["kind"] == "robot"]
        assert [r["kind"] for r in rows].count("sent") == 2 and len(robot) == 1, rows
        assert (robot[0]["state"], robot[0]["left_elbow_cmd"], robot[0]["left_elbow_temp"]) == ("syncing", "-0.40000", "31.0")
    finally:
        rx.close()
        link.sender.close()
    print("OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot-host", help="computer running arm_bridge.py --remote <this computer>")
    parser.add_argument("--self-test", action="store_true", help="loopback check, no robot, no Quest")
    parser.add_argument("--no-log", action="store_true", help="do not write logs/real_<time>.csv")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not args.robot_host:
        parser.error("--robot-host is required")
    teleop.self_check(robot)
    stop = teleop.start_server_thread()
    model = robot.load_model()
    data = mujoco.MjData(model)
    log_file = None
    if not args.no_log:
        path = Path(__file__).resolve().parent / "logs" / time.strftime("real_%Y%m%d_%H%M%S.csv")
        path.parent.mkdir(exist_ok=True)
        log_file = open(path, "w", newline="", buffering=1)   # line-buffered: os._exit below skips flushing
        print(f"logging to {path}")
    link = RealLink(args.robot_host, model, log_file=log_file)
    print(f"sending arm targets to {args.robot_host} (UDP {link.sender.address[1]}); "
          "closing the viewer makes the robot hold its position")
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            teleop.control_loop(model, data, robot, viewer, on_tick=link)
    finally:
        link.sender.close()
        if log_file:
            log_file.close()
        stop.set()
        sys.stdout.flush()
        os._exit(0)   # same MuJoCo 4.0.1 viewer shutdown segfault as teleop_arm.py


if __name__ == "__main__":
    main()
