"""arm_bridge.py end to end with fake motors (no CAN): start -> zero -> sync -> track (left elbow -0.4 rad), then every
way to stop: q on the laptop, Ctrl-C near zero, Ctrl-C away from zero (parks until q, a second Ctrl-C or a hard
fault), an overspeed safety stop (parks until q) and a hard fault during its hold.

  python test_arm_bridge.py    # needs robonex-sdk-python, like arm_bridge.py
"""
import _thread
import math
import threading
import time

import arm_bridge
from udp_link import TargetSender


class FakeBus:
    def recv(self, timeout=0.0):
        return None

    def shutdown(self):
        pass


class FakeMotor:
    """Follows the commanded position at once; feedback is refreshed by FakeHub.pump."""

    def __init__(self, mid, start):
        self.motor_id, self.spec = mid, arm_bridge.SPECS[arm_bridge.MOTOR_BY_ID[mid].motor_model]
        self.last_position, self.last_velocity, self.last_torque, self.last_temp = start, 0.0, 0.0, 30.0
        self.last_mode_status, self.last_feedback_time, self.stopped = 0, 0.0, False
        self.history = []   # (time, commanded position) of position-holding (kp > 0) commands

    def read_mech_position(self, timeout=0.3):
        return self.last_position

    def stop(self, clear_fault=False):
        self.last_mode_status, self.stopped = 0, True

    def write_run_mode_operation(self):
        pass

    def enable(self):
        self.last_mode_status, self.last_feedback_time = 2, time.monotonic()

    def control(self, pos, vel, kp, kd, torque):
        if kp > 0.0:   # kp 0 = brake_and_stop's damping-only frames, not a position command
            self.history.append((time.monotonic(), pos))
            self.last_position, self.last_velocity = pos, vel


class FakeHub:
    def __init__(self, motors):
        self.motors, self.bus = motors, FakeBus()

    def pump(self, max_frames=512):
        for motor in self.motors.values():
            if motor.last_mode_status == 2:
                motor.last_feedback_time = time.monotonic()
            if getattr(motor, "spike", False):   # injected inside pump, so the bridge always sees it
                motor.last_velocity, motor.spike = 9.3, False
            if getattr(motor, "temp_fault", False):
                motor.last_temp = 90.0   # over max_temp: a hard fault

    def wait_for(self, motor_id, timeout):
        self.pump()
        return self.motors[motor_id].last_position


def laptop(stop, seen, goal, q):
    """Stands in for quest_to_real.py: answers sync requests, asks for the goal, after q goes to zero and stops."""
    sender = TargetSender("127.0.0.1", arm_bridge.VARIANT)
    targets = {arm_bridge.JOINT_MAP[mid]: 0.0 for mid in range(16, 26)}
    state = sync = None
    while not stop.is_set():
        status = sender.poll_status()
        if status is not None:
            state, sync = status.get("state"), status.get("sync")
            seen.append(state)
        homing = q.is_set()
        if sync:
            targets = dict(sync)
        elif homing:
            targets = {n: math.copysign(max(0.0, abs(v) - 0.01), v) for n, v in targets.items()}
        elif "tracking" in seen:
            targets["left_elbow"] = goal
        sender.send(targets, homing=homing, stop=homing and not any(targets.values()))
        time.sleep(0.02)
    sender.close()


def visits(history, points, tol=1e-3):
    """Commanded positions pass every point, in order; returns the time each was first reached."""
    times, i = [], 0
    for t, pos in history:
        if i < len(points) and abs(pos - points[i]) < tol:
            times.append(t)
            i += 1
    return times if i == len(points) else None


def run(name, goal=-0.4, ctrl_c=0, overspeed=False, hard_fault=False, q=False, lowered=True):
    motors = {mid: FakeMotor(mid, start=0.3 if mid == 23 else 0.0) for mid in range(16, 26)}
    hub = FakeHub(motors)
    arm_bridge.open_checked = lambda *_a, **_k: ({"fake": FakeBus()}, motors, {"can2": hub, "can3": hub})
    arm_bridge.check_foreign_traffic = lambda *_a, **_k: []
    arm_bridge.confirm_hardware = lambda *_a, **_k: None
    arm_bridge.enable_with_runtime_feedback.__globals__["channel_for_id"] = lambda mid: "can2"
    arm_bridge.enable_with_runtime_feedback.__globals__["drain"] = lambda bus: 0
    arm_bridge.wait_for_restart = lambda: (_ for _ in ()).throw(KeyboardInterrupt)   # quit at the restart prompt

    stop, press_q, seen, errors = threading.Event(), threading.Event(), [], []
    elbow = motors[19]
    threading.Thread(target=laptop, args=(stop, seen, goal, press_q), daemon=True).start()

    def wait(condition, what):
        end = time.monotonic() + 8.0
        while not condition():
            if time.monotonic() > end:
                errors.append(f"timeout: {what}, states {seen[-3:]}")
                _thread.interrupt_main()
                return
            time.sleep(0.01)

    def operator():
        wait(lambda: "tracking" in seen and abs(elbow.last_position - goal) < 1e-6, "tracking")
        if ctrl_c:
            _thread.interrupt_main()
        if overspeed:
            motors[23].spike = True
        if (ctrl_c or overspeed) and abs(goal) > 0.1:
            wait(lambda: seen[-1] == "parked", "parked")
            time.sleep(1.0)
            if abs(elbow.last_position - goal) > 1e-6:
                errors.append(f"moved while parked: {elbow.last_position}")
            if "stopping" in seen:
                errors.append("lowered while parked")
        if hard_fault:
            motors[17].temp_fault = True
        if ctrl_c == 2:
            _thread.interrupt_main()
        if q:
            press_q.set()
    threading.Thread(target=operator, daemon=True).start()

    for motor in motors.values():
        motor.stopped = False
    t0 = time.monotonic()
    arm_bridge.main(["--remote", "127.0.0.1"])
    stop.set()

    assert not errors, errors
    assert all(m.stopped and m.last_mode_status == 0 for m in motors.values())
    if lowered:
        assert visits(elbow.history, [goal, 0.0, arm_bridge.REST_POSE[19]]), "not lowered via zero"
        assert all(abs(m.last_position - arm_bridge.REST_POSE[mid]) < math.radians(3.0)
                   for mid, m in motors.items()), {mid: round(m.last_position, 3) for mid, m in motors.items()}
    else:
        assert visits(elbow.history, [goal, 0.0]) is None and abs(elbow.last_position - goal) < 1e-6, "moved"
    print(f"OK {name} ({time.monotonic() - t0:.1f} s; states seen: {sorted({s for s in seen if s})})")


if __name__ == "__main__":
    run("q", q=True)
    run("Ctrl-C near zero", goal=-0.05, ctrl_c=1)
    run("Ctrl-C away from zero, then q", ctrl_c=1, q=True)
    run("Ctrl-C twice away from zero", ctrl_c=2, lowered=False)
    run("Ctrl-C away from zero, then overtemperature", ctrl_c=1, hard_fault=True, lowered=False)
    run("overspeed, then q", overspeed=True, q=True)
    run("overspeed, then overtemperature", overspeed=True, hard_fault=True, lowered=False)
