"""arm_bridge.py end to end with fake motors (no CAN): start -> zero -> sync -> track -> Ctrl-C -> zero -> stop.

  python test_arm_bridge.py    # needs robonex-sdk-python, like arm_bridge.py
"""
import _thread
import math
import threading
import time

import arm_bridge
from slider_link import TargetSender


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

    def read_mech_position(self, timeout=0.3):
        return self.last_position

    def stop(self, clear_fault=False):
        self.last_mode_status, self.stopped = 0, True

    def write_run_mode_operation(self):
        pass

    def enable(self):
        self.last_mode_status, self.last_feedback_time = 2, time.monotonic()

    def control(self, pos, vel, kp, kd, torque):
        if kp > 0.0:
            self.last_position, self.last_velocity = pos, vel


class FakeHub:
    def __init__(self, motors):
        self.motors, self.bus = motors, FakeBus()

    def pump(self, max_frames=512):
        for motor in self.motors.values():
            if motor.last_mode_status == 2:
                motor.last_feedback_time = time.monotonic()

    def wait_for(self, motor_id, timeout):
        self.pump()
        return self.motors[motor_id].last_position


def laptop(stop, seen):
    """Stands in for quest_to_real.py: answers sync requests, then asks for elbow -0.4 rad."""
    sender = TargetSender("127.0.0.1", arm_bridge.VARIANT)
    names = [arm_bridge.JOINT_MAP[mid] for mid in range(16, 26)]
    sync = None
    while not stop.is_set():
        status = sender.poll_status()
        if status is not None:
            seen.add(status.get("state"))
            sync = status.get("sync") or (None if status.get("state") == "tracking" else sync)
        targets = dict(sync) if sync else {name: 0.0 for name in names}
        if not sync and "tracking" in seen:
            targets["left_elbow"] = -0.4
        sender.send(targets)
        time.sleep(0.02)
    sender.close()


def main():
    motors = {mid: FakeMotor(mid, start=0.3 if mid == 23 else 0.0) for mid in range(16, 26)}
    hub = FakeHub(motors)
    arm_bridge.open_checked = lambda *_a, **_k: ({"fake": FakeBus()}, motors, {"can2": hub, "can3": hub})
    arm_bridge.check_foreign_traffic = lambda *_a, **_k: []
    arm_bridge.confirm_hardware = lambda *_a, **_k: None
    arm_bridge.enable_with_runtime_feedback.__globals__["channel_for_id"] = lambda mid: "can2"
    arm_bridge.enable_with_runtime_feedback.__globals__["drain"] = lambda bus: 0

    stop, seen, peak = threading.Event(), set(), {}
    sender = threading.Thread(target=laptop, args=(stop, seen), daemon=True)
    sender.start()

    def interrupt_after_tracking():
        while not (seen >= {"tracking"} and abs(motors[19].last_position + 0.4) < 1e-6):
            peak[19] = min(peak.get(19, 0.0), motors[19].last_position)
            time.sleep(0.02)
        peak[19] = motors[19].last_position
        _thread.interrupt_main()   # Ctrl-C while tracking
    threading.Thread(target=interrupt_after_tracking, daemon=True).start()

    t0 = time.monotonic()
    arm_bridge.main(["--remote", "127.0.0.1"])
    stop.set()
    elapsed = time.monotonic() - t0

    assert "tracking" in seen, seen
    assert math.isclose(peak[19], -0.4, abs_tol=1e-6), peak               # left elbow followed the laptop
    assert all(abs(m.last_position) < math.radians(3.0) for m in motors.values()), \
        {mid: round(m.last_position, 3) for mid, m in motors.items()}  # back at zero before the stop
    assert all(m.stopped for m in motors.values())                     # stop frame to every motor
    print(f"OK ({elapsed:.1f} s; states seen: {sorted(s for s in seen if s)})")


if __name__ == "__main__":
    main()
