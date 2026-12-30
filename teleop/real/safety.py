"""Motor safety helpers for arm_bridge.py, robonex-sdk-python only.

Copied unchanged from robonex_rl_lab f7f064e: deploy/sim2real/safety.py (limiter, enable, preflight, runtime
checks, brake and stop) and deploy/sim2real/bench.py (CAN channel checks, tables). Left out: legs, foot roll,
MuJoCo model checks, isaac2real-only parts. Refresh by hand when the rl_lab originals change.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import signal
import threading
import time

import can
from robonex_sdk_py.robot.buses import CAN_BITRATE, bus_map_path
from robonex_sdk_py.robot.joints import ALL_MOTORS, MOTOR_BY_ID
from robonex_sdk_py.robot.joints import channel_for_motor_id as channel_for_id
from robonex_sdk_py.robstride.motor import FeedbackHub, Motor, drain
from robonex_sdk_py.robstride.protocol import (
    COMM_ENABLE,
    COMM_FEEDBACK,
    COMM_OPERATION,
    COMM_PARAMETER_READ,
    COMM_PARAMETER_WRITE,
    COMM_SET_CAN_ID,
    COMM_SET_ZERO,
    COMM_STOP,
    HOST_ID,
    clamp,
    parse_arbitration_id,
)
from robonex_sdk_py.robstride.specs import MOTOR_SPECS as SPECS

JOINT_MAP = {joint.motor_id: joint.hardware_name for joint in ALL_MOTORS}
MOTOR_MODELS = {joint.motor_id: joint.motor_model for joint in ALL_MOTORS}


MODE_RUNNING = 2


FOREIGN_CONTROL_TYPES = {
    COMM_OPERATION: "MIT",
    COMM_ENABLE: "enable",
    COMM_STOP: "stop",
    COMM_SET_ZERO: "set zero",
    COMM_SET_CAN_ID: "set ID",
    COMM_PARAMETER_WRITE: "parameter write",
}


def wrap_to_pi(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def align_angle(current, target):
    return current + wrap_to_pi(target - current)


@dataclass
class AxisLimiter:

    position: float
    velocity: float = 0.0

    def step(self, target: float, dt: float, max_speed: float, max_accel: float):
        if not all(math.isfinite(v) for v in (target, dt, max_speed, max_accel)):
            raise ValueError("rate limiter received a non-finite value")
        if dt <= 0.0 or max_speed <= 0.0 or max_accel <= 0.0:
            raise ValueError("dt, max_speed and max_accel must be positive")

        error = target - self.position
        if abs(error) <= 1e-12 and abs(self.velocity) <= 1e-12:
            self.position = target
            self.velocity = 0.0
            return self.position, self.velocity

        braking_speed = max(
            0.0,
            math.sqrt((max_accel * dt) ** 2 + 2.0 * max_accel * abs(error))
            - max_accel * dt,
        )
        desired_velocity = math.copysign(min(max_speed, braking_speed), error)
        dv = clamp(desired_velocity - self.velocity, -max_accel * dt, max_accel * dt)
        next_velocity = clamp(self.velocity + dv, -max_speed, max_speed)
        next_position = self.position + next_velocity * dt

        if error * (target - next_position) <= 0.0:
            next_position = target
            next_velocity = 0.0

        self.position = next_position
        self.velocity = next_velocity
        return self.position, self.velocity


def safe_limits(motor_ids, margin_rad, limits):
    result = {}
    for mid in motor_ids:
        lower, upper = limits[mid]
        inner = (lower + margin_rad, upper - margin_rad)
        if inner[0] >= inner[1]:
            raise ValueError(f"ID {mid}: limit margin is larger than the joint range")
        result[mid] = inner
    return result


def open_hardware(motor_ids, interface, host_id):
    buses = {}
    motors = {}
    channels = sorted({channel_for_id(mid) for mid in motor_ids})
    try:
        for channel in channels:
            buses[channel] = can.Bus(channel=channel, interface=interface, receive_own_messages=False)
        for mid in motor_ids:
            motors[mid] = Motor(
                buses[channel_for_id(mid)], mid, SPECS[MOTOR_MODELS[mid]], host_id=host_id
            )
    except Exception:
        for bus in buses.values():
            try:
                bus.shutdown()
            except Exception:
                pass
        raise
    hubs = {
        channel: TimestampedFeedbackHub(
            bus,
            [motor for mid, motor in motors.items() if channel_for_id(mid) == channel],
            host_id,
            channel=channel,
        )
        for channel, bus in buses.items()
    }
    return buses, motors, hubs


class TimestampedFeedbackHub(FeedbackHub):
    last_pump_frames = 0
    total_frames = 0

    def __init__(self, bus, motors, host_id=HOST_ID, channel=None):
        super().__init__(bus, motors, host_id)
        self.channel = channel
        self.foreign_frames = {"reads": 0, "control": 0, "other": 0}
        self.short_own_frames = 0
        self.foreign_control = None
        self.reader_warned = False

    def route(self, msg, now=None):
        motor = super().route(msg, now)
        if motor is None:
            if self.own_short_frame(msg):
                self.short_own_frames += 1
            else:
                self.classify_foreign(msg)
        return motor

    def own_short_frame(self, msg):
        if not msg.is_extended_id or getattr(msg, "is_error_frame", False) or len(msg.data) >= 8:
            return False
        comm_type, data16, destination = parse_arbitration_id(msg.arbitration_id)
        return comm_type == COMM_FEEDBACK and destination == self.host_id and (data16 & 0xFF) in self.motors

    def classify_foreign(self, msg):
        if not msg.is_extended_id or getattr(msg, "is_error_frame", False):
            self.foreign_frames["other"] += 1
            return
        comm_type, _, target_id = parse_arbitration_id(msg.arbitration_id)
        motor = self.motors.get(target_id)
        if motor is not None and comm_type in FOREIGN_CONTROL_TYPES:
            self.foreign_frames["control"] += 1
            reason = (
                f"foreign {FOREIGN_CONTROL_TYPES[comm_type]} frame (comm type 0x{comm_type:02x}) to motor ID "
                f"{target_id} on {self.channel}: another program is commanding this motor"
            )
            if self.foreign_control is None:
                self.foreign_control = reason
            if getattr(motor, "foreign_control", None) is None:
                motor.foreign_control = reason
        elif motor is not None and comm_type == COMM_PARAMETER_READ:
            self.foreign_frames["reads"] += 1
            if not self.reader_warned:
                self.reader_warned = True
                print(
                    f"\nWarning: foreign parameter read (comm type 0x{comm_type:02x}) to motor ID {target_id} on "
                    f"{self.channel}: another program is polling the motors; the run continues "
                    "(counted in end.foreign_frames)"
                )
        else:
            self.foreign_frames["other"] += 1

    def pump(self, max_frames=512):
        now = time.monotonic()
        received = 0
        try:
            for _ in range(max_frames):
                msg = self.bus.recv(timeout=0.0)
                if msg is None:
                    return
                received += 1
                motor = self.route(msg, now)
                if motor is not None and getattr(motor, "last_feedback_time", None) == now:
                    motor.last_rx_kernel_time = msg.timestamp
        finally:
            self.last_pump_frames = received
            self.total_frames += received


def gain_for(gains, motor_id):
    """Accept either a scalar gain or a per-motor {id: value} mapping."""
    if isinstance(gains, dict):
        return gains[motor_id]
    return gains


def enable_with_runtime_feedback(motors, hubs, kp, kd, limits, enabled_out=None, reference=None,
                                 max_deviation=None, hold_targets=None, hold_window=None):
    starts = {}
    enabled_ids = enabled_out if enabled_out is not None else []

    stop_errors = []
    for mid, motor in motors.items():
        try:
            motor.stop()
        except (OSError, can.CanError) as error:
            stop_errors.append(f"ID {mid}: {error}")
    if stop_errors:
        raise RuntimeError("Preflight stop failed: " + "; ".join(stop_errors))
    time.sleep(0.05)
    for hub in hubs.values():
        drain(hub.bus)

    for mid in sorted(motors):
        motor = motors[mid]
        motor.write_run_mode_operation()
        time.sleep(0.005)
        motor.enable()
        enabled_ids.append(mid)
        hub = hubs[channel_for_id(mid)]
        start = hub.wait_for(mid, timeout=0.3)
        if start is None:
            error = RuntimeError(f"ID {mid} has no type-0x02 feedback after enable")
            error.enabled_ids = enabled_ids
            raise error
        lower, upper = limits[mid]
        wrapped = wrap_to_pi(start) if math.isfinite(start) else start
        if math.isfinite(start) and abs(start) > math.pi:
            error = RuntimeError(
                f"ID {mid} type-0x02 position {math.degrees(start):+.3f}deg is outside "
                "-180..+180 deg; set zero_sta=1 (0x7029) on this motor"
            )
            error.enabled_ids = enabled_ids
            raise error
        if not math.isfinite(start) or not lower <= wrapped <= upper:
            error = RuntimeError(
                f"ID {mid} feedback is non-finite or outside the safe range after enable: "
                f"{math.degrees(start):+.3f}deg (wrap {math.degrees(wrapped):+.3f}deg)"
            )
            error.enabled_ids = enabled_ids
            raise error
        blocked = start_gate_reason(mid, start, reference, max_deviation, hold_targets, hold_window)
        if blocked:
            error = RuntimeError(blocked)
            error.enabled_ids = enabled_ids
            raise error
        starts[mid] = start
        motor.control(
            pos=start, vel=0.0,
            kp=gain_for(kp, mid), kd=gain_for(kd, mid), torque=0.0,
        )
        deadline = time.monotonic() + 0.3
        while motor.last_mode_status != MODE_RUNNING and time.monotonic() < deadline:
            if hub.wait_for(mid, timeout=max(0.0, deadline - time.monotonic())) is None:
                break
        if motor.last_mode_status != MODE_RUNNING:
            error = RuntimeError(
                f"ID {mid} is not running after enable "
                f"(mode {motor.last_mode_status}, expected {MODE_RUNNING})"
            )
            error.enabled_ids = enabled_ids
            raise error
    return starts, enabled_ids


def start_gate_reason(mid, start, reference, max_deviation, hold_targets, hold_window):
    if hold_targets and mid in hold_targets:
        reason = hold_window_reason(mid, start, hold_targets[mid], hold_window, "type-0x02 position at enable")
        if reason:
            return reason
    if reference is None or max_deviation is None:
        return None
    expected = reference.get(mid)
    if expected is None or not math.isfinite(expected):
        return f"ID {mid} has no start reference reading to compare its type-0x02 position with"
    delta = wrap_to_pi(start - expected)
    if abs(delta) > max_deviation:
        return (
            f"ID {mid} type-0x02 position at enable {math.degrees(start):+.2f} deg differs from the start re-check "
            f"{math.degrees(expected):+.2f} deg by {math.degrees(delta):+.2f} deg (limit {math.degrees(max_deviation):.0f} "
            "deg); the joint moved after the check, keep the robot still until the motors are enabled"
        )
    return None


def hold_window_reason(mid, position, target, window, source):
    delta = wrap_to_pi(position - target)
    if abs(delta) <= window:
        return None
    return (
        f"ID {mid} {source} {math.degrees(position):+.2f} deg is {math.degrees(delta):+.2f} deg from its hold pose "
        f"{math.degrees(target):+.2f} deg (window {math.degrees(window):.0f} deg); move it by hand to its hold pose"
    )


def inspect_zero_positions(motors, tolerance_rad, limits):
    print("\nPreflight zero-position check using read-only mechPos:")
    blocking_failures = []
    measured = {}
    print(f"  {'ID':>2} {'joint':<18} {'raw/wrap':>18} {'move to zero':>15}  status")
    for mid in sorted(motors):
        position = motors[mid].read_mech_position(timeout=0.3)
        measured[mid] = position
        if position is None:
            blocking_failures.append(f"ID {mid} gave no mechPos (no reply, or a fail-status reply)")
            print(f"  {mid:>2} {JOINT_MAP[mid]:<18} {'no mechPos':>15} {'--':>15}  BLOCK")
            continue
        if not math.isfinite(position):
            blocking_failures.append(f"ID {mid} mechPos is NaN or infinite")
            print(f"  {mid:>2} {JOINT_MAP[mid]:<18} {'NaN/inf':>15} {'--':>15}  BLOCK")
            continue
        wrapped = wrap_to_pi(position)
        degrees = math.degrees(position)
        wrapped_deg = math.degrees(wrapped)
        lower, upper = limits[mid]
        if abs(position) > math.pi:
            status = "BLOCK"
            blocking_failures.append(
                f"ID {mid} raw mechPos {degrees:+.3f} deg is outside -180..+180 deg; "
                "set zero_sta=1 (0x7029) on this motor"
            )
        elif not lower <= wrapped <= upper:
            status = "BLOCK"
            blocking_failures.append(
                f"ID {mid} {degrees:+.3f} deg (wrapped {wrapped_deg:+.3f} deg) is outside "
                f"{math.degrees(lower):+.3f}..{math.degrees(upper):+.3f} deg"
            )
        elif abs(wrapped) <= tolerance_rad:
            status = "near zero"
        else:
            status = "will move to zero"
        print(
            f"  {mid:>2} {JOINT_MAP[mid]:<18} "
            f"{degrees:+7.2f}/{wrapped_deg:+7.2f}deg "
            f"{(-wrapped_deg):+11.3f} deg  {status}"
        )
    return measured, blocking_failures


def runtime_safety_reason(motors, commands, limits, now, args):
    for mid, motor in motors.items():
        foreign = getattr(motor, "foreign_control", None)
        if foreign:
            return foreign
        if motor.last_feedback_time <= 0.0 or motor.last_position is None:
            return f"ID {mid} never received type-0x02 feedback"
        age = now - motor.last_feedback_time
        if age > args.feedback_timeout:
            return f"ID {mid} feedback timeout ({age:.3f} s > {args.feedback_timeout:.3f} s)"
        if motor.last_mode_status != MODE_RUNNING:
            return f"ID {mid} left run mode (mode {motor.last_mode_status})"
        if not all(math.isfinite(v) for v in (
            motor.last_position, motor.last_velocity, motor.last_torque, motor.last_temp
        )):
            return f"ID {mid} feedback contains NaN or infinity"
        if abs(motor.last_velocity) > args.overspeed:
            return f"ID {mid} overspeed ({motor.last_velocity:+.3f} rad/s)"
        if motor.last_temp >= args.max_temp:
            return f"ID {mid} overtemperature ({motor.last_temp:.1f} degC)"
        lower, upper = limits[mid]
        wrapped = wrap_to_pi(motor.last_position)
        if not lower <= wrapped <= upper:
            return (
                f"ID {mid} left the safe joint range ("
                f"{math.degrees(motor.last_position):+.2f}deg "
                f"wrap {math.degrees(wrapped):+.2f}deg, "
                f"allowed {math.degrees(lower):+.2f}..{math.degrees(upper):+.2f} deg)"
            )
        if mid in commands:
            error = wrap_to_pi(commands[mid] - motor.last_position)
            if abs(error) > math.radians(args.max_error_deg):
                return f"ID {mid} tracking error is too large ({math.degrees(error):+.2f} deg)"
    return None


STOP_SIGNALS = (signal.SIGTERM, signal.SIGHUP)


MASKED_SIGNALS = (signal.SIGINT,) + STOP_SIGNALS


def _stop_on_signal(signum, _frame):
    for sig in STOP_SIGNALS:
        signal.signal(sig, signal.SIG_IGN)
    raise KeyboardInterrupt(f"signal {signum}")


def install_stop_signals():
    if threading.current_thread() is not threading.main_thread():
        return {}
    return {sig: signal.signal(sig, _stop_on_signal) for sig in STOP_SIGNALS}


def mask_signals():
    if threading.current_thread() is not threading.main_thread():
        return {}
    return {sig: signal.signal(sig, signal.SIG_IGN) for sig in MASKED_SIGNALS}


def restore_signals(previous):
    for sig, handler in previous.items():
        signal.signal(sig, handler)


def brake_and_stop(motors, buses, enabled_ids, stop_ids, duration, kd, observe=None):
    previous = mask_signals()
    try:
        return _brake_and_stop(motors, buses, enabled_ids, stop_ids, duration, kd, observe)
    finally:
        restore_signals(previous)


def _call_observer(observe, errors):
    if observe is None:
        return
    try:
        observe()
    except Exception as error:
        errors.append(f"{type(error).__name__}: {error}")


def _brake_and_stop(motors, buses, enabled_ids, stop_ids, duration, kd, observe=None):
    damping_errors = {}
    stop_errors = {}
    stop_sent = []
    observe_errors = []
    enabled = [mid for mid in sorted(set(enabled_ids)) if mid in motors]
    try:
        if enabled and duration > 0.0:
            deadline = time.monotonic() + duration
            try:
                while time.monotonic() < deadline:
                    for mid in enabled:
                        try:
                            motor = motors[mid]
                            motor.control(
                                pos=0.0, vel=0.0, kp=0.0,
                                kd=min(gain_for(kd, mid), motor.spec.kd_max), torque=0.0,
                            )
                        except Exception as error:
                            damping_errors[mid] = error

                    time.sleep(0.01)
                    _call_observer(observe, observe_errors)
            except KeyboardInterrupt:
                pass
    finally:
        for mid in sorted(set(stop_ids)):
            motor = motors.get(mid)
            if motor is None:
                continue
            try:
                motor.stop()
            except (Exception, KeyboardInterrupt) as error:
                stop_errors[mid] = error
            else:
                stop_sent.append(mid)
        for bus in buses.values():
            try:
                bus.shutdown()
            except Exception:
                pass
    report = {
        "damped": enabled,
        "damping_errors": damping_errors,
        "stop_sent": stop_sent,
        "stop_errors": stop_errors,
    }
    if observe is not None:
        report["observe_errors"] = observe_errors
    return report


def shutdown_report_lines(report):
    """Describe a `brake_and_stop` result without claiming more than was verified."""
    lines = []
    stop_errors = report["stop_errors"]
    if stop_errors:
        failed = ", ".join(str(mid) for mid in sorted(stop_errors))
        lines.append(
            f"WARNING: the stop frame failed for ID {failed}. Those motors may still be "
            "enabled. Cut power at the supply before approaching the robot."
        )
        for mid in sorted(stop_errors):
            lines.append(f"  ID {mid} stop: {stop_errors[mid]}")
    damping_errors = report["damping_errors"]
    if damping_errors:
        failed = ", ".join(str(mid) for mid in sorted(damping_errors))
        lines.append(f"WARNING: active damping failed for ID {failed}.")
    if report["stop_sent"]:
        sent = ", ".join(str(mid) for mid in report["stop_sent"])
        lines.append(
            f"Stop frame sent to ID {sent}. The motors do not acknowledge it, so delivery "
            "is unconfirmed."
        )
    return lines


# --- CAN channel checks and tables (bench.py) ---

SYS_NET = Path("/sys/class/net")


FOREIGN_TRAFFIC_WAIT_S = 0.5


FOREIGN_HAND_CHECK = "ps -eo pid,lstart,tty,args | grep -E 'python|candump|cansend' | grep -v grep"


def format_ids(motor_ids):
    ids = sorted(set(motor_ids))
    if not ids:
        return "none"
    runs = []
    start = previous = ids[0]
    for mid in ids[1:]:
        if mid == previous + 1:
            previous = mid
            continue
        runs.append((start, previous))
        start = previous = mid
    runs.append((start, previous))
    return ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in runs)


def bus_plan(motor_ids):
    plan = {}
    for mid in sorted(motor_ids):
        joint = MOTOR_BY_ID[mid]
        entry = plan.setdefault(joint.channel, {})
        entry.setdefault(joint.group, []).append(mid)
    return dict(sorted(plan.items()))


def channel_state(channel, interface="socketcan", sys_net=SYS_NET):
    if interface != "socketcan":
        return "ok"
    device = Path(sys_net) / channel
    if not device.exists():
        return "missing"
    try:
        flags = int((device / "flags").read_text().strip(), 16)
    except (OSError, ValueError):
        return "ok"
    return "ok" if flags & 0x1 else "down"


def channel_packets(channel, sys_net=SYS_NET):
    statistics = Path(sys_net) / channel / "statistics"
    return tuple(int((statistics / name).read_text().strip()) for name in ("tx_packets", "rx_packets"))


def foreign_traffic_lines(motor_ids, interface="socketcan", sys_net=SYS_NET, wait_s=FOREIGN_TRAFFIC_WAIT_S,
                          sleep=time.sleep):
    if interface != "socketcan":
        return []
    channels = [channel for channel in bus_plan(motor_ids) if (Path(sys_net) / channel).exists()]
    if not channels:
        return []
    before = {}
    lines = []
    for channel in channels:
        try:
            before[channel] = channel_packets(channel, sys_net)
        except (OSError, ValueError) as error:
            lines.append(f"{channel}: cannot read tx/rx packet counters ({error})")
    sleep(wait_s)
    for channel, (tx0, rx0) in before.items():
        try:
            tx1, rx1 = channel_packets(channel, sys_net)
        except (OSError, ValueError) as error:
            lines.append(f"{channel}: cannot read tx/rx packet counters ({error})")
            continue
        if tx1 != tx0 or rx1 != rx0:
            lines.append(
                f"{channel}: {(tx1 - tx0) / wait_s:.0f} tx/s, {(rx1 - rx0) / wait_s:.0f} rx/s "
                "while this program has not opened it"
            )
    return lines


def check_foreign_traffic(motor_ids, interface="socketcan", allow=False, sys_net=SYS_NET,
                          wait_s=FOREIGN_TRAFFIC_WAIT_S, sleep=time.sleep):
    lines = foreign_traffic_lines(motor_ids, interface, sys_net, wait_s, sleep)
    if not lines:
        return []
    text = (
        "CAN traffic before this program opened the bus (another program is using it):\n  "
        + "\n  ".join(lines)
        + f"\n  Find it by hand: {FOREIGN_HAND_CHECK}"
    )
    if not allow:
        raise RuntimeError(
            text + "\n  Stop that program first; --allow-foreign-readers runs anyway (bench use only)."
        )
    print("Warning: " + text + "\n  Continuing because of --allow-foreign-readers.")
    return lines


def up_command(channel):
    return f"sudo ip link set {channel} up type can bitrate {CAN_BITRATE}"


def channel_fix_lines(channel, groups, state):
    users = ", ".join(f"{group} {format_ids(ids)}" for group, ids in groups.items())
    reason = {
        "missing": f"no such interface on this machine (adapter unplugged, or wrong name in {bus_map_path()})",
        "down": "interface is down",
    }.get(state, state)
    return [f"{channel}: {reason}; needed by {users}", f"    {up_command(channel)}"]


def channel_problems(motor_ids, interface="socketcan", sys_net=SYS_NET):
    lines = []
    for channel, groups in bus_plan(motor_ids).items():
        state = channel_state(channel, interface, sys_net)
        if state != "ok":
            lines.extend(channel_fix_lines(channel, groups, state))
    return lines


def open_checked(open_hardware, motor_ids, interface, host_id, sys_net=SYS_NET):
    problems = channel_problems(motor_ids, interface, sys_net)
    if problems:
        raise RuntimeError("CAN channel not ready:\n  " + "\n  ".join(problems))
    try:
        return open_hardware(motor_ids, interface, host_id)
    except (OSError, can.CanError) as error:
        lines = []
        for channel, groups in bus_plan(motor_ids).items():
            lines.extend(channel_fix_lines(channel, groups, "could not be opened"))
        raise RuntimeError(f"Could not open CAN ({error}):\n  " + "\n  ".join(lines)) from None


def print_table(headers, rows, indent="  "):
    widths = [max([len(str(header))] + [len(str(row[i])) for row in rows]) for i, header in enumerate(headers)]
    for line in (headers, *rows):
        cells = [
            f"{str(cell):<{widths[i]}}" if i == 1 else f"{str(cell):>{widths[i]}}"
            for i, cell in enumerate(line)
        ]
        print(indent + " ".join(cells).rstrip())


def deg_text(radians, width=8):
    if radians is None:
        return "--"
    return f"{math.degrees(radians):+{width}.2f}deg"
