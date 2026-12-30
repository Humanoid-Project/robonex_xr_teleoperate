#!/usr/bin/env python3
"""Robot side of the Quest teleop: UDP arm joint targets -> RoboNex Ver.3 arm motors (IDs 16-25).

Based on robonex_rl_lab deploy/etc/mujoco_real_bridge/mujoco_to_real.py (f7f064e), --remote mode only:
arms only (no legs, no foot roll), no MuJoCo (limits and names from robonex-sdk-python), teleop speed, and a
stop near zero lowers the arms (zero, then hanging straight down) before the motors are stopped.

  python arm_bridge.py --remote <laptop IP>             # laptop runs real/quest_to_real.py
  python arm_bridge.py --remote <laptop IP> --dry-run   # print the plan, open no CAN bus

Stop: press q on the laptop. Its IK brings the arms to zero clear of the body, then this program lowers them to
hanging down, brakes and stops. The moves here do not check collisions, so Ctrl-C (or the SSH session closing) and
overspeed / tracking-error safety stops lower the arms only when they are within NEAR_ZERO_DEG of zero. Elsewhere
the arms hold ("parked") until q on the laptop, or Ctrl-C again, which stops at once (the arms may drop).
Every other safety stop stops at once.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time

import can
from robonex_sdk_py import __version__ as SDK_VERSION
from robonex_sdk_py.robot.joints import MOTOR_BY_ID, MOTOR_LIMITS_BY_ID
from robonex_sdk_py.robstride.protocol import DEFAULT_INTERFACE, HOST_ID, clamp

from safety import (
    JOINT_MAP,
    AxisLimiter,
    SPECS,
    align_angle,
    brake_and_stop,
    channel_problems,
    check_foreign_traffic,
    deg_text,
    enable_with_runtime_feedback,
    format_ids,
    inspect_zero_positions,
    install_stop_signals,
    open_checked,
    open_hardware,
    print_table,
    restore_signals,
    runtime_safety_reason,
    safe_limits,
    shutdown_report_lines,
    wrap_to_pi,
)
from udp_link import ARM_TOLERANCE_RAD, TARGET_HOLD_AFTER, TargetBox, TargetReceiver

VARIANT = "ver3"
ARM_IDS = {"left": tuple(range(16, 21)), "right": tuple(range(21, 26))}
# kp / kd per joint role: robonex_rl_lab deploy/sim2real/robot_defs/robot.py JOINT_CONTROL_GAINS (f7f064e).
ARM_GAINS = {
    "shoulder_pitch": (40.0, 2.0),
    "shoulder_roll": (40.0, 2.0),
    "shoulder_yaw": (40.0, 2.0),
    "elbow": (40.0, 2.0),
    "wrist_roll": (10.0, 0.5),
}
# Teleop tracking, tested on the robot 2026-12-03: 2.0 / 10 tripped overspeed on ID 23 (3.98 rad/s);
# 2.0 / 5.0 / 3.0 ran after that. 2026-12-07 logs at 2.0 / 8.0: target -> motor lag ~150 ms, ~65 % of it this
# limiter; ID 23 snagged (command - actual 19 deg) and sprang to 9.3 rad/s. So: speed = the laptop IK cap (3.0),
# accel 15, overspeed kept, tracking-error stop 25 -> 12 deg (normal runs: p95 ~3, max 6.6 deg at 2.0 rad/s).
# Overspeed stays far below the MIT velocity encoding range (RS10P +-13, others +-33..50 rad/s).
# mujoco_to_real.py uses 0.10 / 0.25, overspeed 2.0, max error 25.
MAX_SPEED = 3.0       # rad/s (robot_control/robot_arm_ik.py MAX_JOINT_SPEED)
MAX_ACCEL = 15.0      # rad/s^2
OVERSPEED = 5.0       # rad/s measured -> safety stop
MAX_ERROR_DEG = 12.0  # limited command - measured position -> safety stop
# Automatic moves to zero (start and stop) go slower: nobody is steering them.
ZERO_SPEED = 0.5      # rad/s
ZERO_ACCEL = 2.0      # rad/s^2

# Stop pose: arms hanging straight down (elbow -+90 deg = forearm vertical in the description model), shoulder
# roll 10 deg outward. With roll 0 the model's wrist overlaps the hip pitch link by 0.9 cm; at 10 deg the closest
# arm-body gap is 4.9 cm. Same roll as rl_lab Ver3-Locomotion-v3's hanging arm pose. Reached via zero.
REST_POSE_DEG = {
    "left_shoulder_roll": -10.0, "left_elbow": -90.0,
    "right_shoulder_roll": 10.0, "right_elbow": 90.0,
}
REST_POSE = {mid: math.radians(REST_POSE_DEG.get(JOINT_MAP[mid], 0.0)) for ids in ARM_IDS.values() for mid in ids}

# Safety stops that leave the motors healthy (an arm snagged and sprang, or fell behind): brake to a hold where it
# is, then lower the arms or park like a stop request. Every other stop (feedback lost, run mode, NaN, temperature,
# joint range, foreign controller, or any fault during the lowering) stops at once.
SOFT_FAULTS = ("overspeed", "tracking error is too large")
FAULT_SETTLE_SPEED = 0.5   # rad/s: every motor below this counts as held still
FAULT_SETTLE_TIMEOUT = 1.5
FAULT_HOLD_TIME = 0.5      # s held still before lowering

ZERO_SETTLE_TIMEOUT = 5.0
NEAR_ZERO_DEG = 5.0
STATUS_PERIOD = 0.1
STATE_NOTES = {
    "waiting": "no targets yet; holding the current position",
    "holding": f"no new targets for {TARGET_HOLD_AFTER:g} s; holding the current position",
    "syncing": "waiting for the laptop to match the robot's current command before tracking resumes",
    "tracking": "tracking the teleop targets",
    "parked": "holding; press q on the laptop to bring the arms to zero and stop",
    "homing": "following the laptop to zero before the stop",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Track Quest teleop arm targets with the RoboNex Ver.3 arm motors.")
    parser.add_argument("--remote", required=True, metavar="HOST",
                        help="Laptop running real/quest_to_real.py; only its UDP packets are accepted")
    parser.add_argument("--arm", choices=("both", "left", "right"), default="both", help="Arms to drive")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print motors, gains, limits and buses, then exit; no CAN bus is opened")
    parser.add_argument("--allow-foreign-readers", action="store_true",
                        help="Start even when the CAN channels already carry traffic from another program")
    args = parser.parse_args(argv)
    args.motor_ids = [mid for side in ("left", "right") if args.arm in ("both", side) for mid in ARM_IDS[side]]
    args.max_speed, args.max_accel, args.overspeed = MAX_SPEED, MAX_ACCEL, OVERSPEED
    args.interface = DEFAULT_INTERFACE
    args.host_id = HOST_ID
    args.rate = 100.0
    args.zero_tolerance_deg = 3.0
    args.limit_margin_deg = 3.0
    args.feedback_timeout = 0.30
    args.max_error_deg = MAX_ERROR_DEG
    args.max_temp = 70.0
    args.brake_time = 0.20
    return args


def arm_gains(motor_ids):
    kp, kd = {}, {}
    for mid in motor_ids:
        joint = MOTOR_BY_ID[mid]
        role = joint.hardware_name.removeprefix("left_").removeprefix("right_")
        spec = SPECS[joint.motor_model]
        kp[mid] = min(ARM_GAINS[role][0], spec.kp_max)
        kd[mid] = min(ARM_GAINS[role][1], spec.kd_max)
    return kp, kd


def print_motor_table(args, motor_ids, hard_limits):
    print_table(("ID", "joint", "motor", "bus", "kp", "kd", "stop deg"), [
        [mid, JOINT_MAP[mid], MOTOR_BY_ID[mid].motor_model, MOTOR_BY_ID[mid].channel,
         f"{args.kp[mid]:g}", f"{args.kd[mid]:g}",
         f"{math.degrees(hard_limits[mid][0]):+.1f}..{math.degrees(hard_limits[mid][1]):+.1f}"]
        for mid in motor_ids
    ])


def print_plan(args, motor_ids, hard_limits):
    print(f"Robot       : {VARIANT}, robonex-sdk-python {SDK_VERSION}")
    print(f"Selected    : {format_ids(motor_ids)} ({len(motor_ids)} motors)")
    print(f"targets     : quest_to_real.py on {args.remote} (UDP)")
    print(f"track speed : {args.max_speed:.3f} rad/s ({math.degrees(args.max_speed):.1f} deg/s), "
          f"accel {args.max_accel:.3f} rad/s^2, overspeed stop {args.overspeed:.1f} rad/s, "
          f"tracking-error stop {args.max_error_deg:g} deg")
    print(f"zero moves  : {ZERO_SPEED:.3f} rad/s, accel {ZERO_ACCEL:.3f} rad/s^2")
    print(f"link loss   : hold after {TARGET_HOLD_AFTER:g} s without new targets, resume after the laptop syncs")
    print("stop        : q on the laptop: zero clear of the body, then hanging down, then motors off")
    print(f"              Ctrl-C: the same lowering within {NEAR_ZERO_DEG:g} deg of zero, else hold and wait for q; "
          "Ctrl-C again stops at once")
    print("safety stop : overspeed / tracking error -> like Ctrl-C; any other fault -> stop at once")
    print_motor_table(args, motor_ids, hard_limits)


def confirm_hardware(args, motor_ids, hard_limits):
    print("\nThe real motors will move.")
    print_plan(args, motor_ids, hard_limits)
    print("  Keep the robot fixed and the emergency stop ready.")
    if not sys.stdin.isatty():
        raise RuntimeError("Hardware confirmation requires an interactive terminal")
    answer = input("Press Enter to move to zero and start tracking, or Ctrl-C to cancel: ")
    if answer.strip():
        raise RuntimeError("Cancelled because the input was not empty")


def dry_run_report(args, motor_ids, hard_limits):
    print("\nDry run: nothing below is sent to a motor.")
    print_plan(args, motor_ids, hard_limits)
    blockers = channel_problems(motor_ids, args.interface)
    if blockers:
        print("A real run would stop before enabling:\n  " + "\n  ".join(blockers))
    print(f"Would enable ID {format_ids(motor_ids)} after the preflight check and the Enter confirmation.")


def move_to_zero(motors, hubs, starts, limits, args, label="Moving to zero", goal=None):
    """Speed-limited move of every motor to 0 rad, or to goal[mid] (mujoco_to_real.py's move without roll pairs)."""
    goal = goal or {}
    tolerance_rad = math.radians(args.zero_tolerance_deg)
    period = 1.0 / args.rate
    commands = dict(starts)
    zero_targets = {mid: align_angle(starts[mid], goal.get(mid, 0.0)) for mid in starts}
    limiters = {mid: AxisLimiter(starts[mid]) for mid in starts}
    next_tick = time.monotonic()
    last_tick = next_tick
    last_print = 0.0
    commanded_zero_at = None

    print(f"\n{label} ({ZERO_SPEED:g} rad/s).")
    while True:
        now = time.monotonic()
        for hub in hubs.values():
            hub.pump()
        reason = runtime_safety_reason(motors, commands, limits, now, args)
        if reason:
            raise RuntimeError("Zero move stopped for safety: " + reason)

        dt = clamp(now - last_tick, period * 0.25, period * 2.0)
        last_tick = now
        velocities = {}
        for mid in sorted(motors):
            commands[mid], velocities[mid] = limiters[mid].step(zero_targets[mid], dt, ZERO_SPEED, ZERO_ACCEL)
        for mid, motor in motors.items():
            motor.control(pos=commands[mid], vel=velocities[mid], kp=args.kp[mid], kd=args.kd[mid], torque=0.0)

        if now - last_print >= 1.0:
            last_print = now
            print(f"[{time.strftime('%H:%M:%S')}] {label}")
            print_table(("ID", "joint", "limited cmd", "actual"), [
                [mid, JOINT_MAP[mid], deg_text(wrap_to_pi(commands[mid])), actual_deg(motors[mid])]
                for mid in sorted(motors)
            ])

        command_done = all(
            abs(commands[mid] - zero_targets[mid]) <= 1e-12 and abs(velocities[mid]) <= 1e-12 for mid in motors
        )
        actual_done = all(
            motors[mid].last_position is not None
            and abs(wrap_to_pi(motors[mid].last_position - goal.get(mid, 0.0))) <= tolerance_rad
            for mid in motors
        )
        if command_done and actual_done:
            print(f"{'Stop pose' if goal else 'Zero position'} reached "
                  f"(measured position within ±{args.zero_tolerance_deg:g} deg).")
            return dict(commands)
        if command_done:
            if commanded_zero_at is None:
                commanded_zero_at = now
            elif now - commanded_zero_at > ZERO_SETTLE_TIMEOUT:
                outside = [
                    f"ID {mid} {math.degrees(wrap_to_pi(motors[mid].last_position)):+.2f}deg"
                    for mid in sorted(motors)
                    if motors[mid].last_position is not None
                    and abs(wrap_to_pi(motors[mid].last_position - goal.get(mid, 0.0))) > tolerance_rad
                ]
                raise RuntimeError(f"Failed to reach {label.lower()} within {ZERO_SETTLE_TIMEOUT:.1f} s: " + ", ".join(outside))
        else:
            commanded_zero_at = None

        next_tick += period
        sleep = next_tick - time.monotonic()
        if sleep > 0.0:
            time.sleep(sleep)
        elif time.monotonic() - next_tick > period:
            next_tick = time.monotonic()


def actual_deg(motor):
    actual = motor.last_position
    return deg_text(None if actual is None else wrap_to_pi(actual))


def print_status(motors, commands, targets, state):
    print(f"[{time.strftime('%H:%M:%S')}] hardware {state}: {STATE_NOTES[state]}")
    print_table(("ID", "joint", "target", "limited cmd", "actual"), [
        [mid, JOINT_MAP[mid], deg_text(targets[mid]), deg_text(wrap_to_pi(commands[mid])), actual_deg(motors[mid])]
        for mid in sorted(commands)
    ])


def status_rows(motors, commands, targets):
    rows = []
    for mid in sorted(commands):
        motor = motors[mid]
        actual = None if motor.last_position is None else wrap_to_pi(motor.last_position)
        rows.append([mid, JOINT_MAP[mid], JOINT_MAP[mid], targets[mid], wrap_to_pi(commands[mid]), actual,
                     motor.last_temp])
    return rows


def fresh_targets(received, stamp, now, motor_ids, command_limits):
    if received is None or stamp is None or now - stamp > TARGET_HOLD_AFTER:
        return None
    targets = {}
    for mid in motor_ids:
        name = JOINT_MAP[mid]
        if name not in received:
            return None
        lower, upper = command_limits[mid]
        targets[mid] = clamp(received[name], lower, upper)
    return targets


def near_zero(commands):
    return all(abs(wrap_to_pi(value)) <= math.radians(NEAR_ZERO_DEG) for value in commands.values())


def track(motors, hubs, motor_ids, commands, limiters, hard_limits, command_limits, args, box, report, parked=False):
    """From mujoco_to_real.py without roll pairs. Returns on the laptop's stop flag near zero, otherwise ends only
    by exception (Ctrl-C or safety). parked: follow only packets flagged homing."""
    period = 1.0 / args.rate
    next_tick = time.monotonic()
    last_tick = next_tick
    last_print = 0.0
    state = None
    armed = False
    hold = None

    while True:
        now = time.monotonic()
        for hub in hubs.values():
            hub.pump()
        reason = runtime_safety_reason(motors, commands, hard_limits, now, args)
        if reason:
            raise RuntimeError("Safety stop: " + reason)

        received, stamp, homing, stop = box.snapshot()
        live = fresh_targets(received, stamp, now, motor_ids, command_limits)
        if stop and live is not None and near_zero(commands):
            return
        if parked and not homing:
            live = None

        if armed and live is None:
            armed = False
        if not armed:
            if hold is None:
                hold = {mid: align_angle(limiters[mid].position, clamp(wrap_to_pi(limiters[mid].position),
                                                                      *command_limits[mid])) for mid in motor_ids}
                box.set_sync({JOINT_MAP[mid]: wrap_to_pi(hold[mid]) for mid in motor_ids})
            if live is not None and all(
                abs(wrap_to_pi(live[mid] - hold[mid])) <= ARM_TOLERANCE_RAD for mid in motor_ids
            ):
                armed = True
                hold = None
                box.set_sync(None)

        if armed:
            targets = live
            current = "homing" if parked else "tracking"
        else:
            targets = dict(hold)
            current = ("parked" if parked else "waiting" if stamp is None
                       else "holding" if live is None else "syncing")
        if current != state:
            state = current
            print(f"[{time.strftime('%H:%M:%S')}] {STATE_NOTES[state]}")

        dt = clamp(now - last_tick, period * 0.25, period * 2.0)
        last_tick = now
        velocities = {}
        for mid in motor_ids:
            commands[mid], velocities[mid] = limiters[mid].step(targets[mid], dt, args.max_speed, args.max_accel)
        for mid, motor in motors.items():
            motor.control(pos=commands[mid], vel=velocities[mid], kp=args.kp[mid], kd=args.kd[mid], torque=0.0)

        report(state, targets, commands)
        if now - last_print >= 1.0:
            last_print = now
            print_status(motors, commands, targets, state)

        next_tick += period
        sleep = next_tick - time.monotonic()
        if sleep > 0.0:
            time.sleep(sleep)
        elif time.monotonic() - next_tick > period:
            next_tick = time.monotonic()


def settle_after_fault(motors, hubs, hard_limits, args, fault_id):
    """Brake every motor to a hold at its measured position: the hold point follows a motor while it is still
    moving (damping only), then stays. All runtime checks stay on; only the motor that tripped the overspeed
    stop (fault_id) is let past the overspeed limit, and only until its first reading back under that limit."""
    period = 1.0 / args.rate
    slowing = argparse.Namespace(**{**vars(args), "overspeed": math.inf})
    hold = {mid: motor.last_position for mid, motor in motors.items()}
    others = {mid: motor for mid, motor in motors.items() if mid != fault_id}
    tripped = {mid: motor for mid, motor in motors.items() if mid == fault_id}
    start = time.monotonic()
    still_since = None
    while True:
        now = time.monotonic()
        for hub in hubs.values():
            hub.pump()
        if tripped and all(abs(motor.last_velocity) <= args.overspeed for motor in tripped.values()):
            others, tripped = motors, {}   # slowed down: the normal overspeed limit applies again
        reason = (runtime_safety_reason(others, hold, hard_limits, now, args)
                  or runtime_safety_reason(tripped, hold, hard_limits, now, slowing))
        if reason:
            raise RuntimeError("Hold after the safety stop failed: " + reason)
        moving = [mid for mid, motor in motors.items() if abs(motor.last_velocity) > FAULT_SETTLE_SPEED]
        for mid in moving:
            hold[mid] = motors[mid].last_position
        for mid, motor in motors.items():
            motor.control(pos=hold[mid], vel=0.0, kp=args.kp[mid], kd=args.kd[mid], torque=0.0)
        if moving:
            still_since = None
        elif still_since is None:
            still_since = now
        elif now - still_since >= FAULT_HOLD_TIME:
            return hold
        if now - start > FAULT_SETTLE_TIMEOUT:
            raise RuntimeError(f"ID {format_ids(moving)} still moving {FAULT_SETTLE_TIMEOUT:g} s after the safety stop")
        time.sleep(period)


def return_to_rest(motors, hubs, commands, hard_limits, args, receiver, why="Stop requested"):
    """Stop request while enabled: zero, then arms hanging down, so they do not drop when the motors stop.
    A second Ctrl-C or a safety stop ends it at once."""
    receiver.set_idle("stopping", "lowering the arms (zero, then hanging down), then stopping the motors")
    print(f"\n{why}: lowering the arms first (Ctrl-C again stops right here).")
    try:
        at_zero = move_to_zero(motors, hubs, dict(commands), hard_limits, args, "Returning to zero before stop")
        move_to_zero(motors, hubs, at_zero, hard_limits, args, "Lowering the arms",
                     goal={mid: REST_POSE[mid] for mid in motors})
    except KeyboardInterrupt:
        print("Second stop request: stopping without finishing the move.")
    except RuntimeError as error:
        print(f"Lowering the arms ended: {error}")


def is_soft(error):
    return any(word in str(error) for word in SOFT_FAULTS)


def hold_after_fault(motors, hubs, hard_limits, args, receiver, error):
    print(f"\n{error}\nHolding the arms where they are.")
    receiver.set_idle("parked", f"{error} | holding")
    found = re.search(r"ID (\d+) overspeed", str(error))   # tracking-error stops get no exemption
    return settle_after_fault(motors, hubs, hard_limits, args, int(found.group(1)) if found else None)


def finish(motors, hubs, motor_ids, commands, hard_limits, command_limits, args, box, receiver, report, why):
    """Lower the arms if they are near zero, else hold until the laptop has brought them there."""
    while not near_zero(commands):
        print(f"\n{why}: the arms are away from zero, so they HOLD here with the motors on.\n"
              "  q on the laptop        : bring them to zero clear of the body, lower them, stop\n"
              "  support the arms, Ctrl-C: stop at once (the arms may drop)")
        box.set_sync(None)
        receiver.set_idle(None)
        limiters = {mid: AxisLimiter(commands[mid]) for mid in motor_ids}
        try:
            track(motors, hubs, motor_ids, commands, limiters, hard_limits, command_limits, args, box, report,
                  parked=True)
        except KeyboardInterrupt:
            print("Second stop request: stopping at once.")
            return
        except RuntimeError as error:
            if not is_soft(error):
                print(error)
                return
            try:
                commands.update(hold_after_fault(motors, hubs, hard_limits, args, receiver, error))
            except KeyboardInterrupt:
                print("Second stop request: stopping at once.")
                return
            except RuntimeError as hold_error:
                print(hold_error)
                return
            why = "After the safety stop"
    box.set_sync(None)
    return_to_rest(motors, hubs, commands, hard_limits, args, receiver, why=why)


def run_session(args, motor_ids, hard_limits, command_limits, box, receiver):
    """One enable..stop cycle. Returns None after a stop request, or the reason of a safety stop."""
    buses, motors, hubs = {}, {}, {}
    enabled_ids, stop_ids = [], []
    commands = {mid: 0.0 for mid in motor_ids}
    tracking = False
    try:
        try:
            check_foreign_traffic(motor_ids, args.interface, allow=args.allow_foreign_readers)
            buses, motors, hubs = open_checked(open_hardware, motor_ids, args.interface, args.host_id)
            _measured, failures = inspect_zero_positions(motors, math.radians(args.zero_tolerance_deg), hard_limits)
            if failures:
                raise RuntimeError("Preflight safety check failed; motors will not be enabled:\n  "
                                   + "\n  ".join(failures))
            confirm_hardware(args, motor_ids, hard_limits)
            stop_ids = list(motor_ids)
            try:
                starts, enabled_ids = enable_with_runtime_feedback(
                    motors, hubs, args.kp, args.kd, hard_limits, enabled_out=enabled_ids,
                )
            except RuntimeError as error:
                enabled_ids = getattr(error, "enabled_ids", enabled_ids)
                raise
            commands.update(starts)
            commands.update(move_to_zero(motors, hubs, starts, hard_limits, args))
            limiters = {mid: AxisLimiter(commands[mid]) for mid in motor_ids}
            receiver.set_idle(None)
            last_sent = [0.0]

            def report(state, targets, sent_commands):
                now = time.monotonic()
                if now - last_sent[0] >= STATUS_PERIOD:
                    last_sent[0] = now
                    receiver.send_status(state, STATE_NOTES[state], status_rows(motors, sent_commands, targets),
                                         box.sync())

            print("\nHardware tracking is active. Hold grip on a Quest controller to move that arm.")
            tracking = True
            track(motors, hubs, motor_ids, commands, limiters, hard_limits, command_limits, args, box, report)
            tracking = False
            finish(motors, hubs, motor_ids, commands, hard_limits, command_limits, args, box, receiver, report,
                   "Stop from the laptop")
            return None
        except KeyboardInterrupt:
            if tracking:
                finish(motors, hubs, motor_ids, commands, hard_limits, command_limits, args, box, receiver, report,
                       "Stop requested")
            return None
        except RuntimeError as error:
            if tracking and is_soft(error):
                box.set_sync(None)
                try:
                    commands.update(hold_after_fault(motors, hubs, hard_limits, args, receiver, error))
                except KeyboardInterrupt:
                    print("Second stop request: stopping at once.")
                    raise error from None
                except RuntimeError as hold_error:
                    print(hold_error)
                    raise error from None
                finish(motors, hubs, motor_ids, commands, hard_limits, command_limits, args, box, receiver, report,
                       "After the safety stop")
            raise
        finally:
            # brake_and_stop first: it masks Ctrl-C / SIGTERM / SIGHUP itself, so nothing may run before it
            report_ = brake_and_stop(motors, buses, enabled_ids, stop_ids, args.brake_time, args.kd)
            box.set_sync(None)
            if stop_ids:
                for line in shutdown_report_lines(report_):
                    print(line)
            else:
                print("CAN buses closed. No motor control command was sent during the preflight check.")
    except (RuntimeError, ValueError, OSError, can.CanError) as error:
        return str(error)


def wait_for_sender(receiver, box):
    print(f"\nWaiting for quest_to_real.py on {receiver.peer} (UDP port {receiver.sock.getsockname()[1]}). "
          "Ctrl-C quits.")
    last_print = time.monotonic()
    while box.latest()[1] is None:
        if time.monotonic() - last_print >= 5.0:
            last_print = time.monotonic()
            extra = f"; last rejected packet: {receiver.last_reject}" if receiver.last_reject else ""
            print(f"  still waiting for quest_to_real.py on {receiver.peer}{extra}")
        time.sleep(0.1)
    print("quest_to_real.py connected.")


def wait_for_restart():
    if not sys.stdin.isatty():
        raise RuntimeError("Restarting after a stop requires an interactive terminal")
    try:
        input("Fix the cause, then press Enter to run the preflight and the Enter confirmation again (Ctrl-C quits): ")
    except EOFError:
        raise KeyboardInterrupt from None


def run(args):
    args.kp, args.kd = arm_gains(args.motor_ids)
    hard_limits = {mid: MOTOR_LIMITS_BY_ID[mid] for mid in args.motor_ids}
    command_limits = safe_limits(args.motor_ids, math.radians(args.limit_margin_deg), hard_limits)
    if args.dry_run:
        dry_run_report(args, args.motor_ids, hard_limits)
        return
    box = TargetBox()
    receiver = TargetReceiver(args.remote, VARIANT, box)
    receiver.start()
    try:
        receiver.set_idle("starting", "waiting for the operator in the robot terminal")
        wait_for_sender(receiver, box)
        while True:
            receiver.set_idle("starting", "preflight, Enter confirmation and the move to zero in the robot terminal")
            reason = run_session(args, args.motor_ids, hard_limits, command_limits, box, receiver)
            if reason is None:
                print("\nStopped on request; motors are stopped.")
                return
            print(f"\nStopped: {reason}")
            print("The program keeps running; nothing is enabled until you confirm again.")
            receiver.set_idle("stopped", f"{reason} | press Enter in the robot terminal to restart")
            wait_for_restart()
    finally:
        receiver.close()


class SafeOutput:
    """A closed SSH terminal makes print() raise; that must not end a hold or a lowering."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        try:
            return self.stream.write(text)
        except (OSError, ValueError):
            return len(text)

    def flush(self):
        try:
            self.stream.flush()
        except (OSError, ValueError):
            pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


def main(argv=None):
    args = parse_args(argv)
    sys.stdout = SafeOutput(sys.stdout)
    previous = install_stop_signals()   # SIGTERM / SIGHUP (SSH closed) act like Ctrl-C
    try:
        run(args)
    except KeyboardInterrupt:
        print("\nStop requested.")
        return 0
    except (RuntimeError, ValueError, OSError, can.CanError) as error:
        print(f"\nStopped: {error}")
        return 1
    finally:
        restore_signals(previous)
    return 0


if __name__ == "__main__":
    sys.exit(main())
