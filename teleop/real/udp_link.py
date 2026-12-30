"""UDP link between quest_to_real.py (laptop, sender) and arm_bridge.py (robot, receiver).

Copied from robonex_rl_lab deploy/etc/mujoco_real_bridge/slider_link.py (f7f064e) without viewer_loop; the packet
format only gained the optional "homing" and "stop" flags, so arm_bridge.py also accepts slider_sender.py.
"""
from __future__ import annotations

import json
import math
import secrets
import socket
import threading
import time

PROTOCOL = 1
PORT = 47021
MAX_PACKET = 8192
TARGET_HOLD_AFTER = 0.5
ARM_TOLERANCE_RAD = math.radians(0.5)


class TargetBox:
    def __init__(self):
        self._lock = threading.Lock()
        self._targets = None
        self._stamp = None
        self._session = None
        self._closed = False
        self._homing = self._stop = False
        self._sync = None

    def put(self, targets, stamp, session, homing=False, stop=False):
        with self._lock:
            self._targets = dict(targets)
            self._stamp = stamp
            self._session = session
            self._homing, self._stop = homing, stop

    def close(self):
        with self._lock:
            self._closed = True

    def latest(self):
        with self._lock:
            return self._targets, self._stamp, self._session, self._closed

    def snapshot(self):
        with self._lock:
            return self._targets, self._stamp, self._homing, self._stop

    def set_sync(self, values):
        with self._lock:
            self._sync = None if values is None else dict(values)

    def sync(self):
        with self._lock:
            return None if self._sync is None else dict(self._sync)


def encode_targets(variant, session, seq, targets, homing=False, stop=False):
    flags = {name: True for name, on in (("homing", homing), ("stop", stop)) if on}
    return json.dumps({
        "protocol": PROTOCOL, "kind": "targets", "variant": variant,
        "session": session, "seq": seq,
        "targets": {name: float(value) for name, value in targets.items()}, **flags,
    }, separators=(",", ":")).encode()


def decode_targets(payload, variant):
    try:
        message = json.loads(payload.decode())
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"not a JSON packet ({error})") from None
    if not isinstance(message, dict) or message.get("protocol") != PROTOCOL or message.get("kind") != "targets":
        raise ValueError(f"not a slider target packet of protocol {PROTOCOL}")
    if message.get("variant") != variant:
        raise ValueError(f"sender model {message.get('variant')!r} does not match this robot ({variant})")
    session, seq, targets = message.get("session"), message.get("seq"), message.get("targets")
    if not isinstance(session, str) or not isinstance(seq, int) or not isinstance(targets, dict):
        raise ValueError("packet is missing session, seq or targets")
    for name, value in targets.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"target {name} is not a finite number")
    return (session, seq, {name: float(value) for name, value in targets.items()},
            message.get("homing") is True, message.get("stop") is True)


def encode_status(state, note, rows, sync=None):
    return json.dumps({
        "protocol": PROTOCOL, "kind": "status", "state": state, "note": note,
        "rows": rows, "sync": sync,
    }, separators=(",", ":")).encode()


def decode_status(payload):
    message = json.loads(payload.decode())
    if not isinstance(message, dict) or message.get("protocol") != PROTOCOL or message.get("kind") != "status":
        raise ValueError(f"not a status packet of protocol {PROTOCOL}")
    return message


def resolve_host(host):
    try:
        return socket.gethostbyname(host)
    except OSError as error:
        raise ValueError(f"cannot resolve {host}: {error}") from None


class TargetReceiver:
    def __init__(self, peer, variant, box, port=PORT, clock=time.monotonic):
        self.peer = resolve_host(peer)
        self.variant = variant
        self.box = box
        self.clock = clock
        self.session = None
        self.seq = None
        self.reply_to = None
        self.rejected = 0
        self.last_reject = None
        self._idle = None
        self._idle_sent = 0.0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(0.1)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="slider-receiver", daemon=True)

    def start(self):
        self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.sock.close()

    def accept(self, payload, address):
        if address[0] != self.peer:
            self.rejected += 1
            self.last_reject = f"packet from {address[0]} ignored (only {self.peer} is accepted)"
            return
        try:
            session, seq, targets, homing, stop = decode_targets(payload, self.variant)
        except ValueError as error:
            self.rejected += 1
            self.last_reject = str(error)
            return
        if session != self.session:
            self.session = session
            self.seq = None
        if self.seq is not None and seq <= self.seq:
            return
        self.seq = seq
        self.reply_to = address
        self.box.put(targets, self.clock(), session, homing, stop)

    def set_idle(self, state, note=""):
        self._idle = None if state is None else (state, note)
        self._idle_sent = 0.0

    def _send_idle(self):
        idle = self._idle
        now = time.monotonic()
        if idle is not None and now - self._idle_sent >= 0.25:
            self._idle_sent = now
            self.send_status(idle[0], idle[1], [])

    def send_status(self, state, note, rows, sync=None):
        if self.reply_to is None:
            return
        try:
            self.sock.sendto(encode_status(state, note, rows, sync), self.reply_to)
        except OSError:
            pass

    def _run(self):
        while not self._stop.is_set():
            try:
                payload, address = self.sock.recvfrom(MAX_PACKET)
            except socket.timeout:
                self._send_idle()
                continue
            except OSError:
                if self._stop.is_set():
                    return
                time.sleep(0.5)
                continue
            self.accept(payload, address)
            self._send_idle()


class TargetSender:
    def __init__(self, host, variant, port=PORT):
        self.address = (resolve_host(host), port)
        self.variant = variant
        self.session = secrets.token_hex(8)
        self.seq = 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.send_errors = 0

    def send(self, targets, homing=False, stop=False):
        self.seq += 1
        try:
            self.sock.sendto(encode_targets(self.variant, self.session, self.seq, targets, homing, stop), self.address)
        except OSError:
            self.send_errors += 1

    def poll_status(self):
        latest = None
        while True:
            try:
                payload, address = self.sock.recvfrom(MAX_PACKET)
            except OSError:
                return latest
            if address[0] != self.address[0]:
                continue
            try:
                latest = decode_status(payload)
            except (UnicodeDecodeError, ValueError):
                continue

    def close(self):
        self.sock.close()
