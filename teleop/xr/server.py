"""Step 1: receive Quest 3 controller poses over WSS and print them.

Serves index.html and the WebSocket on the same port, so the Quest only has to
accept the self-signed certificate once.  Run:  python xr/server.py
"""
import asyncio
import csv
import http
import json
import os
import secrets
import ssl
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import serve

ROOT = Path(__file__).parent
PORT = 8443
TOKEN = os.environ.get("XR_TOKEN") or secrets.token_urlsafe(8)
PRINT_HZ = 5

latest = {}        # newest message only; older ones are dropped on purpose (read as server.latest)
intervals = []     # receive gaps (ms) since the last print
clients = {}       # websocket -> pending frame send (or None)
loop = None        # server event loop, for send_frame() from other threads

# Latency bookkeeping. End-to-end = Quest time the frame was shown - Quest time of the pose it was
# rendered from: both on the Quest clock, so no clock sync is needed for the total.
pose_times = {}    # seq -> (quest_t_ms, recv_monotonic)
frames = {}        # frame id -> (pose seq, control tick monotonic, send monotonic)
rtts = []          # recent ping round trips (ms)
latency_writer = None
LATENCY_COLUMNS = ["frame", "pose_seq", "e2e_ms", "uplink_est_ms", "server_wait_ms",
                   "render_ms", "downlink_and_display_ms"]


async def _send(ws, meta, jpeg):
    await ws.send(json.dumps(meta))
    await ws.send(jpeg)


def send_frame(jpeg, frame_id, pose_seq, tick):
    """Send a JPEG to every headset, from any thread. Drops the frame for a headset whose
    previous frame is still in flight, so a slow link shows a lower frame rate, not old frames."""
    if loop is None:
        return
    for ws, pending in list(clients.items()):
        if pending is None or pending.done():
            frames[frame_id] = (pose_seq, tick, time.monotonic())
            if len(frames) > 2000:
                for k in list(frames)[:1000]:
                    frames.pop(k, None)
            meta = {"frame": frame_id, "pose_seq": pose_seq}
            clients[ws] = asyncio.run_coroutine_threadsafe(_send(ws, meta, jpeg), loop)


def latency_row(frame_id, shown_ms):
    """Split one frame's delay. Uplink is estimated as half the ping round trip."""
    pose_seq, tick, sent = frames.pop(frame_id, (None, None, None))
    if pose_seq not in pose_times:
        return None
    quest_t, recv = pose_times[pose_seq]
    e2e = shown_ms - quest_t
    uplink = sorted(rtts)[len(rtts) // 2] / 2 if rtts else float("nan")
    wait, render = (tick - recv) * 1000, (sent - tick) * 1000
    return [frame_id, pose_seq, e2e, uplink, wait, render, e2e - uplink - wait - render]


async def pinger():
    while True:
        await asyncio.sleep(1.0)
        for ws in list(clients):
            try:
                await ws.send(json.dumps({"ping": time.monotonic()}))
            except Exception as e:
                print(f"ping failed: {e!r}")


def gap_stats(gaps):
    """Return (count, mean, max) of receive gaps in ms, or None if empty."""
    if not gaps:
        return None
    return len(gaps), sum(gaps) / len(gaps), max(gaps)


def page(connection, request):
    url = urlsplit(request.path)
    if url.path == "/ws":
        given = parse_qs(url.query).get("token", [""])[0]
        if not secrets.compare_digest(given.encode(), TOKEN.encode()):
            return connection.respond(http.HTTPStatus.FORBIDDEN, "wrong token\n")
        return None  # continue with the WebSocket handshake
    if url.path != "/":
        return connection.respond(http.HTTPStatus.NOT_FOUND, "not found\n")
    response = connection.respond(http.HTTPStatus.OK, (ROOT / "index.html").read_text())
    del response.headers["Content-Type"]
    response.headers["Content-Type"] = "text/html; charset=utf-8"
    return response


async def handler(ws, writer):
    if clients:
        print(f"rejected (another headset is connected): {ws.remote_address}")
        await ws.close(1008, "another headset is connected")
        return
    print(f"connected: {ws.remote_address}")
    clients[ws] = None
    try:
        await receive(ws, writer)
    finally:
        clients.pop(ws, None)
        print("disconnected")


async def receive(ws, writer):
    global latest
    last = None
    async for raw in ws:
        now = time.monotonic()
        msg = json.loads(raw)
        if "pong" in msg:
            rtts.append((now - msg["pong"]) * 1000)
            del rtts[:-30]
            continue
        if "shown" in msg:
            row = latency_row(msg["shown"], msg["t"])
            if row and latency_writer:
                latency_writer.writerow([f"{v:.2f}" if isinstance(v, float) else v for v in row])
            continue
        pose_times[msg["seq"]] = (msg["t"], now)
        if len(pose_times) > 2000:
            for k in list(pose_times)[:1000]:
                del pose_times[k]
        if last is not None:
            intervals.append((now - last) * 1000)
        last = now
        # Swap in a whole new dict: a hand missing from this message must not keep an old
        # pose, and the control thread never sees a half-updated dict.
        latest = {**msg, "recv": now}
        writer.writerow([f"{now:.6f}", msg["seq"], f"{msg['t']:.3f}"])


def fmt(hand):
    if not hand:
        return "-"
    x, y, z = hand["pos"]
    return f"({x:+.3f},{y:+.3f},{z:+.3f}) grip {hand['grip']:.2f} trig {hand['trigger']:.2f}"


async def printer():
    while True:
        await asyncio.sleep(1 / PRINT_HZ)
        stats = gap_stats(intervals)
        intervals.clear()
        if stats is None:
            continue
        n, mean, worst = stats
        print(f"seq {latest['seq']:6d} | {n:3d} msg, gap mean {mean:5.1f} ms max {worst:6.1f} ms"
              f" | L {fmt(latest.get('left'))} | R {fmt(latest.get('right'))}")


async def serve_quest(until):
    """Serve the page + WebSocket, log every message, and fill `latest` until `until` finishes."""
    global loop, latency_writer
    loop = asyncio.get_running_loop()
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(ROOT / "certs/cert.pem", ROOT / "certs/key.pem")
    (ROOT / "logs").mkdir(exist_ok=True)
    log_path = ROOT / "logs" / time.strftime("recv_%Y%m%d_%H%M%S.csv")
    lat_path = ROOT / "logs" / time.strftime("latency_%Y%m%d_%H%M%S.csv")
    # line-buffered: survives Ctrl+C
    with open(log_path, "w", newline="", buffering=1) as f, open(lat_path, "w", newline="", buffering=1) as lf:
        writer = csv.writer(f)
        writer.writerow(["recv_monotonic_s", "seq", "quest_time_ms"])
        latency_writer = csv.writer(lf)
        latency_writer.writerow(LATENCY_COLUMNS)
        async with serve(lambda ws: handler(ws, writer), "0.0.0.0", PORT,
                         ssl=ctx, process_request=page, ping_interval=5, ping_timeout=5):
            print(f"open https://<laptop IP>:{PORT}/?token={TOKEN} on the Quest  (log: {log_path.name})")
            ping_task = asyncio.create_task(pinger())
            try:
                await until
            finally:
                ping_task.cancel()


async def main():
    await serve_quest(printer())


if __name__ == "__main__":
    assert gap_stats([]) is None
    assert gap_stats([10.0, 20.0, 30.0]) == (3, 20.0, 30.0)
    pose_times[7] = (1000.0, 50.000)          # pose taken at Quest 1000 ms, received at 50.000 s
    frames[1] = (7, 50.010, 50.012)           # used by a tick 10 ms later, sent 2 ms after that
    rtts[:] = [20.0]
    row = latency_row(1, 1090.0)              # shown at Quest 1090 ms
    assert row[:2] == [1, 7]
    assert [round(v, 6) for v in row[2:]] == [90.0, 10.0, 10.0, 2.0, 68.0]
    pose_times.clear(); frames.clear(); rtts.clear()
    asyncio.run(main())
