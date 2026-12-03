"""Elbow test: does WebXR body tracking give elbows while holding controllers, and can the
elbow be recovered from the controller pose alone?

Move both arms around for ~1 minute (bend elbows, raise them sideways), then Ctrl+C.
Run:  python elbow_test.py        Re-analyse a saved run:  ... elbow_test.py logs/elbow_*.jsonl
"""
import asyncio
import json
import os
import signal
import sys
import time

import mink
import numpy as np

import server

SAMPLE_HZ = 30


def controller_frame(hand):
    x, y, z, w = hand["quat"]
    return np.asarray(hand["pos"], float), mink.SO3(np.array([w, x, y, z])).as_matrix()


def analyse(samples):
    print(f"\n{len(samples)} samples")
    with_body = [s for s in samples if s.get("body")]
    print(f"body tracking present in {len(with_body)}/{len(samples)} samples")
    for side in ("left", "right"):
        rows = []
        for s in with_body:
            hand, body = s.get(side), s["body"][side]
            if not hand or not hand.get("tracked") or body["arm-lower"] is None:
                continue
            p, r = controller_frame(hand)
            elbow, wrist, shoulder = (np.asarray(body[k], float) for k in ("arm-lower", "hand-wrist", "arm-upper"))
            rows.append((r.T @ (elbow - p), np.linalg.norm(wrist - p),
                         np.linalg.norm(elbow - wrist), np.linalg.norm(elbow - shoulder), p, r, elbow))
        if len(rows) < 30:
            print(f"{side}: not enough samples with elbow + controller ({len(rows)})")
            continue
        local = np.array([r[0] for r in rows])
        offset = np.median(local, axis=0)   # elbow position in the controller frame
        est_err = np.array([np.linalg.norm(p + r @ offset - e) for *_, p, r, e in rows])
        print(f"{side}: {len(rows)} samples")
        print(f"  elbow in controller frame  median {np.round(offset * 100, 1)} cm, "
              f"spread (std) {np.round(local.std(axis=0) * 100, 1)} cm")
        print(f"  body wrist vs controller   median {np.median([r[1] for r in rows]) * 100:.1f} cm")
        print(f"  forearm / upper arm length median {np.median([r[2] for r in rows]) * 100:.1f} / "
              f"{np.median([r[3] for r in rows]) * 100:.1f} cm")
        print(f"  elbow from controller vs body tracking: mean {est_err.mean() * 100:.1f} cm, "
              f"p95 {np.percentile(est_err, 95) * 100:.1f} cm, max {est_err.max() * 100:.1f} cm")


async def sample(samples, out):
    last_print = 0.0
    while True:
        await asyncio.sleep(1 / SAMPLE_HZ)
        msg = server.latest
        if not msg or time.monotonic() - msg["recv"] > 0.1 or (samples and samples[-1]["seq"] == msg["seq"]):
            continue
        samples.append(msg)
        out.write(json.dumps(msg) + "\n")   # line-buffered: kept even if the exit goes wrong
        if time.monotonic() - last_print > 0.5:
            last_print = time.monotonic()
            body = msg.get("body")
            el = body and body["right"]["arm-lower"]
            print(f"{len(samples):5d} samples | body {'YES' if body else 'no '} | right elbow "
                  f"{np.round(el, 3).tolist() if el else '-'}")


def main():
    if len(sys.argv) > 1:
        analyse([json.loads(line) for line in open(sys.argv[1])])
        return
    samples = []
    path = server.ROOT / "logs" / time.strftime("elbow_%Y%m%d_%H%M%S.jsonl")
    path.parent.mkdir(exist_ok=True)
    out = open(path, "w", buffering=1)

    def finish(*_):
        # Analyse and exit right here: a normal shutdown waits for the headset to close its
        # WebSocket and hung, so the first run lost its data (2026-11-26).
        out.close()
        print(f"\nsaved {path.name}")
        analyse(samples)
        sys.stdout.flush()
        os._exit(0)

    signal.signal(signal.SIGINT, finish)   # asyncio.run keeps a custom SIGINT handler
    asyncio.run(server.serve_quest(sample(samples, out)))


if __name__ == "__main__":
    main()
