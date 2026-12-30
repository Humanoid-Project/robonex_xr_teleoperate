"""Latency report for a teleop_arm.py run.  Run:  python latency_report.py [latency.csv ticks.csv]

1. Pose -> robot view on the headset panel (logs/latency_*.csv), split into stages.
2. How far the robot hand trails its target in time (logs/ticks_*.csv), from the IK speed limit.
"""
import csv
import sys
from pathlib import Path

import numpy as np

RATE = 50
LOGS = Path(__file__).resolve().parents[1] / "xr" / "logs"


def pipeline(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        print("no frames were shown on the headset")
        return
    cols = ["e2e_ms", "uplink_est_ms", "server_wait_ms", "render_ms", "downlink_and_display_ms"]
    data = {c: np.array([float(r[c]) for r in rows]) for c in cols}
    print(f"{len(rows)} frames shown on the headset ({path})")
    names = {"e2e_ms": "total: pose -> shown on panel", "uplink_est_ms": "  Quest -> laptop (RTT/2)",
             "server_wait_ms": "  wait for control tick", "render_ms": "  IK + headset render + send",
             "downlink_and_display_ms": "  laptop -> Quest + decode + display"}
    for c in cols:
        v = data[c]
        print(f"  {names[c]:38s} median {np.nanmedian(v):6.1f}  p95 {np.nanpercentile(v, 95):6.1f} ms")


def tracking_lag(path, max_lag=25):
    """Lag (ticks) that best aligns the target path with the hand path, per contiguous run."""
    rows = list(csv.DictReader(open(path)))
    for side in ("left", "right"):
        r = [x for x in rows if x["side"] == side]
        if len(r) < 2 * max_lag:
            print(f"{side}: not enough engaged ticks ({len(r)})")
            continue
        t = np.array([float(x["tick_s"]) for x in r])
        tgt = np.array([[float(x[f"target_{a}"]) for a in "xyz"] for x in r])
        hand = np.array([[float(x[f"hand_{a}"]) for a in "xyz"] for x in r])
        err = np.linalg.norm(tgt - hand, axis=1)
        breaks = np.flatnonzero(np.diff(t) > 2.5 / RATE) + 1
        cost = np.zeros(max_lag + 1)
        count = 0
        for seg in np.split(np.arange(len(t)), breaks):
            if len(seg) <= max_lag:
                continue
            count += len(seg) - max_lag
            for k in range(max_lag + 1):
                cost[k] += np.linalg.norm(hand[seg[max_lag:]] - tgt[seg[max_lag - k:len(seg) - k]], axis=1).sum()
        lag = int(np.argmin(cost)) if count else 0
        print(f"{side}: hand trails its target by ~{lag * 1000 / RATE:.0f} ms (best alignment); "
              f"distance to target median {np.median(err) * 100:.1f} cm, p95 {np.percentile(err, 95) * 100:.1f} cm")


if __name__ == "__main__":
    lat = sys.argv[1] if len(sys.argv) > 2 else sorted(LOGS.glob("latency_*.csv"))[-1]
    ticks = sys.argv[2] if len(sys.argv) > 2 else sorted(LOGS.glob("ticks_*.csv"))[-1]
    pipeline(lat)
    print()
    tracking_lag(ticks)
