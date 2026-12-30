"""Summarise a receive log from server.py.  Run:  python analyze_log.py [logs/recv_*.csv]

Quest and laptop clocks differ, so delay is shown relative to the fastest message.
"""
import csv
import sys
from pathlib import Path

import numpy as np

LOGS = Path(__file__).resolve().parents[1] / "xr" / "logs"


def load(path):
    rows = list(csv.reader(open(path)))[1:]
    r = np.array([[float(a), int(b), float(c)] for a, b, c in rows])
    return r[:, 0], r[:, 1], r[:, 2] / 1000


def summary(recv, seq, quest):
    gaps = np.diff(recv) * 1000
    minutes = (recv[-1] - recv[0]) / 60
    delay = (recv - quest) * 1000
    delay -= delay.min()
    return {
        "msgs": len(recv),
        "seconds": recv[-1] - recv[0],
        "lost": int(seq[-1] - seq[0] + 1 - len(seq)),
        "send_gap_p99": np.percentile(np.diff(quest) * 1000, 99),
        "recv_gap_median": np.median(gaps),
        "recv_gap_p99": np.percentile(gaps, 99),
        "recv_gap_max": gaps.max(),
        "gaps_over_100_per_min": np.sum(gaps > 100) / minutes,
        "delay_p95": np.percentile(delay, 95),
        "delay_p99": np.percentile(delay, 99),
    }


if __name__ == "__main__":
    # self-check: 90 Hz with one 200 ms stall that is then flushed
    t = np.arange(900) / 90
    q = t.copy()
    r = t.copy()
    r[450:468] = r[468]  # 18 messages held back, delivered together
    s = summary(r, np.arange(900), q * 1000 / 1000)
    assert s["lost"] == 0 and s["recv_gap_max"] > 190 and s["delay_p99"] > 100

    path = sys.argv[1] if len(sys.argv) > 1 else sorted(LOGS.glob("recv_*.csv"))[-1]
    s = summary(*load(path))
    print(path)
    print(f"  {s['msgs']} msgs over {s['seconds']:.1f} s, lost {s['lost']}")
    print(f"  Quest send gap p99      {s['send_gap_p99']:6.1f} ms")
    print(f"  receive gap median      {s['recv_gap_median']:6.1f} ms")
    print(f"  receive gap p99 / max   {s['recv_gap_p99']:6.1f} / {s['recv_gap_max']:.1f} ms")
    print(f"  gaps > 100 ms           {s['gaps_over_100_per_min']:6.1f} per min")
    print(f"  extra delay p95 / p99   {s['delay_p95']:6.1f} / {s['delay_p99']:.1f} ms")
