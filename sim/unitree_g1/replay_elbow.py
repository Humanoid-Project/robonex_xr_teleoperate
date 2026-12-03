"""Replay a recorded elbow_test log through Teleop and score how well the robot copies the arm.

Grip is forced on for both hands. Score: angle between robot and human upper-arm / forearm
directions, both in the torso frame.  Run:  python replay_elbow.py logs/elbow_*.jsonl [cut_s]
"""
import json
import sys

import numpy as np

import teleop
from robot import load_model


def angle(a, b):
    return np.degrees(np.arccos(np.clip(teleop.unit(a) @ teleop.unit(b), -1, 1)))


def replay(samples, model, mode):
    t = teleop.Teleop(model, mode=mode)
    up, fore, prev = [], [], samples[0]["recv"]
    for msg in samples:
        msg = {**msg, **{s: {**msg[s], "grip": 1.0} for s in ("left", "right") if msg.get(s)}}
        dt = min(max(msg["recv"] - prev, 1e-3), 0.1)
        prev = msg["recv"]
        t.step(msg, True, dt)
        torso = teleop.torso_frame(msg)
        for s in t.ik.sides:
            pts = teleop.body_points(s, msg)
            if pts is None or torso is None or not t.engaged[s]:
                continue
            sh, el, wr = pts
            rs, re, rh = t.shoulder_pos(s), t.elbow_pos(s), t.ik.hand_pose(s).translation()
            up.append(angle(re - rs, torso.T @ (el - sh)))
            fore.append(angle(rh - re, torso.T @ (wr - el)))
    return np.array(up), np.array(fore)


if __name__ == "__main__":
    S = [json.loads(line) for line in open(sys.argv[1])]
    cut = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    S = [s for s in S if s["recv"] - S[0]["recv"] < cut]
    model = load_model()
    print(f"{len(S)} samples")
    for mode in ("relative", "absolute"):
        up, fore = replay(S, model, mode)
        print(f"{mode:9s} upper arm error median {np.median(up):5.1f} p90 {np.percentile(up, 90):5.1f} deg"
              f" | forearm median {np.median(fore):5.1f} p90 {np.percentile(fore, 90):5.1f} deg")
