# robonex_xr_teleoperate

Meta Quest 3 controllers drive humanoid arms in MuJoCo, first on the Unitree G1, then on RoboNex.
The Quest browser sends controller poses over WebSocket (WebXR); the laptop solves IK and streams the robot view back
to the headset.

## Setup
```bash
# Example
cd ~/humanoid_project
git clone https://github.com/Humanoid-Project/robonex_description.git   # robot model, read from the sibling folder
git clone https://github.com/Humanoid-Project/robonex_xr_teleoperate.git
cd robonex_xr_teleoperate
python3 -m venv .venv          # Python 3.11 or newer (mink)
source .venv/bin/activate
pip install -r sim/robonex_ver3/requirements.txt   # same file in sim/unitree_g1
```

The Quest only opens WebXR over HTTPS. Make a self-signed certificate for the laptop's Wi-Fi IP once, in each
folder you run (`sim/robonex_ver3`, `sim/unitree_g1`):
```bash
cd sim/robonex_ver3 && mkdir -p certs
IP=192.168.8.200   # your laptop IP
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -keyout certs/key.pem -out certs/cert.pem \
  -subj "/CN=robonex-xr" -addext "subjectAltName=IP:$IP,IP:127.0.0.1,DNS:localhost"
```

<br>

## Run
```bash
cd sim/robonex_ver3
python teleop.py               # RoboNex Ver.3, SDK joint limits from ver3_constants.json

cd sim/unitree_g1
export G1_URDF=/path/to/g1_dex1_urdf/g1_29dof_mode_15_with_dex1_1.urdf   # Unitree asset, meshes/ beside it
python teleop.py               # Unitree G1 + Dex1 (default)
python teleop.py --relative    # clutch mode instead of absolute posture copy
ROBOT=ver3 python teleop.py    # Ver.3 arms on the G1 code (first test, kept as is)
```

1. Quest browser: open `https://<laptop IP>:8443`, accept the certificate, press 시작 (패스스루).
2. Hold grip: that arm follows. Release: it stops. Trigger closes the gripper (G1 only; Ver.3 has no hand yet).

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `ROBOT` | `g1` | `g1` or `ver3` (`unitree_g1` only) |
| `ROBONEX_DESCRIPTION_ROOT` | sibling `robonex_description` | robonex_description checkout (Ver.3) |
| `G1_URDF` | none | G1 URDF, needed for `ROBOT=g1` |

### G1 VLA data collection (`sim/unitree_g1/g1_vla`)
Same Quest teleop on the G1 right arm with physics, for recording VLA demonstrations (pick and place).
```bash
cd sim/unitree_g1/g1_vla       # needs its own certs/ (copy ../certs)
export G1_MJCF=/path/to/unitree-g1-mujoco/assets/scene_33dof.xml
python teleop.py               # right grip: arm follows, right trigger: gripper closes
python ik_demo.py --headless   # IK + servo tracking check, no Quest
python grasp_test.py           # scripted pick of the cube, slip check (--show to watch)
```
The model is `assets/scene_33dof.xml` from the Hugging Face repo
[lerobot/unitree-g1-mujoco](https://huggingface.co/lerobot/unitree-g1-mujoco) (G1 + Dex1-1, checked at
`b00f8b1`; not vendored, the repo states no overall license); download its `assets/` folder.
`robot.py` keeps the right arm (7 joints, wrist unlocked) and its two gripper fingers; the base, legs, waist
and left arm are fixed. The torque motors become position servos (kp 150 arm, 30 wrist pitch/yaw,
1000 fingers, critically damped, MJCF force limits kept) with gravity feed-forward; each 20 ms tick steps
the physics 5 times. `ik_demo.py --headless` (2026-12-19): hand holds within 0.00 cm, follows a 10 cm
circle within 0.27 cm of the IK pose, 20 ms behind.
`scene.py` adds a table (top 0.80 m) and a 5 cm, 100 g cube in front of the right hand. Contacts use an
elliptic friction cone with impratio 10 (the default let a held cube creep 2.1 cm in 10 s; now 0.11 cm),
and the fingers use kp 700 so a 5 cm cube is squeezed at ~17 N, below the 20 N limit, which keeps it
centred. `grasp_test.py` (2026-12-19): the approach moves the cube 0.03 cm, the cube rises 14.0 cm with
the hand, and slips at most 0.72 cm in the hand while lifted, held, shaken (+-5 cm at 1 Hz) and carried.

### Real robot (`real/`)
The laptop runs `real/quest_to_real.py` (the `sim/robonex_ver3` teleop) and sends the 10 arm joint angles over UDP
(port 47021) to `real/arm_bridge.py` on the robot computer, which owns CAN and every motor safety step: preflight,
Enter confirmation, move to zero, speed limit, joint limits, hold when targets stop, safety stops, brake and stop.
`arm_bridge.py` needs only `robonex-sdk-python` (`real/requirements.txt`); its safety code is copied from
`robonex_rl_lab/deploy` (`mujoco_to_real.py`, `sim2real/safety.py`, `sim2real/bench.py`, f7f064e), arms only.
```bash
# robot computer (CAN), once
cd robonex_xr_teleoperate/real && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python arm_bridge.py --remote <laptop IP> --dry-run   # plan only, no CAN
.venv/bin/python arm_bridge.py --remote <laptop IP>             # --arm left|right for one arm
# laptop
cd real && ../.venv/bin/python quest_to_real.py --robot-host <robot computer IP>
../.venv/bin/python quest_to_real.py --self-test   # loopback check, no robot
```
Tracking runs at up to 3.0 rad/s, 15 rad/s^2 (overspeed stop 5.0 rad/s, tracking-error stop 12 deg); automatic moves to zero at 0.5 rad/s.
Ctrl-C on the robot computer (or its SSH session closing) moves the arms to zero, then hanging straight down
(shoulder roll 10 deg out), then stops the motors; Ctrl-C again
stops at once. An overspeed or tracking-error stop holds the arms, then lowers them the same way; any other
safety stop stops at once. `test_arm_bridge.py` runs the whole flow on fake motors.
`quest_to_real.py` writes `real/logs/real_<time>.csv` (gitignored; `--no-log` turns it off): every sent tick
(`sent`: target) and every robot status packet (`robot`: target, limited command, measured position, temperature; rad).
While the robot holds it asks for its current pose (sync); the sim arms jump there and hold, then grip moves them.

Ver.3 joint limits come from `ver3_constants.json` (arm ranges measured on the robot, robonex_description 4b36c18).
They are single-joint ranges; IK collision avoidance keeps the arms off the body and each other, but not the links of
one arm off each other.
Laptop Wi-Fi power save adds 100-250 ms stalls; turn it off on that connection
(`nmcli con modify <wifi> 802-11-wireless.powersave 2`, then reconnect).

<br>

## Structure

```text
robonex_xr_teleoperate/
├── README.md
├── real/
│   ├── quest_to_real.py        # laptop: sim/robonex_ver3 teleop -> UDP arm targets
│   ├── arm_bridge.py           # robot computer: UDP targets -> arm motors 16-25, safety, zero on stop
│   ├── safety.py, slider_link.py  # copied from robonex_rl_lab deploy (motor safety, UDP packets)
│   └── test_arm_bridge.py      # whole flow on fake motors
└── sim/                        # Quest 3 -> MuJoCo arm teleop
    ├── robonex_ver3/           # RoboNex Ver.3: server.py, index.html, teleop.py, ik.py, robot.py, ik_demo.py
    └── unitree_g1/             # G1 (default) and Ver.3 via ROBOT=ver3
        ├── server.py           # HTTPS + WebSocket on 8443, serves index.html
        ├── index.html          # WebXR page on the Quest
        ├── teleop.py           # IK loop, viewer, robot view to the headset
        ├── ik.py               # mink IK: 5 arm joints, joint/velocity limits, arm-body collision
        ├── robot.py            # per-robot values (Ver.3, G1)
        ├── ik_demo.py          # IK test without the Quest (--headless for numbers)
        ├── view_g1.py          # model viewer
        ├── elbow_test.py       # elbow source measurement (controller vs body tracking)
        ├── replay_elbow.py     # replay an elbow log through the teleop
        ├── analyze_log.py      # receive gaps and jitter from a server log
        ├── latency_report.py   # pose -> headset view latency per stage
        ├── g1_vla/             # G1 right arm + Dex1-1 with physics, for VLA data (robot.py, scene.py,
        │                       #   ik.py, teleop.py, ik_demo.py, grasp_test.py, server.py, index.html)
        ├── certs/              # self-signed certificate, not in git
        └── logs/               # run logs, not in git
```

# License
Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 RoboNex. See [NOTICE](NOTICE).
