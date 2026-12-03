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

### Real robot (`real/`)
`real/quest_to_real.py` runs the `sim/robonex_ver3` teleop and sends the 10 arm joint angles over UDP (port 47021) to
`robonex_rl_lab/deploy/etc/mujoco_real_bridge/mujoco_to_real.py --remote`. That program owns CAN and every motor
safety step (preflight, Enter confirmation, move to zero, 0.10 rad/s speed limit, joint limits, hold when targets
stop, brake and stop); `quest_to_real.py` opens no CAN bus. The robot operator runs the robot side.
```bash
# robot computer (CAN), in robonex_rl_lab/deploy
python3 etc/mujoco_real_bridge/mujoco_to_real.py --motor-id arms --allow-placeholder-limits --remote <laptop IP>
# laptop
cd real && python quest_to_real.py --robot-host <robot computer IP>
python quest_to_real.py --self-test   # loopback check, no robot
```
While the robot holds it asks for its current pose (sync); the sim arms jump there and hold, then grip moves them.
Needs a `robonex_rl_lab` checkout next to this repo (or `ROBONEX_RL_LAB_ROOT`) for `slider_link.py`.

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
│   └── quest_to_real.py        # sim/robonex_ver3 teleop -> UDP -> rl_lab mujoco_to_real.py -> arm motors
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
        ├── certs/              # self-signed certificate, not in git
        └── logs/               # run logs, not in git
```

# License
Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 RoboNex. See [NOTICE](NOTICE).
