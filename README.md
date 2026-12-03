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
NO_LIMITS=1 python teleop.py   # sim-only test without those limits (the real robot cannot follow)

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
| `NO_LIMITS` | off | `1` drops the Ver.3 provisional limits (`robonex_ver3` only) |

Ver.3 joint limits come from `ver3_constants.json`: the elbow moves only +-35 deg around 90 deg bent, so the robot arm
never straightens, and shoulder pitch stops at +-100 deg, so the upper arm rises only ~10 deg above horizontal.
With `NO_LIMITS=1` collision avoidance still keeps the arms off the body and each other, but not the links of one arm
off each other.
Laptop Wi-Fi power save adds 100-250 ms stalls; turn it off on that connection
(`nmcli con modify <wifi> 802-11-wireless.powersave 2`, then reconnect).

<br>

## Structure

```text
robonex_xr_teleoperate/
├── README.md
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
