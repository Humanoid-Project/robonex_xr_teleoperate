<div align="center">
  <h1 align="center">robonex_xr_teleoperate</h1>
  <p align="center">Meta Quest 3 teleoperation for the RoboNex humanoid arms</p>
</div>

# 📺 Video Demo

<p align="center">
  <a href="https://youtu.be/ZklDPx4_-jE" target="_blank">
    <img src="https://img.youtube.com/vi/ZklDPx4_-jE/maxresdefault.jpg" alt="RoboNex upper-body teleoperation test" width="75%">
  </a>
</p>
<p align="center"><b>RoboNex upper-body teleoperation test (2026-12-03)</b></p>

# 0. 📖 Introduction

This repository teleoperates humanoid arms with a **Meta Quest 3** and its controllers, in MuJoCo or on the real robot.
The robot copies the operator's arm posture, and its view is streamed back to the headset.

```text
Quest 3 browser (WebXR) <-- Wi-Fi --> laptop (IK, MuJoCo) -- UDP --> robot computer (CAN) --> arm motors
```

| 🤖 Robot | Simulation | Real robot |
| :--- | :---: | :---: |
| RoboNex Ver.3 (5-DoF arms) | ✅ | ✅ |
| Unitree G1 (5 of 7 arm joints) + Dex1 gripper | ✅ | - |
| Unitree G1 right arm (7-DoF) + Dex1-1 gripper, with physics | ✅ | - |

# 1. 📦 Installation

## 1.1 📥 Laptop

```bash
cd ~/humanoid_project
git clone https://github.com/Humanoid-Project/robonex_description.git   # robot model, read from the sibling folder
git clone https://github.com/Humanoid-Project/robonex_xr_teleoperate.git
cd robonex_xr_teleoperate
python3 -m venv .venv          # Python 3.12 or newer
source .venv/bin/activate
pip install -r requirements.txt
```

## 1.2 🔐 Certificate and password

The Quest opens WebXR only over HTTPS. Make a self-signed certificate for the laptop's Wi-Fi IP:

```bash
cd teleop/xr && mkdir -p certs
IP=192.168.8.200   # your laptop IP
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -keyout certs/key.pem -out certs/cert.pem \
  -subj "/CN=robonex-xr" -addext "subjectAltName=IP:$IP,IP:127.0.0.1,DNS:localhost"
```

Set a connection password on each laptop:

```bash
echo 'export XR_TOKEN=<your token>' >> ~/.bashrc && source ~/.bashrc
```

## 1.3 🚀 Launch Parameters

`teleop_arm.py`

| ⚙️ Parameter | 📜 Description | 📌 Default |
| :--- | :--- | :---: |
| `--arm` | Robot: `ver3` or `g1` | `ver3` |
| `--relative` | Follow controller motion from grip-press instead of copying the arm posture | Off |
| `--headless SECONDS` | Run without the viewer for this long | Off |

Environment variables

| ⚙️ Variable | 📜 Description | 📌 Default |
| :--- | :--- | :---: |
| `XR_TOKEN` | Connection password for the Quest page | Random per run |
| `ROBONEX_DESCRIPTION_ROOT` | robonex_description checkout (Ver.3) | Sibling `robonex_description` |
| `G1_URDF` | `g1_29dof_mode_15_with_dex1_1.urdf` with its `meshes/` folder, for `--arm g1` | - |
| `G1_MJCF` | `assets/scene_33dof.xml` of [lerobot/unitree-g1-mujoco](https://huggingface.co/lerobot/unitree-g1-mujoco), for `g1_vla` | - |

# 2. 💻 Simulation

## 2.1 🚀 Launch

```bash
cd teleop
python teleop_arm.py               # RoboNex Ver.3

export G1_URDF=/path/to/g1_29dof_mode_15_with_dex1_1.urdf
python teleop_arm.py --arm g1      # Unitree G1 + Dex1
```

1. Connect the Quest and the laptop to the same Wi-Fi.
2. In the Quest browser, open `https://<laptop IP>:8443/?token=<your token>` and accept the certificate warning.
3. Press **시작 (패스스루)** for passthrough or **시작 (VR)** for VR, and allow body tracking.
4. Move the arms with the controllers:

| 🎮 Input | Action |
| :--- | :--- |
| Hold grip | That arm follows |
| Release grip | That arm stops and holds |
| Trigger | Closes the gripper (G1 only) |

> **Note:** One headset can connect at a time.

## 2.2 🧊 G1 VLA Scene

The G1 right arm picks up a cube from a table, with physics. Details: [g1_vla/README.md](teleop/g1_vla/README.md).

```bash
cd teleop/g1_vla
export G1_MJCF=/path/to/unitree-g1-mujoco/assets/scene_33dof.xml
python teleop_g1_vla.py            # connect the Quest as in 2.1
```

## 2.3 🧪 Check Without the Quest

```bash
cd teleop
python utils/ik_demo.py --headless      # IK accuracy and body clearance (--arm g1 for the G1)
python g1_vla/ik_demo.py --headless     # G1 VLA arm: IK and servo tracking
python g1_vla/grasp_test.py             # G1 VLA arm: scripted cube pick (--show to watch)
```

## 2.4 🔚 Exit

Close the MuJoCo viewer.

# 3. 🤖 Real Robot

> ![Warning](https://img.shields.io/badge/Warning-Important-red)
>
> 1. Fix the robot in place, keep people away from the arms, and keep the emergency stop in reach.
> 2. The arms move to zero as soon as you press Enter on the robot computer.
> 3. Match your arms to the robot's pose before holding grip: the robot moves to your posture at up to 3 rad/s.
> 4. Use a private Wi-Fi network.

## 3.1 📥 Robot Computer Setup

```bash
cd robonex_xr_teleoperate/teleop/real
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## 3.2 🚀 Launch

Robot computer:

```bash
cd robonex_xr_teleoperate/teleop/real
.venv/bin/python arm_bridge.py --remote <laptop IP> --dry-run   # print the plan, no CAN
.venv/bin/python arm_bridge.py --remote <laptop IP>             # --arm left|right for one arm
```

Laptop:

```bash
cd robonex_xr_teleoperate/teleop/real
../../.venv/bin/python quest_to_real.py --self-test             # loopback check, no robot
../../.venv/bin/python quest_to_real.py --robot-host <robot computer IP>
```

Then press Enter on the robot computer after its checks, and connect the Quest as in 2.1.

| 🛡️ Safety | Behaviour |
| :--- | :--- |
| Speed and acceleration limit | 3.0 rad/s, 15 rad/s² (0.5 rad/s for moves to zero) |
| No new targets for 0.5 s | Hold the current position |
| Overspeed (5.0 rad/s) or tracking error (12°) | Hold, then lower the arms and stop |
| Any other fault | Stop at once |

> **Note:** Wi-Fi power save on the laptop adds 100-250 ms stalls. Turn it off, then reconnect:
> `nmcli con modify <wifi> 802-11-wireless.powersave 2`

## 3.3 🔚 Exit

Press **Ctrl-C** on the robot computer. The arms move to zero, hang down, and the motors stop.
Press **Ctrl-C** again to stop at once; the arms may drop.

# 4. 🗺️ Codebase Overview

```text
robonex_xr_teleoperate/
├── README.md
├── Device.md                   # required devices, arm actuators, CAN channels
├── requirements.txt            # laptop
└── teleop/
    ├── teleop_arm.py           # main: Quest -> IK -> MuJoCo, --arm ver3 | g1
    ├── xr/
    │   ├── server.py           # HTTPS + WebSocket on 8443, serves index.html
    │   ├── index.html          # WebXR page on the Quest
    │   ├── certs/              # self-signed certificate, not in git
    │   └── logs/               # run logs, not in git
    ├── robot_control/
    │   ├── robot_arm_ik.py     # mink IK: 5 arm joints, joint/velocity limits, arm-body collision
    │   ├── robot_ver3.py       # RoboNex Ver.3 values and model loading
    │   └── robot_g1.py         # Unitree G1 values and model loading
    ├── real/
    │   ├── quest_to_real.py    # laptop: Ver.3 teleop -> UDP arm targets
    │   ├── arm_bridge.py       # robot computer: UDP targets -> arm motors 16-25, safety, zero on stop
    │   ├── safety.py, udp_link.py  # copied from robonex_rl_lab deploy (motor safety, UDP packets)
    │   ├── requirements.txt    # robot computer
    │   └── test_arm_bridge.py  # whole flow on fake motors
    ├── g1_vla/                 # G1 right arm + Dex1-1 with physics, for VLA data (robot.py, scene.py,
    │                           #   ik.py, teleop_g1_vla.py, ik_demo.py, grasp_test.py, README.md)
    └── utils/
        ├── ik_demo.py          # IK test without the Quest (--headless for numbers)
        ├── view_robot.py       # model viewer, swings each arm joint
        ├── analyze_log.py      # receive gaps and jitter from a server log
        └── latency_report.py   # pose -> headset view latency per stage
```

# 5. 🛠️ Hardware

See the [device document](Device.md).

# 6. 🙏 Acknowledgement

1. https://github.com/unitreerobotics/xr_teleoperate (README layout)
2. https://github.com/google-deepmind/mujoco
3. https://github.com/kevinzakka/mink
4. https://github.com/unitreerobotics/unitree_ros
5. https://huggingface.co/lerobot/unitree-g1-mujoco

# 7. 📄 License

Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 RoboNex. See [NOTICE](NOTICE).
