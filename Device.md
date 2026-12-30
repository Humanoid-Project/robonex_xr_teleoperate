# 5. 🛠️ Hardware

## 5.1 🎮 Teleoperation Devices

| Item | Quantity | Specification | Simulation | Real robot |
| :--- | :---: | :--- | :---: | :---: |
| XR headset | 1 | [Meta Quest 3](https://www.meta.com/quest/quest-3/) with both controllers | Required | Required |
| Laptop | 1 | Linux with a display (used on Ubuntu 22.04), Python 3.12 or newer | Required | Required |
| Wi-Fi router | 1 | Private 5 GHz network for the headset, laptop and robot computer | Required | Required |
| Robot | 1 | RoboNex Ver.3 | - | Required |
| Robot computer | 1 | NVIDIA Jetson Orin, on the robot | - | Required |
| CAN interface | 1 | RobStride CAN hub V03 (SocketCAN, 1 Mbps) | - | Required |
| Emergency stop | 1 | Cuts motor power, within the operator's reach | - | Required |

## 5.2 🦾 RoboNex Ver.3 Arms

Five actuators per arm. Joint limits are from `robonex_description`.

| Joint | Actuator | Left ID | Left limit (deg) | Right ID | Right limit (deg) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Shoulder pitch | RS02 | 16 | -85 to +175 | 21 | -175 to +85 |
| Shoulder roll | RS10P | 17 | -88 to +3 | 22 | -3 to +88 |
| Shoulder yaw | RS00 | 18 | -88 to +84 | 23 | -84 to +88 |
| Elbow | RS00 | 19 | -106 to +38 | 24 | -38 to +106 |
| Wrist roll | RS05 | 20 | -180 to +180 | 25 | -180 to +180 |

The gripper is not available yet.

## 5.3 🔌 CAN Channels

| Arm | Default channel |
| :--- | :---: |
| Left (ID 16-20) | `can2` |
| Right (ID 21-25) | `can3` |

If the wiring differs, set the channels in `~/.config/robonex/bus_map.json` on the robot computer.
`arm_bridge.py --dry-run` prints the channel of every actuator.
