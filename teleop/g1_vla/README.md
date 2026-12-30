# g1_vla

G1 right arm + Dex1-1 gripper teleop with physics, for recording VLA demonstrations (pick and place).
Installation, certificate, password and Quest connection: [main README](../../README.md).

## Run

```bash
cd teleop/g1_vla
export G1_MJCF=/path/to/unitree-g1-mujoco/assets/scene_33dof.xml
python teleop_g1_vla.py        # right grip: arm follows, right trigger: gripper closes, Enter: new episode
python preview.py              # logs/scene_preview.png: the scene from four cameras
python pick_place_test.py      # scripted pick and place on random scenes (--show to watch)
python grasp_test.py           # scripted cube pick, slip check (--show to watch)
python ik_demo.py --headless   # IK and servo tracking check, no Quest
```

## Model and measurements

The model is `assets/scene_33dof.xml` from the Hugging Face repo
[lerobot/unitree-g1-mujoco](https://huggingface.co/lerobot/unitree-g1-mujoco) (G1 + Dex1-1, checked at
`b00f8b1`; not vendored, the repo states no overall license); download its `assets/` folder.
`robot.py` keeps the right arm (7 joints, wrist unlocked) and its two gripper fingers; the base, legs, waist
and left arm are fixed. The torque motors become position servos (kp 150 arm, 30 wrist pitch/yaw,
700 fingers, critically damped, MJCF force limits kept) with gravity feed-forward; each 20 ms tick steps
the physics 5 times. `ik_demo.py --headless` (2026-12-19): hand holds within 0.00 cm, follows a 10 cm
circle within 0.27 cm of the IK pose, 20 ms behind.
The idle left arm is fixed hanging down. Both the laptop viewer and the headset panel show the main view
(behind the robot) with the robot's `head_camera` and `right_wrist_cam` on the right (640x480 each in
the viewer when the window is at least 960 px tall, else 320x240; 320x240 on the headset).

Task (`scene.py`): pick the 5 cm, 100 g red cube and place it on the 10 cm green square. Table top 0.90 m:
the shoulder is at 1.082 m and the arm (shoulder to wrist) only 0.37 m, so on a 0.80 m table almost
nothing was reachable with a level hand. Each episode (`reset`, Enter in the teleop window) starts the arm
at the `home` keyframe (hand level, 10 cm above the work area) and puts the cube (yaw +-45 deg) and the
square at random in x 0.27-0.37, y -0.28 to -0.12 m, at least 10 cm apart. `success` = cube resting with
its centre inside the square and no finger touching it; the teleop prints SUCCESS.
Contacts use an elliptic friction cone with impratio 10 (the default let a held cube creep 2.1 cm in 10 s;
now 0.11 cm), and the fingers use kp 700 so a 5 cm cube is squeezed at ~17 N, below the 20 N limit, which
keeps it centred. Checks (2026-12-19): `pick_place_test.py` 100/100 random episodes; `grasp_test.py` lifts
the cube 15 cm with the hand, slip 0.20 cm while lifted and held, 1.04 cm after shaking (+-5 cm at 1 Hz)
and carrying.
