# g1_vla

G1 right arm + Dex1-1 gripper teleop with physics, for recording VLA demonstrations (pick and place).
Installation, certificate, password and Quest connection: [main README](../../README.md).

## Run

```bash
cd teleop/g1_vla
export G1_MJCF=/path/to/unitree-g1-mujoco/assets/scene_33dof.xml
python teleop_g1_vla.py        # right grip: arm follows, right trigger: gripper closes
python ik_demo.py --headless   # IK and servo tracking check, no Quest
python grasp_test.py           # scripted cube pick, slip check (--show to watch)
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
`scene.py` adds a table (top 0.80 m) and a 5 cm, 100 g cube in front of the right hand. Contacts use an
elliptic friction cone with impratio 10 (the default let a held cube creep 2.1 cm in 10 s; now 0.11 cm),
and the fingers use kp 700 so a 5 cm cube is squeezed at ~17 N, below the 20 N limit, which keeps it
centred. `grasp_test.py` (2026-12-19): the approach moves the cube 0.03 cm, the cube rises 14.0 cm with
the hand, and slips at most 0.72 cm in the hand while lifted, held, shaken (+-5 cm at 1 Hz) and carried.
