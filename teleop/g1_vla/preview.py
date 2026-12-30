"""Picture of the scene from four cameras, at an episode start and with the cube held: logs/scene_preview.png.

  python preview.py [seed]     # seed picks the random cube and target places (default 3)
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import pick_place_test
import scene
from grasp_test import follow
from ik import ArmIK

W, H = 480, 360
VIEWS = [("side", dict(lookat=[0.3, -0.1, 0.95], distance=1.6, azimuth=135, elevation=-25)),
         ("behind (headset view)", dict(lookat=[0.25, 0, 0.943], distance=1.4, azimuth=0, elevation=-45)),
         ("head_camera", None), ("right_wrist_cam", None)]


def shots(renderer, data):
    out = []
    for name, free in VIEWS:
        cam = name
        if free:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = free["lookat"]
            cam.distance, cam.azimuth, cam.elevation = free["distance"], free["azimuth"], free["elevation"]
        renderer.update_scene(data, cam)
        out.append((name, Image.fromarray(renderer.render())))
    return out


if __name__ == "__main__":
    model = scene.load_model()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, H, W)
    cube, yaw, target = scene.reset(model, data, np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 3))
    rows = [("episode start (home pose)", shots(renderer, data))]
    rot, segs = pick_place_test.segments(cube, yaw, target)
    for phase in follow(model, data, ArmIK(model, q=data.qpos), rot, segs):
        if phase == 4:            # lifted, moving toward the target
            break
    rows.append(("cube grasped and lifted", shots(renderer, data)))
    sheet = Image.new("RGB", (W * len(VIEWS), (H + 30) * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for j, (label, row) in enumerate(rows):
        for i, (name, img) in enumerate(row):
            sheet.paste(img, (i * W, 30 + j * (H + 30)))
            draw.text((i * W + 8, 8 + j * (H + 30)), f"{label} | {name}", fill="black")
    out = Path(__file__).parent / "logs" / "scene_preview.png"
    out.parent.mkdir(exist_ok=True)
    sheet.save(out)
    print(out)
