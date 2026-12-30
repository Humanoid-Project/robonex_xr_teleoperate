"""Quest controllers drive the G1 right arm and Dex1-1 gripper in MuJoCo (fixed base, physics).
The IK pose is the position servo target (see robot.py).

Hold grip to move that arm; release to freeze it.  Run:  python teleop_g1_vla.py
"""
import asyncio
import io
import os
import sys
import threading
import time
import traceback
from pathlib import Path

# Headset-view renderer must use GLFW like the laptop viewer: an EGL renderer next to the
# viewer failed ("Failed to make the EGL context current") or hung (2026-11-26).
os.environ.setdefault("MUJOCO_GL", "glfw")

import mink
import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xr import server
from ik import ArmIK
from robot import (HEADSET_CAMERA, ELBOW_BODY, GRIPPER_CLOSED, GRIPPER_JOINTS, GRIPPER_OPEN, HAND_BODY,
                   SHOULDER_BODY)
import scene
from scene import load_model

RATE = 50             # Hz control loop
SCALE = 0.7           # robot hand motion per controller motion; tune by feel
GRIP_ON = 0.5         # grip value that engages the clutch
STALE_S = 0.10        # hold the arm if no fresh message for this long
JUMP_M = 0.15         # controller moved more than this in one tick -> re-anchor, don't follow
HEADSET_EVERY = 3     # send a view to the headset every N ticks (50/3 = ~17 fps)
MAX_HAND_SPEED = 5.0  # m/s, faster than this between two messages is a tracking jump
MIN_BONE_M = 0.01     # shorter tracked arm segments are invalid
GLITCH_M = 0.15       # body-tracked wrist this far from the controller -> controller glitched
ENTER = 257           # GLFW key code: Enter in the MuJoCo window starts a new episode
NEW_EPISODE = threading.Event()


ROBOT_CAMERAS = ("head_camera", "right_wrist_cam")   # MJCF cameras shown beside the main view
CAM_W, CAM_H = 640, 480   # robot camera render size; halved for the headset and for a small viewer


def aim(cam):
    """Point a free camera at the main view: behind the robot, looking down."""
    cam.lookat[:] = HEADSET_CAMERA["lookat"]
    cam.distance, cam.azimuth, cam.elevation = HEADSET_CAMERA["distance"], 0, HEADSET_CAMERA["elevation"]
    return cam


def views(model):
    """render(data, main) -> (main view or None, [robot camera images]).

    Main view: camera behind G1 (it faces +x), so the user's right is the robot's right, 640x480.
    Robot cameras: CAM_W x CAM_H each.
    """
    main_r, cam_r = mujoco.Renderer(model, 480, 640), mujoco.Renderer(model, CAM_H, CAM_W)
    cam = aim(mujoco.MjvCamera())

    def render(data, main=True):
        side = []
        for name in ROBOT_CAMERAS:
            cam_r.update_scene(data, name)
            side.append(cam_r.render().copy())
        if not main:
            return None, side
        main_r.update_scene(data, cam)
        return main_r.render(), side
    return render


def split_jpeg(main, side):
    """Headset panel, 960x480: main view on the left, robot cameras (half size) stacked on the right."""
    w, h = CAM_W // 2, CAM_H // 2
    sheet = np.zeros((480, 640 + w, 3), np.uint8)
    sheet[:, :640] = main
    for i, img in enumerate(side):
        sheet[i * h:(i + 1) * h, 640:] = img[::2, ::2]
    buf = io.BytesIO()
    Image.fromarray(sheet).save(buf, "JPEG", quality=70)
    return buf.getvalue()


def overlay(viewer, side):
    """Robot camera images stacked at the top right of the 3D view in the laptop viewer window: full size
    when two fit in the window height, else half size."""
    vp = viewer.viewport
    if vp is None:
        return
    k = 1 if vp.height >= 2 * CAM_H and vp.width >= 2 * CAM_W else 2
    w, h = CAM_W // k, CAM_H // k
    if vp.width < 2 * w:
        return
    right, top = vp.left + vp.width - w, vp.bottom + vp.height
    viewer.set_images([(mujoco.MjrRect(right, top - (i + 1) * h, w, h), np.ascontiguousarray(img[::k, ::k]))
                       for i, img in enumerate(side)])


# WebXR (x right, y up, -z forward)  ->  MuJoCo / G1 (x forward, y left, z up)
XR_TO_MJ = np.array([[0, 0, -1],
                     [-1, 0, 0],
                     [0, 1, 0]], float)


def controller_pose(hand):
    """WebXR controller dict -> (position, rotation matrix) in MuJoCo axes."""
    p = XR_TO_MJ @ np.asarray(hand["pos"], float)
    x, y, z, w = hand["quat"]
    r = XR_TO_MJ @ mink.SO3(np.array([w, x, y, z])).as_matrix() @ XR_TO_MJ.T
    return p, r


class Clutch:
    """Maps controller motion since grip-press onto the hand pose at grip-press."""

    def __init__(self, hand_pose):
        self.target = hand_pose
        self.anchor = None      # (controller p, controller R, hand SE3) at engage
        self.prev_p = None

    def update(self, hand, fresh, hand_now):
        on = fresh and hand is not None and hand["grip"] > GRIP_ON and hand.get("tracked", True)
        if not on:
            self.anchor = None
            return self.target
        p, r = controller_pose(hand)
        if self.anchor is None or np.linalg.norm(p - self.prev_p) > JUMP_M:
            self.anchor = (p, r, hand_now)   # engage (or re-anchor after a tracking jump)
        self.prev_p = p
        p0, r0, h0 = self.anchor
        pos = h0.translation() + SCALE * (p - p0)
        rot = mink.SO3.from_matrix(r @ r0.T) @ h0.rotation()
        self.target = mink.SE3.from_rotation_and_translation(rot, pos)
        return self.target


def swivel_frame(axis):
    """Reference directions around the shoulder->wrist axis: 0 rad = elbow pointing down."""
    down = np.array([0.0, 0.0, -1.0])
    r = down - (down @ axis) * axis
    if np.linalg.norm(r) < 1e-6:       # arm pointing straight up/down: use forward instead
        r = np.array([1.0, 0, 0]) - axis[0] * axis
    r /= np.linalg.norm(r)
    return r, np.cross(axis, r)


def swivel_angle(shoulder, elbow, wrist):
    """Elbow rotation about the shoulder->wrist axis, in MuJoCo axes."""
    a = (wrist - shoulder) / np.linalg.norm(wrist - shoulder)
    r, b = swivel_frame(a)
    return float(np.arctan2((elbow - shoulder) @ b, (elbow - shoulder) @ r))


def human_swivel(side, msg):
    body = (msg.get("body") or {}).get(side) or {}
    if not (body.get("arm-upper") and body.get("arm-lower") and body.get("hand-wrist")):
        return None
    s, e, w = (XR_TO_MJ @ np.asarray(body[k], float) for k in ("arm-upper", "arm-lower", "hand-wrist"))
    if min(np.linalg.norm(e - s), np.linalg.norm(w - e), np.linalg.norm(w - s)) < MIN_BONE_M:
        return None
    return swivel_angle(s, e, w)


def elbow_on_circle(shoulder, wrist, upper, fore, phi):
    """Elbow position for a two-link arm reaching `wrist`, rotated phi about the shoulder->wrist axis."""
    d = np.clip(np.linalg.norm(wrist - shoulder), abs(upper - fore) + 1e-3, upper + fore - 1e-3)
    a = (wrist - shoulder) / np.linalg.norm(wrist - shoulder)
    c = (upper ** 2 - fore ** 2 + d ** 2) / (2 * d)
    rho = np.sqrt(max(upper ** 2 - c ** 2, 0.0))
    r, b = swivel_frame(a)
    return shoulder + c * a + rho * (np.cos(phi) * r + np.sin(phi) * b)


def controller_glitched(side, msg):
    body = (msg.get("body") or {}).get(side) or {}
    hand = msg.get(side)
    return bool(hand and body.get("hand-wrist")
                and np.linalg.norm(np.subtract(body["hand-wrist"], hand["pos"])) > GLITCH_M)


def body_points(side, msg):
    """Human shoulder, elbow, wrist of one arm in MuJoCo axes, or None."""
    body = (msg.get("body") or {}).get(side) or {}
    keys = ("arm-upper", "arm-lower", "hand-wrist")
    if not all(body.get(k) for k in keys):
        return None
    s, e, w = (XR_TO_MJ @ np.asarray(body[k], float) for k in keys)
    if min(np.linalg.norm(e - s), np.linalg.norm(w - e)) < MIN_BONE_M:
        return None
    return [s, e, w]


def torso_frame(msg):
    """Human torso yaw frame (columns: forward, left, up) from the two shoulder joints."""
    pts = [body_points(s, msg) for s in ("left", "right")]
    if None in pts:
        return None
    left = pts[0][0] - pts[1][0]
    left[2] = 0.0                       # yaw only: leaning does not tilt the robot's arms
    if np.linalg.norm(left) < 0.05:
        return None
    y = left / np.linalg.norm(left)
    z = np.array([0.0, 0.0, 1.0])
    return np.column_stack([np.cross(y, z), y, z])


def unit(v):
    return v / np.linalg.norm(v)


class Teleop:
    """One control tick: message -> hand + elbow targets -> IK -> qpos.

    absolute (default): while grip is held, the robot copies the user's current arm posture
    (upper-arm and forearm directions in the user's torso frame, so arm lengths do not matter).
    relative: the older clutch mode, hand follows controller motion since grip-press.
    """

    def __init__(self, model, use_elbow=True, mode="absolute", q=None):
        self.ik = ArmIK(model, q=q)
        self.clutch = {s: Clutch(self.ik.hand_pose(s)) for s in self.ik.sides}
        self.upper = {s: np.linalg.norm(self.elbow_pos(s) - self.shoulder_pos(s)) for s in self.ik.sides}
        self.fore = {s: self.ik.forearm_length(s) for s in self.ik.sides}
        self.use_elbow = use_elbow
        self.mode = mode
        self.engaged = {s: False for s in self.ik.sides}
        self.hold = {s: self.ik.hand_pose(s) for s in self.ik.sides}
        self.accepted = {}   # side -> (elbow + wrist in the torso frame, Quest time ms) last followed
        self.jumped = {s: False for s in self.ik.sides}   # tracking jump: hold until it returns or grip is released
        self.rot_anchor = {}   # side -> (controller rotation in torso frame, robot hand rotation) at grip-press
        self.gripper_adr = {s: [model.jnt_qposadr[model.joint(j).id] for j in GRIPPER_JOINTS[s]]
                            for s in self.ik.sides}
        self.gripper = {s: GRIPPER_OPEN for s in self.ik.sides}

    def tracking_jumped(self, side, points, t):
        if side in self.accepted:
            last, last_t = self.accepted[side]
            moved = np.linalg.norm(points - last, axis=1).max()
            if self.jumped[side]:
                self.jumped[side] = moved > JUMP_M
            elif self.engaged[side]:
                self.jumped[side] = moved > max(JUMP_M, MAX_HAND_SPEED * (t - last_t) / 1000)
        if not self.jumped[side]:
            self.accepted[side] = (points, t)
        return self.jumped[side]

    def absolute_targets(self, msg, fresh):
        targets, elbows = {}, {}
        torso = torso_frame(msg)
        for s in self.ik.sides:
            hand, pts = msg.get(s), body_points(s, msg)
            if fresh and hand is not None and hand["grip"] <= GRIP_ON:
                self.jumped[s] = False
            on = (fresh and hand is not None and hand["grip"] > GRIP_ON and hand.get("tracked", True)
                  and pts is not None and torso is not None)
            if on:
                sh, el, wr = pts
                on = not self.tracking_jumped(s, np.array([el - sh, wr - sh]) @ torso, msg.get("t", 0.0))
            if not on:
                self.engaged[s] = False
                targets[s] = self.hold[s]
                continue
            upper_dir = torso.T @ unit(el - sh)    # torso frame == robot world frame (fixed base)
            fore_dir = torso.T @ unit(wr - el)
            elbow = self.shoulder_pos(s) + self.upper[s] * upper_dir
            pos = elbow + self.fore[s] * fore_dir
            # Wrist roll: controller rotation since grip-press, applied to the robot hand.
            r = torso.T @ controller_pose(hand)[1]
            if not self.engaged[s]:
                self.rot_anchor[s] = (r, self.ik.hand_pose(s).rotation())
            r0, h0 = self.rot_anchor[s]
            rot = mink.SO3.from_matrix(r @ r0.T) @ h0
            targets[s] = self.hold[s] = mink.SE3.from_rotation_and_translation(rot, pos)
            elbows[s] = elbow
            self.engaged[s] = True
        return targets, elbows

    def step(self, msg, fresh, dt=1 / RATE):
        if self.mode == "absolute":
            targets, elbows = self.absolute_targets(msg, fresh)
            q = self.ik.step(targets, dt, elbows).copy()
        else:
            q = self.relative_step(msg, fresh, dt).copy()
        # Trigger (index finger) closes the gripper: 0 = open, 1 = closed. Kinematic only; the IK
        # keeps the fingers frozen, so this just overwrites them in the returned qpos.
        for s in self.ik.sides:
            if fresh and msg.get(s):
                self.gripper[s] = GRIPPER_OPEN + msg[s].get("trigger", 0.0) * (GRIPPER_CLOSED - GRIPPER_OPEN)
            q[self.gripper_adr[s]] = self.gripper[s]
        return q

    def body_pos(self, name):
        return self.ik.config.get_transform_frame_to_world(name, "body").translation()

    def shoulder_pos(self, side):
        return self.body_pos(SHOULDER_BODY[side])

    def elbow_pos(self, side):
        return self.body_pos(ELBOW_BODY[side])

    def robot_swivel(self, side):
        return swivel_angle(self.shoulder_pos(side), self.elbow_pos(side), self.ik.hand_pose(side).translation())

    def relative_step(self, msg, fresh, dt):
        targets, elbows = {}, {}
        for s in self.ik.sides:
            hand = None if controller_glitched(s, msg) else msg.get(s)
            targets[s] = self.clutch[s].update(hand, fresh, self.ik.hand_pose(s))
            self.engaged[s] = self.clutch[s].anchor is not None
            phi = human_swivel(s, msg) if self.use_elbow and self.clutch[s].anchor else None
            if phi is not None:   # no body tracking -> no elbow task, posture decides
                elbows[s] = elbow_on_circle(self.shoulder_pos(s), targets[s].translation(),
                                            self.upper[s], self.fore[s], phi)
        return self.ik.step(targets, dt, elbows)


def apply(model, data, q):
    """Advance the sim by one control tick toward joint positions q."""
    data.ctrl[:] = q[model.jnt_qposadr[model.actuator_trnid[:, 0]]]
    mujoco.mj_step(model, data, round(1 / RATE / model.opt.timestep))


def control_loop(model, data, viewer=None, seconds=None):
    rng = np.random.default_rng()
    mode = "relative" if "--relative" in sys.argv else "absolute"

    def new_episode():
        """Robot to the scene's home pose, cube and target to new random places, IK restarted there."""
        scene.reset(model, data, rng)
        return Teleop(model, mode=mode, q=data.qpos)

    teleop = new_episode()
    ik = teleop.ik
    print(f"mode: {teleop.mode}  (Enter in the MuJoCo window: new episode)")
    render = views(model)
    n = 0
    start = last_print = time.monotonic()
    # Per-tick target vs actual hand position, to measure how far the robot lags its target.
    tick_log = open(server.ROOT / "logs" / time.strftime("ticks_%Y%m%d_%H%M%S.csv"), "w", buffering=1)
    tick_log.write("tick_s,seq,side,target_x,target_y,target_z,hand_x,hand_y,hand_z\n")
    while viewer is None or viewer.is_running():
        n += 1
        tick = time.monotonic()
        if seconds is not None and tick - start > seconds:
            break
        if NEW_EPISODE.is_set():
            NEW_EPISODE.clear()
            teleop = new_episode()
            ik = teleop.ik
            print("new episode")
        msg = dict(server.latest)
        fresh = tick - msg.get("recv", -1e9) < STALE_S
        apply(model, data, teleop.step(msg, fresh))
        if viewer is not None:
            viewer.sync()
        for s in ik.sides:
            if teleop.engaged[s]:
                tgt, hand = ik.hand[s].transform_target_to_world.translation(), data.body(HAND_BODY[s]).xpos
                tick_log.write(f"{tick:.4f},{msg.get('seq')},{s},{tgt[0]:.4f},{tgt[1]:.4f},{tgt[2]:.4f},"
                               f"{hand[0]:.4f},{hand[1]:.4f},{hand[2]:.4f}\n")
        headset = server.clients and "seq" in msg
        if n % HEADSET_EVERY == 0 and (headset or viewer is not None):
            main, side = render(data, main=headset)
            if viewer is not None:
                overlay(viewer, side)
            if headset:
                server.send_frame(split_jpeg(main, side), n, msg["seq"], tick)
        if tick - last_print > 0.5:
            last_print = tick
            state = " ".join(f"{s[0].upper()}:{'ON ' if teleop.engaged[s] else 'JUMP: re-grip' if teleop.jumped[s] else 'off'}" for s in ik.sides)
            body = "body" if msg.get("body") else "no-body"
            done = "  SUCCESS" if scene.success(model, data) else ""
            print(f"{state}  fresh={fresh}  {body}{done}")
        time.sleep(max(0.0, 1 / RATE - (time.monotonic() - tick)))
    return ik


def start_server_thread():
    stop, ready = threading.Event(), threading.Event()
    errors = []

    async def until_stopped():
        ready.set()
        while not stop.is_set():
            await asyncio.sleep(0.1)

    def serve():
        waiter = until_stopped()
        try:
            asyncio.run(server.serve_quest(waiter))
        except Exception as error:
            waiter.close()
            errors.append(error)

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    while not ready.wait(0.05):
        if not t.is_alive():
            raise SystemExit(f"Quest server did not start: {errors[0]} "
                             f"(needs {server.ROOT}/certs/cert.pem and key.pem, and port {server.PORT} free)")
    return stop


def self_check():
    # A controller raised 10 cm (WebXR +y) must lift the hand SCALE*10 cm (MuJoCo +z).
    up = XR_TO_MJ @ np.array([0, 0.1, 0])
    assert np.allclose(up, [0, 0, 0.1])
    assert np.allclose(XR_TO_MJ @ [0, 0, -1], [1, 0, 0])   # forward -> +x
    assert np.allclose(XR_TO_MJ @ [1, 0, 0], [0, -1, 0])   # right -> -y
    assert np.isclose(np.linalg.det(XR_TO_MJ), 1)

    sh, wr = np.array([0, -0.14, 0.29]), np.array([0.25, -0.2, 0.15])
    for phi in (-2.0, -0.5, 0.0, 0.7, 2.5):
        el = elbow_on_circle(sh, wr, 0.185, 0.189, phi)
        assert np.isclose(np.linalg.norm(el - sh), 0.185) and np.isclose(np.linalg.norm(el - wr), 0.189)
        assert np.isclose(swivel_angle(sh, el, wr), phi)
    assert elbow_on_circle(sh, wr, 0.185, 0.189, 0.0)[2] < (sh[2] + wr[2]) / 2   # 0 rad = elbow down

    # Absolute mode: an arm stretched straight ahead of the user's torso must give a robot hand
    # target straight ahead of the robot shoulder, whichever way the user faces in the room.
    t = Teleop(load_model())
    for yaw in (0.0, np.pi / 2):
        c, s_ = np.cos(yaw), np.sin(yaw)
        turn = lambda v: np.array([c * v[0] + s_ * v[2], v[1], -s_ * v[0] + c * v[2]])  # about WebXR +y
        arm = lambda x: {"arm-upper": turn([x, 1.4, 0]).tolist(), "arm-lower": turn([x, 1.4, -0.3]).tolist(),
                         "hand-wrist": turn([x, 1.4, -0.6]).tolist()}
        ctrl = {"pos": turn([0.2, 1.4, -0.65]).tolist(), "quat": [0, 0, 0, 1], "grip": 1.0, "tracked": True}
        msg = {"right": ctrl, "body": {"left": arm(-0.2), "right": arm(0.2)}}
        t.engaged = {k: False for k in t.engaged}
        targets, elbows = t.absolute_targets(msg, True)
        reach = t.upper["right"] + t.fore["right"]
        assert np.allclose(targets["right"].translation(), t.shoulder_pos("right") + [reach, 0, 0], atol=1e-6)
        assert "left" not in elbows   # left controller missing -> left arm holds

    def arms(right_wrist, t_ms, grip=1.0, right_elbow=(0.2, 1.4, -0.3)):
        return {"t": t_ms, "right": {"pos": [0.2, 1.4, -0.6], "quat": [0, 0, 0, 1], "grip": grip, "tracked": True},
                "body": {"left": {"arm-upper": [-0.2, 1.4, 0], "arm-lower": [-0.2, 1.4, -0.3], "hand-wrist": [-0.2, 1.4, -0.6]},
                         "right": {"arm-upper": [0.2, 1.4, 0], "arm-lower": list(right_elbow), "hand-wrist": right_wrist}}}

    g = Teleop(load_model())
    near, far = [0.2, 1.4, -0.6], [0.2, 1.8, -0.3]
    follow = lambda *args, **kw: "right" in g.absolute_targets(arms(*args, **kw), True)[1]
    assert follow(near, 0) and follow([0.2, 1.45, -0.6], 20)     # normal motion
    assert not follow(far, 40) and not follow(far, 1000)         # jump: hold, also when it lasts
    assert follow(near, 1020)                                    # back where it was: follow again
    assert not follow(far, 1040) and not follow(far, 1060, grip=0.0) and follow(far, 1080)   # re-grip accepts it
    assert not follow(far, 1100, right_elbow=(0.2, 1.4, 0))      # elbow on the shoulder: hold
    assert np.isfinite(g.step(arms(far, 1120, right_elbow=(0.2, 1.4, 0)), True)).all()

    # Trigger fully pressed closes the gripper.
    q = t.step({"right": {"pos": [0, 1, 0], "quat": [0, 0, 0, 1], "grip": 0, "trigger": 1.0}}, True)
    assert np.allclose(q[t.gripper_adr["right"]], GRIPPER_CLOSED)


    def hand(pos, yaw_deg=0.0, grip=1.0):
        h = np.radians(yaw_deg) / 2   # rotation about WebXR +y (up)
        return {"pos": pos, "quat": [0, np.sin(h), 0, np.cos(h)], "grip": grip, "tracked": True}

    home = mink.SE3.from_translation(np.array([0.2, -0.15, 0.1]))
    c = Clutch(home)
    c.update(hand([0, 1, 0]), True, home)                       # engage
    t = c.update(hand([0, 1.1, 0], yaw_deg=90), True, home)     # up 10 cm, turn left 90 deg
    assert np.allclose(t.translation(), home.translation() + [0, 0, SCALE * 0.1])
    assert np.allclose(t.rotation().as_matrix() @ [1, 0, 0], [0, 1, 0], atol=1e-9)  # MuJoCo +z yaw
    held = c.update(hand([0, 1.5, 0]), False, home)             # stale message -> hold
    assert c.anchor is None and np.allclose(held.translation(), t.translation())
    c.update(hand([0, 1.5, 0]), True, t)                        # re-engage where the hand is
    j = c.update(hand([0, 2.0, 0]), True, t)                    # 50 cm in one tick -> re-anchor
    assert np.allclose(j.translation(), t.translation())


if __name__ == "__main__":
    self_check()
    stop = start_server_thread()
    model = load_model()
    data = mujoco.MjData(model)
    code = 1
    try:
        if "--headless" in sys.argv:   # for testing with a fake client
            ik = control_loop(model, data, seconds=float(sys.argv[sys.argv.index("--headless") + 1]))
            for s in ik.sides:
                print(s, "hand", np.round(ik.hand_pose(s).translation(), 4).tolist())
        else:
            with mujoco.viewer.launch_passive(model, data,
                                              key_callback=lambda k: k == ENTER and NEW_EPISODE.set()) as viewer:
                aim(viewer.cam)
                control_loop(model, data, viewer)
        code = 0
    except KeyboardInterrupt:
        code = 130
    except Exception:
        traceback.print_exc()
    finally:
        stop.set()
        sys.stdout.flush()
        # ponytail: the MuJoCo 4.0.1 passive viewer segfaults during interpreter shutdown
        # (even with no renderer). All work is done and the log is line-buffered, so skip
        # shutdown. Drop this once a MuJoCo release exits cleanly.
        os._exit(code)
