"""Task scene: a table and one cube in front of the G1 right hand (pelvis fixed at 0.793 m)."""
import mujoco

import robot

TABLE_TOP = 0.80             # m, world z; the hand rests at 0.888 at the zero pose
TABLE_X = (0.25, 0.75)       # m, front and back edge (robot faces +x)
TABLE_HALF_Y = 0.40
CUBE_HALF = 0.025            # 5 cm cube: fits the 9.5 cm open gripper
CUBE_MASS = 0.1              # kg
CUBE_XY = (0.40, -0.15)      # in front of the right hand
FRICTION = [1.0, 0.005, 0.0001]   # same as the Dex1 finger geoms


def load_model():
    spec = robot.load_spec()
    w = spec.worldbody
    hx = (TABLE_X[1] - TABLE_X[0]) / 2
    w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, TABLE_HALF_Y, TABLE_TOP / 2],
               pos=[TABLE_X[0] + hx, 0, TABLE_TOP / 2], rgba=[0.55, 0.42, 0.3, 1], friction=FRICTION)
    cube = w.add_body(name="cube", pos=[*CUBE_XY, TABLE_TOP + CUBE_HALF])
    cube.add_freejoint(name="cube")
    cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, mass=CUBE_MASS,
                  rgba=[0.85, 0.15, 0.1, 1], friction=FRICTION, condim=4)
    return spec.compile()
