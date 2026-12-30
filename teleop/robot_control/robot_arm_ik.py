"""Hand-pose IK for the driven arm joints (mink).  Every other DOF is frozen exactly."""
import mink
import numpy as np

POSITION_COST = 1.0
# 5 DOF arm cannot hold an arbitrary orientation while moving. At 0.1 orientation pulled the
# hand 4.7 cm off a 10 cm circle; at 0.01 position error was 0.08 cm max (ik_demo, 2026-11-26).
ORIENTATION_COST = 0.01
POSTURE_COST = 1e-2         # keeps the elbow near the zero pose in the null space
HOME_GAP = 0.02             # m, MIN_GAP for the automatic move to zero (the zero pose itself has 2.6 cm)
HOME_SPEED = 0.5            # rad/s, automatic move to the zero pose
MAX_JOINT_SPEED = 3.0       # rad/s, caps how fast IK may swing a joint
LM_DAMPING = 1.0            # smooths motion near singularities / unreachable targets
# Elbow target from the human swivel angle. Replay of logs/elbow_20261126_144317.jsonl:
# swivel error p90 122 deg (no elbow) -> 41 (0.3) -> 29 (1.0) -> 30 (3.0); hand error unchanged.
ELBOW_COST = 1.0
MIN_GAP = 0.005             # m, closest an arm link may get to the body or the other arm
DETECT_GAP = 0.08           # m, start avoiding below this (> MIN_GAP + max step per tick)


def collision_geoms(model, bodies):
    ids = {model.body(b).id for b in bodies}
    return [g for g in range(model.ngeom) if model.geom_bodyid[g] in ids
            and (model.geom_contype[g] or model.geom_conaffinity[g])]


def collision_pairs(model, robot, sides):
    arm = {s: collision_geoms(model, robot.ARM_COLLISION_BODIES[s]) for s in ("left", "right")}
    arm_ids = {model.body(f"{s}_{robot.ARM_ROOT}").id for s in ("left", "right")}
    in_arm = lambda b: b in arm_ids or (b and in_arm(model.body_parentid[b]))
    body = collision_geoms(model, [model.body(b).name for b in range(model.nbody) if not in_arm(b)])
    pairs = [(arm[s], body) for s in sides]
    if len(sides) == 2:
        pairs.append((arm["left"], arm["right"]))
    return pairs


class ArmIK:
    def __init__(self, model, robot, sides=("left", "right")):
        self.model = model
        self.robot = robot
        self.sides = sides
        self.config = mink.Configuration(model)
        self.hand = {
            s: mink.FrameTask(robot.HAND_BODY[s], "body", position_cost=POSITION_COST,
                              orientation_cost=ORIENTATION_COST, lm_damping=LM_DAMPING)
            for s in sides
        }
        self.elbow = {s: mink.FrameTask(robot.ELBOW_BODY[s], "body", position_cost=ELBOW_COST,
                                        orientation_cost=0.0, lm_damping=LM_DAMPING)
                      for s in sides}
        self.posture = mink.PostureTask(model, cost=POSTURE_COST)
        self.posture.set_target_from_configuration(self.config)

        driven = [model.joint(j).id for s in sides for j in robot.ARM_JOINTS[s]]
        self.driven_dofs = [int(model.jnt_dofadr[j]) for j in driven]
        frozen = [i for i in range(model.nv) if i not in self.driven_dofs]
        self.freeze = mink.DofFreezingTask(model, dof_indices=frozen)
        self.limits = [
            mink.ConfigurationLimit(model),
            mink.VelocityLimit(model, {model.joint(j).name: MAX_JOINT_SPEED for j in driven}),
            mink.CollisionAvoidanceLimit(model, collision_pairs(model, robot, sides),
                                         minimum_distance_from_collisions=MIN_GAP,
                                         collision_detection_distance=DETECT_GAP),
        ]

        self.zero = self.config.q.copy()
        self.driven_qpos = [int(model.jnt_qposadr[j]) for j in driven]
        self.home = mink.PostureTask(model, cost=1.0)
        self.home.set_target(self.zero)
        self.home_limits = [self.limits[0],
                            mink.VelocityLimit(model, {model.joint(j).name: HOME_SPEED for j in driven}),
                            mink.CollisionAvoidanceLimit(model, collision_pairs(model, robot, sides),
                                                         minimum_distance_from_collisions=HOME_GAP,
                                                         collision_detection_distance=DETECT_GAP)]

    def home_error(self):
        return float(np.abs(self.config.q - self.zero)[self.driven_qpos].max())

    def home_step(self, dt):
        """One step of every driven joint toward the zero pose, keeping HOME_GAP to the body and the other arm."""
        v = mink.solve_ik(self.config, [self.home], dt, "daqp", limits=self.home_limits, constraints=[self.freeze])
        if np.isfinite(v).all():
            self.config.integrate_inplace(v, dt)
        return self.config.q

    def hand_pose(self, side):
        return self.config.get_transform_frame_to_world(self.robot.HAND_BODY[side], "body")

    def forearm_length(self, side):
        return float(np.linalg.norm(self.hand_pose(side).translation()
                                    - self.config.get_transform_frame_to_world(self.robot.ELBOW_BODY[side], "body").translation()))

    def step(self, targets, dt, elbows=None):
        """targets: {side: mink.SE3}; sides without a target hold their pose.
        elbows: {side: elbow position}; only the sides given get an elbow task. Returns qpos."""
        elbows = elbows or {}
        tasks = [*self.hand.values(), self.posture]
        for s in self.sides:
            self.hand[s].set_target(targets.get(s) or self.hand_pose(s))
            if elbows.get(s) is not None:
                self.elbow[s].set_target(mink.SE3.from_translation(np.asarray(elbows[s], float)))
                tasks.append(self.elbow[s])
        v = mink.solve_ik(self.config, tasks, dt, "daqp",
                          limits=self.limits, constraints=[self.freeze])
        if np.isfinite(v).all():
            self.config.integrate_inplace(v, dt)
        return self.config.q


def pose(position, wxyz):
    return mink.SE3.from_rotation_and_translation(mink.SO3(np.asarray(wxyz, float)),
                                                  np.asarray(position, float))
