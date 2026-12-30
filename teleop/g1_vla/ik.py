"""Hand-pose IK for the driven arm joints (mink).  Every other DOF is frozen exactly."""
import mink
import mujoco
import numpy as np

from robot import ACTIVE_SIDES, ARM_COLLISION_BODIES, ARM_JOINTS, ARM_ROOT, ELBOW_BODY, HAND_BODY, ORIENTATION_COST

POSITION_COST = 1.0
# ORIENTATION_COST comes from robot.py. A 5 DOF arm cannot hold an arbitrary orientation while moving:
# at 0.1 orientation pulled the hand 4.7 cm off a 10 cm circle; at 0.01 position error was 0.08 cm max
# (ik_demo, 2026-11-26). The 7 DOF G1 arm uses 1.0.
POSTURE_COST = 1e-2         # keeps the elbow near the zero pose in the null space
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


def collision_pairs(model, sides):
    arm = {s: collision_geoms(model, ARM_COLLISION_BODIES[s]) for s in sides}
    arm_ids = {model.body(f"{s}_{ARM_ROOT}").id for s in sides}   # an arm not driven counts as body
    in_arm = lambda b: b in arm_ids or (b and in_arm(model.body_parentid[b]))
    # Loose objects (free joint) are there to be grasped, not avoided.
    loose = lambda b: any(model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                          for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]))
    body = collision_geoms(model, [model.body(b).name for b in range(model.nbody) if not in_arm(b) and not loose(b)])
    pairs = [(arm[s], body) for s in sides]
    if len(sides) == 2:
        pairs.append((arm["left"], arm["right"]))
    return pairs


class ArmIK:
    def __init__(self, model, sides=ACTIVE_SIDES, q=None):
        """q: start configuration (default qpos0); the posture task holds it."""
        self.model = model
        self.sides = sides
        self.config = mink.Configuration(model, None if q is None else q.copy())
        self.hand = {
            s: mink.FrameTask(HAND_BODY[s], "body", position_cost=POSITION_COST,
                              orientation_cost=ORIENTATION_COST, lm_damping=LM_DAMPING)
            for s in sides
        }
        self.elbow = {s: mink.FrameTask(ELBOW_BODY[s], "body", position_cost=ELBOW_COST,
                                        orientation_cost=0.0, lm_damping=LM_DAMPING)
                      for s in sides}
        self.posture = mink.PostureTask(model, cost=POSTURE_COST)
        self.posture.set_target_from_configuration(self.config)

        driven = [model.joint(j).id for s in sides for j in ARM_JOINTS[s]]
        self.driven_dofs = [int(model.jnt_dofadr[j]) for j in driven]
        frozen = [i for i in range(model.nv) if i not in self.driven_dofs]
        self.freeze = mink.DofFreezingTask(model, dof_indices=frozen)
        self.limits = [
            mink.ConfigurationLimit(model),
            mink.VelocityLimit(model, {model.joint(j).name: MAX_JOINT_SPEED for j in driven}),
            mink.CollisionAvoidanceLimit(model, collision_pairs(model, sides),
                                         minimum_distance_from_collisions=MIN_GAP,
                                         collision_detection_distance=DETECT_GAP),
        ]

    def hand_pose(self, side):
        return self.config.get_transform_frame_to_world(HAND_BODY[side], "body")

    def forearm_length(self, side):
        return float(np.linalg.norm(self.hand_pose(side).translation()
                                    - self.config.get_transform_frame_to_world(ELBOW_BODY[side], "body").translation()))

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
