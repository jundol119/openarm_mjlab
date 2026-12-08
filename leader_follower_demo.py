"""Track a rigid relative end-effector pose with master-slave CLIK."""

import argparse
import signal
import time
from collections import deque
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from itertools import groupby

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np
from mjlab.entity import EntityCfg

from control_demo import (  # joint_position is re-exported for demo_sequence
    Arm,
    Motion,
    Pose,
    cartesian_position,
    close_viewer,
    euler_xyz_degrees,
    interpolate_pose,
    joint_position,  # noqa: F401
    make_scene,
    pose_error,
    pose_from_euler,
    rotation_matrix,
    site_pose,
)
from plot_process import PlotWindow
from window_layout import tile_windows

# Front grasp of a long cylindrical rod along world y on two cradles: the
# fingers point along +x and close vertically across the rod.
# The open fingers reach 0.083 m below the rod axis, so the rod sits high.
ROD_CENTER = np.array((0.40, 0.0, 0.52))
ROD_LENGTH = 0.80  # m; long enough to reach a wall beyond the right elbow
ROD_RADIUS = 0.020  # m; 30 mm diameter cylinder
GRASP_Y = 0.16  # m; grasp points at y = +-GRASP_Y
# m from the EE control point to the rod axis. 0.164 puts the rod at the pad
# centres (fingertip pinch); 0.13 seats it deeper, on the inner finger links
# (power grasp; the palm is reached near 0.125).
GRIP_DEPTH = 0.13
# With the EE near x = 0.24 these poses reach y = 0.06 to 0.26 per arm and
# z = 0.45 to 0.65.
PREGRASP_DISTANCE = 0.114  # m back along -x, fingertips clear of the rod
LIFT_HEIGHT = 0.06  # m the rod is raised off the cradles
GRIPPER_EFFORT = 7.0  # Nm of the 7 Nm limit; joint1 effort control, + opens left
# The Follower sits 2 * GRASP_Y along the Leader EE x axis, yawed 180 deg:
# the same for either Leader because the two grasps are mirrored.
DEFAULT_RELATIVE_POSE = (2 * GRASP_Y, 0.0, 0.0, 0.0, 0.0, 180.0)
# Wall on the -y side with a round hole on the rod axis, LIFT_HEIGHT up.
HOLE_CENTER = ROD_CENTER + (0.0, 0.0, LIFT_HEIGHT)
HOLE_RADIUS = 0.021  # m; 1 mm radial clearance around the rod
# 45 deg chamfers on both rod ends and on the hole entry face.
ROD_CHAMFER = 0.001  # m
HOLE_CHAMFER = 0.001  # m
# The right elbow and the start pose reach y = -0.38, so the wall stands outside.
WALL_Y = -0.43  # m; centre plane, inner face 0.02 m beyond the rod end
WALL_HALF = (0.10, 0.01, 0.13)  # m; half extents in x, y (thickness) and z
TABLE_TOP = 0.40  # m


def rod_spec(sides=24):
    """Free cylindrical rod along y, mass 0.2 kg, grip friction as the old bar ends.

    Each end is chamfered: the cylinder stops ROD_CHAMFER short and a convex
    frustum mesh narrows from ROD_RADIUS to ROD_RADIUS - ROD_CHAMFER.
    """
    spec = mujoco.MjSpec()
    spec.modelname = "rod"
    body = spec.worldbody.add_body(name="rod")
    body.add_freejoint(name="rod_free")
    half = ROD_LENGTH / 2
    contact = dict(
        friction=(2.5, 0.1, 0.01),
        priority=2,  # above the priority-1 fingers, so this friction applies
        condim=4,  # torsional friction resists twisting out of the pinch
        solref=(0.005, 1.0),
        rgba=(0.85, 0.45, 0.15, 1.0),
    )
    body.add_geom(
        name="rod_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        fromto=(0.0, -(half - ROD_CHAMFER), 0.0, 0.0, half - ROD_CHAMFER, 0.0),
        size=(ROD_RADIUS, 0.0, 0.0),
        **contact,
    )
    angles = 2 * np.pi * np.arange(sides) / sides
    ring = np.column_stack((np.cos(angles), np.zeros(sides), np.sin(angles)))
    for end, sign in (("near", -1), ("far", 1)):
        base = ring * ROD_RADIUS + (0, sign * (half - ROD_CHAMFER), 0)
        tip = ring * (ROD_RADIUS - ROD_CHAMFER) + (0, sign * half, 0)
        spec.add_mesh(
            name=f"rod_chamfer_{end}", uservert=np.vstack((base, tip)).ravel().tolist()
        )
        body.add_geom(
            name=f"rod_chamfer_{end}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"rod_chamfer_{end}",
            **contact,
        )
    # The long-axis inertia of a thin rod is tiny (2e-5 kg m^2) and makes
    # stiff finger contacts unstable; pad it as the original bar did.
    body.mass = 0.2
    body.fullinertia = [1.07e-2, 1.0e-3, 1.07e-2, 0.0, 0.0, 0.0]
    body.explicitinertial = True
    return spec


def fixture_spec(segments=24):
    """Static cradles under the rod and the wall with the round insertion hole.

    MuJoCo collides convex shapes only, so the hole is a ring of boxes whose
    inner faces form a regular polygon with inradius HOLE_RADIUS.
    """
    spec = mujoco.MjSpec()
    spec.modelname = "fixture"
    body = spec.worldbody.add_body(name="fixture")
    grey = (0.6, 0.6, 0.65, 1.0)
    blue = (0.45, 0.55, 0.7, 1.0)

    def box(name, center, half, rgba, quat=(1.0, 0.0, 0.0, 0.0)):
        body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=half,
            pos=center,
            quat=quat,
            rgba=rgba,
        )

    # Each cradle is two blocks with a gap; the rod rests on their inner edges.
    gap = 0.008  # m, half gap
    top = ROD_CENTER[2] - np.sqrt(ROD_RADIUS**2 - gap**2)
    block = (0.012, 0.015, (top - TABLE_TOP) / 2)
    for side, y in (("left", 0.06), ("right", -0.06)):
        for end, sign in (("near", -1), ("far", 1)):
            x = ROD_CENTER[0] + sign * (gap + block[0])
            box(f"cradle_{side}_{end}", (x, y, TABLE_TOP + block[2]), block, grey)

    # Wall plate around a square opening, filled by the ring down to the hole.
    x0, _, z0 = HOLE_CENTER
    wx, wy, wz = WALL_HALF
    opening = HOLE_RADIUS + 0.015
    bottom, wall_top = TABLE_TOP, TABLE_TOP + 2 * wz
    xmin, xmax = x0 - wx, x0 + wx
    frame = {
        "wall_below": ((xmin, xmax), (bottom, z0 - opening)),
        "wall_above": ((xmin, xmax), (z0 + opening, wall_top)),
        "wall_near": ((xmin, x0 - opening), (z0 - opening, z0 + opening)),
        "wall_far": ((x0 + opening, xmax), (z0 - opening, z0 + opening)),
    }
    for name, ((xa, xb), (za, zb)) in frame.items():
        center = ((xa + xb) / 2, WALL_Y, (za + zb) / 2)
        box(name, center, ((xb - xa) / 2, wy, (zb - za) / 2), blue)
    # Radial depth reaches the opening's corners; neighbours overlap outside.
    # The ring stops HOLE_CHAMFER short of the entry face (+y, toward the
    # rod); there a second ring starts at HOLE_RADIUS + HOLE_CHAMFER and a
    # ring of boxes tilted 45 deg forms the conical chamfer between them.
    c = HOLE_CHAMFER
    face = WALL_Y + wy
    depth = (opening * np.sqrt(2) - HOLE_RADIUS) / 2 + 0.002
    outer = HOLE_RADIUS + 2 * depth
    thickness = 0.008  # m, of the tilted chamfer boxes
    tilt = (np.cos(-np.pi / 8), 0.0, 0.0, np.sin(-np.pi / 8))  # -45 deg about z
    for k in range(segments):
        angle = 2 * np.pi * k / segments  # in the x-z plane, about world y
        radial = np.array((np.cos(angle), 0.0, np.sin(angle)))
        # Box x is radial and z tangential: rotate by -angle about world y.
        quat = np.array((np.cos(-angle / 2), 0.0, np.sin(-angle / 2), 0.0))

        def place(radius, y):
            return HOLE_CENTER + radius * radial + (0.0, y - HOLE_CENTER[1], 0.0)

        def tangent(radius):
            return radius * np.tan(np.pi / segments)

        bore = (WALL_Y - wy + face - c) / 2
        box(
            f"hole_{k:02d}",
            place(HOLE_RADIUS + depth, bore),
            (depth, (face - c - (WALL_Y - wy)) / 2, tangent(outer)),
            blue,
            quat,
        )
        rim = (outer - HOLE_RADIUS - c) / 2
        box(
            f"hole_rim_{k:02d}",
            place(HOLE_RADIUS + c + rim, face - c / 2),
            (rim, c / 2, tangent(outer)),
            blue,
            quat,
        )
        # Inner face on the line from (R + c, face) to (R, face - c) in the
        # radial-axial plane; the box lies behind it, away from the axis.
        middle = np.array((HOLE_RADIUS + c / 2, face - c / 2))
        center = middle + thickness / 2 * np.array((1, -1)) / np.sqrt(2)
        tilted = np.zeros(4)
        mujoco.mju_mulQuat(tilted, quat, np.array(tilt))
        box(
            f"hole_chamfer_{k:02d}",
            place(*center),
            (thickness / 2, c / np.sqrt(2), tangent(HOLE_RADIUS + c + thickness)),
            blue,
            tilted,
        )
    return spec


def insertion_scene(cfg):
    """Replace the BimanualLift bar with the rod, its cradles and the wall."""
    entities = cfg.scene.entities
    del entities["bar"]
    entities["rod"] = EntityCfg(
        spec_fn=rod_spec, init_state=EntityCfg.InitialStateCfg(pos=tuple(ROD_CENTER))
    )
    entities["fixture"] = EntityCfg(spec_fn=fixture_spec)
    cfg.scene.sensors = ()  # the task's contact sensors name the bar geoms


@dataclass(frozen=True)
class IndependentMotion:
    left: Motion | None
    right: Motion | None


def independent_motion(*, left=None, right=None):
    """Run ordinary joint_position or cartesian_position commands in parallel."""
    if left is None and right is None:
        raise ValueError("Specify a motion for at least one arm")
    if any(
        motion is not None and not isinstance(motion, Motion)
        for motion in (left, right)
    ):
        raise ValueError(
            "Each arm needs a joint_position or cartesian_position command"
        )
    return IndependentMotion(left, right)


@dataclass(frozen=True)
class GripperMotion:
    opened: bool
    duration: float


def gripper(opened, duration=1.0):
    """Open or close both grippers, then hold the arms still for duration s."""
    return GripperMotion(opened, duration)


def leader_follower_position(duration, target_pose):
    """Move the Leader to a world pose (x, y, z, roll, pitch, yaw) in m and deg.

    The Follower keeps the run's relative pose to the Leader EE throughout.
    """
    return cartesian_position(duration, target_pose)


CONTROLS = ("impedance", "position")


class LeaderFollower:
    """Master-slave control with measured end-effector feedback for both arms.

    The Follower tracks T_F^d = T_L @ T_LF, T_L the measured Leader pose, with
    the matching twist w_F = w_L + R_L w_LF and
    v_F = v_L + w_L x (p_F^d - p_L) + R_L v_LF. Each arm runs either
    "position": Arm.clik, q_dot = J^+ (V_d + K e) with damped least squares,
    joint speed and position limits and anti-windup, into the joint servo; or
    "impedance": Arm.impedance, a Cartesian spring-damper on the same target.
    The Leader twist fed to the Follower is J q_dot_ref for position control
    and the measured J q_dot for impedance, matching the pose it is paired with.
    """

    def __init__(
        self,
        model,
        data,
        leader,
        follower_control="impedance",
        leader_control="position",
    ):
        self.model = model
        if leader not in ("left", "right"):
            raise ValueError("Leader must be left or right")
        for control in (leader_control, follower_control):
            if control not in CONTROLS:
                raise ValueError(f"Arm control must be one of {CONTROLS}")
        follower = "right" if leader == "left" else "left"
        self.sides = (leader, follower)
        self.arms = [Arm(model, data, side, ()) for side in self.sides]
        self.controls = (leader_control, follower_control)
        self.relative = None  # set when a linked stage begins
        self.postures = [None, None]  # null-space postures, set on linking
        self.references = (None, None)  # EE target poses of the last step
        self.actuators = np.array([arm.act for arm in self.arms])

    @property
    def positions(self):
        """Joint references of the Leader and the Follower."""
        return np.array([arm.reference for arm in self.arms])

    @positions.setter
    def positions(self, values):
        for arm, value in zip(self.arms, values):
            arm.reference = np.array(value, dtype=float)

    def measured_poses(self, data):
        """Measured EE poses; data must be current from mj_forward."""
        return tuple(site_pose(data, arm.site) for arm in self.arms)

    def unlink(self):
        """Forget the relative pose and postures before independent motion."""
        self.relative = None
        self.postures = [None, None]

    def drive(self, index, data, target, twist, dt):
        """Servo inputs of one arm and its EE twist (reference or measured)."""
        arm = self.arms[index]
        if self.controls[index] == "impedance":
            if self.postures[index] is None:
                self.postures[index] = data.qpos[arm.qadr].copy()
            ctrl, _ = arm.impedance(
                self.model, data, target, twist, self.postures[index]
            )
            # Keep the joint reference on the arm for the next unlinked stage.
            arm.reference = data.qpos[arm.qadr].copy()
            jacobian = arm.tip_jacobian[:, arm.dof]  # filled by impedance
            return ctrl, jacobian @ data.qvel[arm.dof]
        q, rate, jacobian = arm.clik(self.model, data, target, twist, dt)
        arm.reference = q
        return arm.position_control(data, q, rate)[0], jacobian @ rate

    def step(
        self, data, leader_target, leader_twist, dt, relative=None, relative_twist=None
    ):
        """relative_twist is the rate of T_LF in Leader coordinates."""
        if relative is not None:
            self.relative = relative
        if relative_twist is None:
            relative_twist = np.zeros(6)
        leader = site_pose(data, self.arms[0].site)
        leader_ctrl, leader_velocity = self.drive(
            0, data, leader_target, leader_twist, dt
        )
        follower_target = leader.compose(self.relative)
        linear, angular = np.split(leader_velocity, 2)
        relative_linear, relative_angular = (
            leader.rotation @ relative_twist.reshape(2, 3).T
        ).T
        follower_twist = np.concatenate(
            (
                linear
                + np.cross(angular, follower_target.position - leader.position)
                + relative_linear,
                angular + relative_angular,
            )
        )
        follower_ctrl, _ = self.drive(1, data, follower_target, follower_twist, dt)
        self.references = (leader_target, follower_target)
        # Both commands take effect in the same physics step.
        data.ctrl[self.actuators] = [leader_ctrl, follower_ctrl]

    def error(self, data):
        leader, follower = self.measured_poses(data)
        trans, rot = pose_error(self.relative, follower.relative_to(leader))
        return np.linalg.norm(trans), np.linalg.norm(rot)


class LeaderTrajectory:
    """Interpolate absolute world targets using a smooth SE(3) trajectory."""

    def __init__(self, start, motions):
        if not motions:
            raise ValueError("Leader trajectory needs at least one motion")
        self.ends = np.cumsum([motion.duration for motion in motions])
        if any(motion.mode != "cartesian" for motion in motions):
            raise ValueError("Leader trajectory requires Cartesian pose targets")
        self.poses = [start, *(pose_from_euler(motion.target) for motion in motions)]
        self.durations = [motion.duration for motion in motions]

    def __call__(self, elapsed):
        index = min(
            np.searchsorted(self.ends, elapsed, side="right"), len(self.ends) - 1
        )
        start_time = self.ends[index - 1] if index else 0.0
        return interpolate_pose(
            self.poses[index],
            self.poses[index + 1],
            (elapsed - start_time) / self.durations[index],
            self.durations[index],
        )


def grasp_pose(side, dx=0.0, dz=0.0):
    """World pose (x, y, z, roll, pitch, yaw) of a front grasp on the rod.

    The fingers point along world +x (EE -z) and close vertically (EE y along
    world +z for the left arm; the right is turned 180 deg about the approach
    axis, a mirror image). dx and dz offset the EE from the grasp.
    """
    sign = 1 if side == "left" else -1
    position = ROD_CENTER + (dx - GRIP_DEPTH, sign * GRASP_Y, dz)
    columns = ((0, -sign, 0), (0, 0, sign), (-1, 0, 0))  # EE x, y, z in world
    return (*position, *euler_xyz_degrees(np.column_stack(columns).astype(float)))


def pregrasp_pose(side):
    return grasp_pose(side, dx=-PREGRASP_DISTANCE)


def approach_motion():
    """Move both arms independently from home to their pregrasp poses.

    The BimanualLift home pose holds each EE at (0.30, +-0.30, 0.51) with the
    fingers pointing inward and opening along x, toward the rod, so the arms
    first back off along -x and only then turn the fingers to +x.
    """

    def back_off(side):
        sign = 1 if side == "left" else -1
        return cartesian_position(1.5, (0.20, 0.30 * sign, 0.51, 0, -90, -90 * sign))

    def pregrasp(side):
        return cartesian_position(2.5, pregrasp_pose(side))

    return [
        independent_motion(left=back_off("left"), right=back_off("right")),
        independent_motion(left=pregrasp("left"), right=pregrasp("right")),
    ]


def set_grippers(data, opened):
    """Command constant finger efforts: open, or squeeze closed."""
    effort = GRIPPER_EFFORT if opened else -GRIPPER_EFFORT
    data.actuator("robot/openarm_left_finger_joint1").ctrl[0] = effort
    data.actuator("robot/openarm_right_finger_joint1").ctrl[0] = -effort


def shifted(pose, dx=0.0, dy=0.0, dz=0.0):
    """Offset the position of a (x, y, z, roll, pitch, yaw) pose."""
    return (pose[0] + dx, pose[1] + dy, pose[2] + dz, *pose[3:])


def demo_sequence(leader):
    """Grasp the rod, carry it up and sideways, put it back and let go.

    Edit these commands to define the motion; mind the limits noted above.
    peg_in_hole_demo.py inserts the rod into the wall instead.
    """
    grasp = grasp_pose(leader)
    lifted = grasp_pose(leader, dz=LIFT_HEIGHT)
    return [
        *approach_motion(),
        leader_follower_position(2.0, grasp),  # slide the open fingers over it
        gripper(opened=False),
        leader_follower_position(2.0, lifted),
        leader_follower_position(2.0, shifted(lifted, dy=0.04)),
        leader_follower_position(2.0, lifted),
        leader_follower_position(2.0, grasp),  # back onto the cradles
        gripper(opened=True),
        leader_follower_position(1.5, pregrasp_pose(leader)),  # back off in -x
    ]


class MotionSequence:
    """Switch between independent arm commands and fixed-relative-pose segments."""

    def __init__(self, controller, motions, relative_pose):
        self.controller = controller
        if not motions:
            raise ValueError("The sequence needs at least one motion")
        if any(
            not isinstance(m, (IndependentMotion, GripperMotion))
            and m.mode != "cartesian"
            for m in motions
        ):
            raise ValueError("Wrap per-arm joint commands in independent_motion")
        # Consecutive Leader-Follower motions share one continuous trajectory.
        self.stages = []
        for linked, queue in groupby(motions, key=lambda m: isinstance(m, Motion)):
            self.stages.extend([tuple(queue)] if linked else queue)
        values = np.asarray(relative_pose, dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("Relative pose requires six finite values")
        self.preset = pose_from_euler(values)
        self.index = 0
        self.started = False
        self.advance = False

    def begin(self, data):
        self.start_time = data.time
        stage = self.stages[self.index]
        controller = self.controller
        self.gripper = isinstance(stage, GripperMotion)
        if self.gripper:
            # Hold the last Leader target, still linked if the arms were.
            set_grippers(data, stage.opened)
            self.linked = controller.relative is not None
            self.duration = stage.duration
            return
        self.linked = not isinstance(stage, IndependentMotion)
        if not self.linked:
            controller.unlink()
            self.independent_arms = []
            for side, previous in zip(controller.sides, controller.positions):
                motion = getattr(stage, side)
                arm = Arm(
                    controller.model, data, side, () if motion is None else (motion,)
                )
                arm.reference = previous.copy()
                self.independent_arms.append(arm)
            self.duration = max(
                m.duration for m in (stage.left, stage.right) if m is not None
            )
            return
        self.start, follower = controller.measured_poses(data)
        self.initial_relative = follower.relative_to(self.start)
        self.trajectory = LeaderTrajectory(self.start, stage)
        offset, rotation = pose_error(self.preset, self.initial_relative)
        aligned = controller.relative is self.preset or (
            np.linalg.norm(offset) < 1e-4 and np.linalg.norm(rotation) < 1e-3
        )
        self.alignment = 0.0 if aligned else 3.0
        self.alignment_pending = bool(self.alignment)
        controller.relative = (
            self.initial_relative if self.alignment_pending else self.preset
        )
        self.duration = self.alignment + self.trajectory.ends[-1]

    def step(self, data, period):
        if not self.started or self.advance:
            self.begin(data)
            self.started = True
            self.advance = False
        elapsed = data.time - self.start_time
        controller = self.controller
        if self.gripper:
            if self.linked:
                controller.step(data, self.hold, np.zeros(6), period)
        elif not self.linked:
            commands = [
                arm.command(controller.model, data, elapsed=elapsed)
                for arm in self.independent_arms
            ]
            controller.positions = np.array([q for q, _, _ in commands])
            # Cartesian commands carry their target (position, quaternion).
            controller.references = tuple(
                None if target is None else Pose(target[0], rotation_matrix(target[1]))
                for _, target, _ in commands
            )
        elif self.alignment_pending:
            relative, relative_twist = interpolate_pose(
                self.initial_relative,
                self.preset,
                elapsed / self.alignment,
                self.alignment,
            )
            self.hold = self.start
            controller.step(
                data, self.start, np.zeros(6), period, relative, relative_twist
            )
            if elapsed + 1e-9 >= self.alignment:
                self.alignment_pending = False
                controller.relative = self.preset
        else:
            target, twist = self.trajectory(elapsed - self.alignment)
            self.hold = target
            controller.step(data, target, twist, period)
        final_stage = self.index == len(self.stages) - 1
        if not final_stage and elapsed + 1e-9 >= self.duration:
            self.index += 1
            self.advance = True
        return self.linked, final_stage and elapsed + 1e-9 >= self.duration + 0.5


FRAME_LENGTH = 0.12  # m, axis arrows of the drawn reference frames
FRAME_WIDTH = 0.004  # m


def draw_frames(scene, poses):
    """Draw each pose as x, y, z arrows in red, green, blue into scene."""
    scene.ngeom = 0
    for pose in poses:
        if pose is None:
            continue
        for axis in range(3):
            if scene.ngeom == scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            rgba = np.array((0.0, 0.0, 0.0, 1.0), dtype=np.float32)
            rgba[axis] = 1.0
            mujoco.mjv_initGeom(
                geom,
                mujoco.mjtGeom.mjGEOM_ARROW,
                np.zeros(3),
                np.zeros(3),
                np.zeros(9),
                rgba,
            )
            mujoco.mjv_connector(
                geom,
                mujoco.mjtGeom.mjGEOM_ARROW,
                FRAME_WIDTH,
                pose.position,
                pose.position + FRAME_LENGTH * pose.rotation[:, axis],
            )
            scene.ngeom += 1


PLOT_WINDOW = 10.0  # s of history the live plots show
PLOT_PERIOD = 0.1  # s of wall time between live plot refreshes
PLOT_SAMPLE = 0.05  # s of simulation time between plot samples


class LiveFigure:
    """Scrolling plot of the last PLOT_WINDOW s, redrawn by blitting.

    Time runs from -PLOT_WINDOW to 0 (now), so the x axis never changes. A
    refresh draws only the lines over the cached background; the whole
    figure is redrawn only when a y range has to grow or shrink.
    """

    def __init__(self, fig, axes):
        self.fig, self.axes = fig, list(axes)
        self.background = None
        for axis in self.axes:
            axis.set_xlim(-PLOT_WINDOW, 0.0)
            for line in axis.get_lines():
                line.set_animated(True)
        fig.canvas.mpl_connect("draw_event", self._cache)

    def _cache(self, _event):
        self.background = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self._draw_lines()

    def _draw_lines(self):
        for axis in self.axes:
            for line in axis.get_lines():
                axis.draw_artist(line)

    def _rescale(self, axis):
        values = [line.get_ydata() for line in axis.get_lines()]
        values = np.concatenate([np.asarray(v, dtype=float) for v in values])
        values = values[np.isfinite(values)]
        if not values.size:
            return False
        low, high = values.min(), values.max()
        pad = 0.1 * (high - low) + 0.05
        bottom, top = axis.get_ylim()
        too_small = low < bottom or high > top
        too_large = top - bottom > 3 * (high - low + 2 * pad)
        if too_small or too_large:
            axis.set_ylim(low - pad, high + pad)
        return too_small or too_large

    def refresh(self):
        """Show the lines' current data; call after their set_data."""
        if not plt.fignum_exists(self.fig.number):
            return
        rescaled = [self._rescale(axis) for axis in self.axes]
        if any(rescaled) or self.background is None:
            self.fig.canvas.draw()  # the draw event re-caches and adds lines
        else:
            self.fig.canvas.restore_region(self.background)
            self._draw_lines()
            self.fig.canvas.blit(self.fig.bbox)
        self.fig.canvas.flush_events()


class RelativePoseView:
    """Window of RelativePosePlot, built in its plot process.

    Dashed lines are the commanded T_LF and solid lines the measured one, with
    x, y, z and roll, pitch, yaw in red, green and blue.
    """

    def __init__(self):
        self.fig, self.axes = plt.subplots(
            2, 1, sharex=True, figsize=(8, 7), layout="constrained"
        )
        self.fig.canvas.manager.set_window_title("OpenArm relative pose")
        self.fig.suptitle("Follower in Leader EE frame | dashed reference, solid state")
        self.lines = []
        for axis, ylabel, labels in zip(
            self.axes,
            ("Relative position [mm]", "Relative orientation [deg]"),
            (("X", "Y", "Z"), ("Roll", "Pitch", "Yaw")),
        ):
            for label, color in zip(labels, ("red", "green", "blue")):
                (reference,) = axis.plot([], [], "--", color=color)
                (state,) = axis.plot([], [], "-", color=color, label=label)
                self.lines.append((reference, state))
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.3)
            axis.legend(loc="upper right", ncol=3)
        self.axes[-1].set_xlabel("Time from now [s]")
        self.live = LiveFigure(self.fig, self.axes)

    def draw(self, data):
        times, values = data
        for index, (reference, state) in enumerate(self.lines):
            reference.set_data(times, values[:, 0, index])
            state.set_data(times, values[:, 1, index])
        self.live.refresh()


class RelativePosePlot:
    """Relative pose of the Follower in Leader EE coordinates, in its own window."""

    def __init__(self, center_rpy):
        # Angles are wrapped to +-180 deg around the preset to avoid jumps.
        self.center = np.concatenate((np.zeros(3), center_rpy))
        length = int(PLOT_WINDOW / PLOT_SAMPLE) + 1
        self.times = deque(maxlen=length)
        self.samples = deque(maxlen=length)
        self.window = PlotWindow(RelativePoseView)

    def values(self, pose):
        if pose is None:
            return np.full(6, np.nan)
        angles = euler_xyz_degrees(pose.rotation)
        angles = self.center[3:] + (angles - self.center[3:] + 180) % 360 - 180
        return np.concatenate((1000 * pose.position, angles))

    def record(self, time, reference, state):
        self.times.append(time)
        self.samples.append((self.values(reference), self.values(state)))

    def update(self):
        if not self.samples:
            return
        times = np.array(self.times) - self.times[-1]
        self.window.send((times, np.array(self.samples)))


def run(
    leader,
    motions=None,
    *,
    relative_pose=DEFAULT_RELATIVE_POSE,
    headless=False,
    stop_requested=lambda: False,
    driver=None,
    scene=None,
    monitors=(),
    relative_plot=True,
    follower_control="impedance",
    leader_control="position",
    show_ui=True,
    contact_points=False,
    tile=False,
):
    """Run the shared scene, returning peak measured closure errors in mm and deg.

    driver(controller, data) may build a replacement for the motion sequence:
    any object whose step(data, dt) returns (linked, finished).
    scene(cfg) edits the scene config instead of insertion_scene. Each of
    monitors(model, headless) builds an object with record(time, data), called
    every physics step, update(), called with the plots when not headless, and
    close(), called when the run ends.
    relative_plot=False hides the relative pose window. follower_control and
    leader_control are "impedance" (Cartesian impedance) or "position" (CLIK).
    show_ui=False hides the viewer's side panels, contact_points=True shows
    the contact points, and tile=True puts the viewer on the left half of the
    screen with the plot windows stacked on the right half.
    """
    cfg, model, data = make_scene(scene or insertion_scene)
    monitors = [make(model, headless) for make in monitors]
    set_grippers(data, opened=True)  # replaces the keyframe's finger efforts
    controller = LeaderFollower(model, data, leader, follower_control, leader_control)
    if driver is not None:
        sequence = driver(controller, data)
    else:
        if motions is None:
            motions = demo_sequence(leader)
        sequence = MotionSequence(controller, motions, relative_pose)
    peak = np.zeros(2)
    with ExitStack() as windows:
        for monitor in monitors:
            windows.callback(monitor.close)
        viewer = plot = None
        if not headless:
            if relative_plot:
                plot = RelativePosePlot(np.asarray(relative_pose[3:], dtype=float))
                windows.callback(plot.window.close)
            viewer = mujoco.viewer.launch_passive(
                model, data, show_left_ui=show_ui, show_right_ui=show_ui
            )
            windows.callback(close_viewer, viewer)
            viewer.cam.lookat[:] = model.stat.center
            viewer.cam.distance = cfg.viewer.distance
            viewer.cam.azimuth = cfg.viewer.azimuth
            viewer.cam.elevation = cfg.viewer.elevation
            with viewer.lock():
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = contact_points
            if tile:
                live = [getattr(monitor, "window", None) for monitor in monitors]
                if plot is not None:
                    live.append(plot.window)
                tile_windows([window for window in live if window is not None])
        wall_start = time.monotonic()
        next_sync = next_draw = 0.0
        dt = model.opt.timestep
        while (viewer is None or viewer.is_running()) and not stop_requested():
            with viewer.lock() if viewer else nullcontext():
                mujoco.mj_forward(model, data)
                elapsed = data.time
                for monitor in monitors:
                    monitor.record(elapsed, data)
                linked, finished = sequence.step(data, dt)
                leader_pose, follower_pose = controller.measured_poses(data)
                measured = follower_pose.relative_to(leader_pose)
                reference = controller.relative if linked else None
                if linked:
                    pos_err, rot_err = controller.error(data)
                    peak = np.maximum(peak, (1000 * pos_err, np.rad2deg(rot_err)))
                if headless and finished:
                    break
                mujoco.mj_step(model, data)
            if viewer is not None and elapsed >= next_sync:
                if plot is not None:
                    plot.record(elapsed, reference, measured)
                with viewer.lock():
                    draw_frames(viewer.user_scn, controller.references)
                viewer.sync()
                next_sync = elapsed + PLOT_SAMPLE
                # Plots refresh on wall time, a few times a second, since
                # drawing them is far slower than a physics step.
                if time.monotonic() >= next_draw:
                    for live in (plot, *monitors):
                        if live is not None:
                            live.update()
                    next_draw = time.monotonic() + PLOT_PERIOD
                time.sleep(max(0, wall_start + data.time - time.monotonic()))
    print(f"Peak EE-relative error: {peak[0]:.3f} mm, {peak[1]:.3f} deg")
    return peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leader", choices=("left", "right"), default="left")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--follower",
        choices=CONTROLS,
        default="impedance",
        help="Follower control: Cartesian impedance or position CLIK",
    )
    parser.add_argument(
        "--leader-control",
        choices=CONTROLS,
        default="position",
        help="Leader control: position CLIK or Cartesian impedance",
    )
    parser.add_argument(
        "--target-pose",
        type=float,
        nargs=6,
        metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
        help="absolute world target for one motion, in meters and degrees",
    )
    parser.add_argument(
        "--duration", type=float, default=3.0, help="custom motion duration in seconds"
    )
    parser.add_argument(
        "--relative-pose",
        type=float,
        nargs=6,
        metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
        default=DEFAULT_RELATIVE_POSE,
        help="Follower pose in Leader EE coordinates, in meters and degrees",
    )
    args = parser.parse_args()
    motions = (
        None
        if args.target_pose is None
        else [cartesian_position(args.duration, args.target_pose)]
    )
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        run(
            args.leader,
            motions,
            relative_pose=args.relative_pose,
            headless=args.headless,
            stop_requested=lambda: stopping,
            follower_control=args.follower,
            leader_control=args.leader_control,
        )
    finally:
        signal.signal(signal.SIGINT, previous_handler)


if __name__ == "__main__":
    main()
