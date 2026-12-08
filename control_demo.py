"""Run an editable OpenArm v2 motion sequence and compare references with state."""

import argparse
import signal
import time
from collections import deque
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np
from mjlab.scene import Scene

from plot_process import PlotWindow

from openarm_mjlab.tasks.bimanual_lift.bimanual_lift_env_cfg import (
    openarm_bimanual_lift_env_cfg,
)

PLOT_TYPES = ("joint", "cartesian", "orientation", "torque")
DEFAULT_PLOTS = ("cartesian",)
CLIK_GAIN = 6.0  # 1/s; the servo is inside this loop, unstable above about 15
MAX_JOINT_SPEED = 1.0  # rad/s, joint reference velocity bound
MAX_REFERENCE_LAG = 0.1  # rad, anti-windup bound on |q_ref - q_measured|
# Cartesian impedance: stiffness K and damping D on (x, y, z, rx, ry, rz), and
# a joint-space posture spring acting only in the null space of the task.
IMPEDANCE_STIFFNESS = np.array((5000.0, 5000.0, 5000.0, 100.0, 100.0, 100.0))
IMPEDANCE_DAMPING = np.array((150.0, 150.0, 150.0, 1.4, 1.4, 1.4))
POSTURE_STIFFNESS = 2.0  # Nm/rad
POSTURE_DAMPING = 0.5  # Nm s/rad


@dataclass(frozen=True)
class Motion:
    mode: str
    duration: float
    target: np.ndarray

    def __post_init__(self):
        if not np.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("Motion duration must be positive and finite")
        size = 7 if self.mode == "joint" else 6
        if self.target.shape != (size,) or not np.isfinite(self.target).all():
            raise ValueError(f"{self.mode} motion requires {size} finite target values")


def joint_position(duration, target_joints):
    """Move to seven absolute joint angles J1 to J7 in radians."""
    return Motion("joint", duration, np.asarray(target_joints, dtype=float).copy())


def cartesian_position(duration, target_pose):
    """Move to a world pose (x, y, z, roll, pitch, yaw) in meters and degrees.

    Euler angles use fixed XYZ axes, equivalent to Rz(yaw) @ Ry(pitch) @ Rx(roll).
    """
    return Motion("cartesian", duration, np.asarray(target_pose, dtype=float).copy())


def demo_sequence(side, home_joints, home_xyz):
    """Edit this list to change the motion and duration for each arm."""
    sign = 1 if side == "left" else -1
    # BimanualLift's home pose points each tool toward its end of the bar.
    home_rpy1 = (0, -90, -90 * sign)
    home_rpy2 = (0, -75, -90 * sign)
    return [
        # joint_position(2.0, home_joints + (0.08 * sign, 0, 0, 0.08, 0, 0, 0)),
        # joint_position(2.0, home_joints),
        cartesian_position(5, (*(home_xyz + (-0.0, 0.0, 0.3)), *home_rpy1)),
        cartesian_position(5, (*home_xyz, *home_rpy1)),
        cartesian_position(5, (*home_xyz, *home_rpy2)),
    ]


def rotation_error(target, current):
    """Return the shortest world-frame rotation vector from current to target."""
    inverse = np.array([current[0], *(-current[1:])])
    delta = np.empty(4)
    mujoco.mju_mulQuat(delta, target, inverse)
    if delta[0] < 0:
        delta *= -1
    error = np.empty(3)
    mujoco.mju_quat2Vel(error, delta, 1.0)
    return error


@dataclass(frozen=True)
class Pose:
    position: np.ndarray
    rotation: np.ndarray

    def relative_to(self, frame):
        inverse_rotation = frame.rotation.T
        return Pose(
            inverse_rotation @ (self.position - frame.position),
            inverse_rotation @ self.rotation,
        )

    def compose(self, other):
        return Pose(
            self.position + self.rotation @ other.position,
            self.rotation @ other.rotation,
        )


def site_pose(data, site):
    return Pose(data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy())


def quaternion(matrix):
    result = np.empty(4)
    mujoco.mju_mat2Quat(result, np.ascontiguousarray(matrix).reshape(9))
    return result


def rotation_matrix(q):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, q)
    return result.reshape(3, 3)


def rotate(rotation, rotation_vector):
    """Apply a world-frame rotation vector to a rotation matrix."""
    angle = np.linalg.norm(rotation_vector)
    if angle < 1e-12:
        return rotation
    delta, result = np.empty(4), np.empty(4)
    mujoco.mju_axisAngle2Quat(delta, rotation_vector / angle, angle)
    mujoco.mju_mulQuat(result, delta, quaternion(rotation))
    return rotation_matrix(result)


def pose_error(target, actual):
    return (
        target.position - actual.position,
        rotation_error(quaternion(target.rotation), quaternion(actual.rotation)),
    )


def pose_from_euler(values):
    q = np.empty(4)
    mujoco.mju_euler2Quat(q, np.deg2rad(values[3:]), "XYZ")
    return Pose(np.array(values[:3], dtype=float), rotation_matrix(q))


def minimum_jerk(fraction, duration=1.0):
    """Quintic rest-to-rest profile s = 10 r^3 - 15 r^4 + 6 r^5 and its rate.

    Velocity and acceleration are zero at both ends, so segments join smoothly.
    """
    ratio = np.clip(fraction, 0.0, 1.0)
    progress = ratio**3 * (10 - 15 * ratio + 6 * ratio**2)
    rate = 30 * ratio**2 * (1 - ratio) ** 2 / duration
    return progress, rate


def interpolate_pose(start, end, fraction, duration=1.0):
    """Minimum-jerk SE(3) interpolation, returning the pose and its world twist."""
    progress, rate = minimum_jerk(fraction, duration)
    translation, rotation = pose_error(end, start)
    pose = Pose(
        start.position + progress * translation,
        rotate(start.rotation, progress * rotation),
    )
    return pose, rate * np.concatenate((translation, rotation))


def euler_xyz_degrees(matrix):
    """Convert a rotation matrix to fixed-axis XYZ roll, pitch, yaw."""
    rotation = matrix.reshape(3, 3)
    cosine_pitch = np.hypot(rotation[0, 0], rotation[1, 0])
    pitch = np.arctan2(-rotation[2, 0], cosine_pitch)
    if cosine_pitch < 1e-7:
        # At gimbal lock, use yaw = 0 and put the coupled angle in roll.
        roll = np.arctan2(-rotation[1, 2], rotation[1, 1])
        yaw = 0.0
    else:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    return np.rad2deg((roll, pitch, yaw))


def bounded_joint_velocity(jacobian, twist, lower, upper):
    """Redistribute the requested twist when a joint hits a velocity bound."""
    free = np.ones(jacobian.shape[1], dtype=bool)
    velocity = np.zeros(jacobian.shape[1])
    remaining = np.array(twist, dtype=float)
    damping = 0.015**2 * np.eye(jacobian.shape[0])
    while free.any():
        active_jacobian = jacobian[:, free]
        candidate = active_jacobian.T @ np.linalg.solve(
            active_jacobian @ active_jacobian.T + damping, remaining
        )
        limited = np.clip(candidate, lower[free], upper[free])
        violations = np.abs(candidate - limited)
        if not violations.any():
            velocity[free] = candidate
            break
        worst = np.argmax(violations)
        joint = np.flatnonzero(free)[worst]
        velocity[joint] = limited[worst]
        remaining -= jacobian[:, joint] * velocity[joint]
        free[joint] = False
    return velocity


class Arm:
    """Seven-axis control and motion sequence state for one arm."""

    def __init__(self, model, data, side, motions):
        self.act = [
            model.actuator(f"robot/openarm_{side}_joint{i}").id for i in range(1, 8)
        ]
        joints = model.actuator_trnid[self.act, 0]
        self.qadr = model.jnt_qposadr[joints]
        self.dof = model.jnt_dofadr[joints]
        self.limits = model.jnt_range[joints]
        self.site = model.site(f"robot/{side}_ee_control_point").id
        self.kp = model.actuator_gainprm[self.act, 0]
        self.kd = -model.actuator_biasprm[self.act, 2]
        self.ctrl_range = np.where(
            model.actuator_ctrllimited[self.act, None],
            model.actuator_ctrlrange[self.act],
            (-np.inf, np.inf),
        )
        self.reference = data.qpos[self.qadr].copy()
        self.cartesian_reference = None
        self.tip_jacobian = np.zeros((6, model.nv))
        self.motions = motions
        self.ends = np.cumsum([motion.duration for motion in motions])
        self.motion_index = -1
        for motion in motions:
            if motion.mode == "joint" and np.any(
                (motion.target < self.limits[:, 0])
                | (motion.target > self.limits[:, 1])
            ):
                raise ValueError(f"{side} arm joint target is outside its joint limits")

    def clik(self, model, data, target, twist, dt):
        """Closed-loop IK step: q_dot = J^+ (V_d + K e) with measured EE feedback.

        Returns the next joint reference, its rate and the 6x7 Jacobian. The
        reference stays within MAX_REFERENCE_LAG of the measured joints, so it
        cannot wind up while the arm is blocked.
        """
        mujoco.mj_jacSite(
            model, data, *self.tip_jacobian.reshape(2, 3, model.nv), self.site
        )
        jacobian = self.tip_jacobian[:, self.dof].copy()
        error = np.concatenate(pose_error(target, site_pose(data, self.site)))
        lower, upper = np.clip(
            (self.limits.T - self.reference) / dt, -MAX_JOINT_SPEED, MAX_JOINT_SPEED
        )
        rate = bounded_joint_velocity(jacobian, twist + CLIK_GAIN * error, lower, upper)
        measured = data.qpos[self.qadr]
        reference = np.clip(
            self.reference + rate * dt,
            np.maximum(self.limits[:, 0], measured - MAX_REFERENCE_LAG),
            np.minimum(self.limits[:, 1], measured + MAX_REFERENCE_LAG),
        )
        return reference, (reference - self.reference) / dt, jacobian

    def impedance(self, model, data, target, twist, posture):
        """Torque-based Cartesian impedance; returns the servo inputs and torque.

        tau = J^T (K e + D (V_d - J q_dot)) + h(q, q_dot) + N tau_0, with h the
        gravity, Coriolis and joint damping torques of the model, tau_0 = -K_0 (q - posture) - D_0 q_dot and
        N = I - J^T Jbar^T the dynamically consistent null-space projector,
        Jbar = M^-1 J^T Lambda and Lambda = (J M^-1 J^T)^-1.
        """
        mujoco.mj_jacSite(
            model, data, *self.tip_jacobian.reshape(2, 3, model.nv), self.site
        )
        jacobian = self.tip_jacobian[:, self.dof]
        q, q_dot = data.qpos[self.qadr], data.qvel[self.dof]
        error = np.concatenate(pose_error(target, site_pose(data, self.site)))
        wrench = IMPEDANCE_STIFFNESS * error + IMPEDANCE_DAMPING * (
            twist - jacobian @ q_dot
        )
        inertia = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, data, inertia)
        inertia = inertia[np.ix_(self.dof, self.dof)]
        inverse_jt = np.linalg.solve(inertia, jacobian.T)
        task_inertia = np.linalg.pinv(jacobian @ inverse_jt)
        projector = np.eye(len(self.dof)) - jacobian.T @ (inverse_jt @ task_inertia).T
        posture_torque = -POSTURE_STIFFNESS * (q - posture) - POSTURE_DAMPING * q_dot
        # qfrc_passive is the model's joint damping, -b q_dot.
        dynamics = data.qfrc_bias[self.dof] - data.qfrc_passive[self.dof]
        torque = jacobian.T @ wrench + dynamics + projector @ posture_torque
        # The position servo applies kp (ctrl - q) - kd q_dot: invert it.
        ctrl = q + (torque + self.kd * q_dot) / self.kp
        return np.clip(ctrl, *self.ctrl_range.T), torque

    def cartesian_target(self, model, data, motion, ratio, start_motion):
        if start_motion:
            if self.cartesian_reference is None:
                start = site_pose(data, self.site)
            else:
                xyz, quat = self.cartesian_reference
                start = Pose(xyz, rotation_matrix(quat))
            self.segment = (start, pose_from_euler(motion.target))
        pose, twist = interpolate_pose(*self.segment, ratio, motion.duration)
        reference, velocity, _ = self.clik(model, data, pose, twist, model.opt.timestep)
        return reference, velocity, (pose.position, quaternion(pose.rotation))

    def command(self, model, data, *, elapsed=None):
        elapsed = data.time if elapsed is None else elapsed
        cartesian = None
        velocity = np.zeros_like(self.reference)
        if self.motions:
            index = min(
                np.searchsorted(self.ends, elapsed, side="right"),
                len(self.motions) - 1,
            )
            motion = self.motions[index]
            start = self.ends[index - 1] if index > 0 else 0.0
            ratio = np.clip((elapsed - start) / motion.duration, 0.0, 1.0)
            progress, rate = minimum_jerk(ratio, motion.duration)
            start_motion = self.motion_index != index
            if start_motion:
                self.start_joints = self.reference.copy()
                self.motion_index = index
                ratio = progress = rate = 0.0
            if motion.mode == "joint":
                delta = motion.target - self.start_joints
                self.reference = self.start_joints + progress * delta
                velocity = rate * delta
            else:
                self.reference, velocity, cartesian = self.cartesian_target(
                    model, data, motion, ratio, start_motion
                )
        self.cartesian_reference = cartesian
        ctrl, torque = self.position_control(data, self.reference, velocity)
        data.ctrl[self.act] = ctrl
        return self.reference, cartesian, torque

    def position_control(self, data, target, velocity):
        """Compute actuator inputs for a joint target without writing to MuJoCo."""
        # The XML position servo uses unit gear and computes kp*(ctrl-q)-kd*qvel.
        ctrl = target + (self.kd * velocity + data.qfrc_bias[self.dof]) / self.kp
        torque = self.kp * (ctrl - data.qpos[self.qadr]) - self.kd * data.qvel[self.dof]
        return np.clip(ctrl, *self.ctrl_range.T), torque


class TrackingView:
    """Window of TrackingPlot, built in its plot process."""

    def __init__(self, side, plot_types):
        self.fig, self.axes = plt.subplots(
            1,
            len(plot_types),
            sharex=True,
            squeeze=False,
            figsize=(max(6, 10 * len(plot_types) / 3), 8),
            layout="constrained",
        )
        self.axes = self.axes[0]
        self.fig.canvas.manager.set_window_title(f"OpenArm {side} tracking")
        self.fig.suptitle(f"OpenArm {side} arm | dashed reference, solid state")
        self.groups = []
        joint_colors = (
            "#9467bd",
            "#bc6c25",
            "#17becf",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#202020",
        )
        joint_labels = [f"J{i}" for i in range(1, 8)]
        styles = {
            "joint": ("Joint position [rad]", joint_labels, joint_colors),
            "cartesian": (
                "Cartesian position [m]",
                ("X", "Y", "Z"),
                ("red", "green", "blue"),
            ),
            "orientation": (
                "Cartesian orientation from home [deg]",
                ("Roll", "Pitch", "Yaw"),
                ("red", "green", "blue"),
            ),
            "torque": ("Joint torque [Nm]", joint_labels, joint_colors),
        }
        for ax, kind in zip(self.axes, plot_types):
            self.add_group(ax, *styles[kind])
            ax.grid(alpha=0.25)
            ax.legend(
                loc="upper right", ncol=3 if kind in ("cartesian", "orientation") else 4
            )
            ax.set_xlabel("Simulation time [s]")

    def add_group(self, axis, ylabel, labels, colors):
        axis.set_ylabel(ylabel)
        pairs = []
        for label, color in zip(labels, colors):
            (reference,) = axis.plot([], [], "--", color=color, label=label)
            (state,) = axis.plot([], [], "-", color=color)
            pairs.append((reference, state))
        self.groups.append(pairs)

    def draw(self, data):
        times, groups = data
        for axis, pairs, values in zip(self.axes, self.groups, groups):
            for dimension, (reference, state) in enumerate(pairs):
                reference.set_data(times, values[:, 0, dimension])
                state.set_data(times, values[:, 1, dimension])
            axis.relim()
            axis.autoscale_view()
        self.fig.canvas.draw_idle()


class TrackingPlot:
    """Record the selected feedback signals for one arm, shown unless headless."""

    def __init__(self, side, plot_types, home_orientation, show=True):
        self.plot_types = plot_types
        self.world_to_home_rotation = home_orientation.reshape(3, 3).T.copy()
        # Keep the last 30 seconds at the 100 Hz logging rate during the hold.
        self.times = deque(maxlen=3000)
        self.samples = deque(maxlen=3000)
        self.window = PlotWindow(TrackingView, side, plot_types) if show else None

    def close(self):
        if self.window is not None:
            self.window.close()

    def record(self, data, arm, references):
        qref, pose_ref, torque = references
        tip = data.site(arm.site)
        xyz_ref = np.full(3, np.nan) if pose_ref is None else pose_ref[0]
        sample = {
            "joint": (qref, data.qpos[arm.qadr]),
            "cartesian": (xyz_ref, tip.xpos.copy()),
            "torque": (torque, data.qfrc_actuator[arm.dof]),
        }
        if "orientation" in self.plot_types:
            # Express the rotation from home in world axes. The absolute
            # BimanualLift home orientation is already at Euler gimbal lock.
            home_inverse = self.world_to_home_rotation
            angles_ref = np.full(3, np.nan)
            if pose_ref is not None:
                matrix_ref = np.empty(9)
                mujoco.mju_quat2Mat(matrix_ref, pose_ref[1])
                angles_ref = euler_xyz_degrees(matrix_ref.reshape(3, 3) @ home_inverse)
            angles_state = euler_xyz_degrees(tip.xmat.reshape(3, 3) @ home_inverse)
            sample["orientation"] = (angles_ref, angles_state)
        self.times.append(data.time)
        self.samples.append(tuple(sample[kind] for kind in self.plot_types))

    def update(self):
        if self.window is None or not self.samples:
            return
        groups = [
            np.array([sample[index] for sample in self.samples])
            for index in range(len(self.plot_types))
        ]
        self.window.send((np.array(self.times), groups))


def close_viewer(viewer):
    """Wait for the passive viewer's render thread to release its GL context."""
    try:
        viewer.close()
        deadline = time.monotonic() + 2.0
        # is_running() becomes false as soon as close is requested.
        while time.monotonic() < deadline and viewer.m is not None:
            time.sleep(0.01)
    except mujoco.UnexpectedError:
        # The viewer can also finish destroying its native state on its own.
        pass


def make_scene(customize=None):
    """Compile the BimanualLift scene and reset it to its deterministic keyframe.

    customize(cfg) may edit the scene config, e.g. swap its objects, first.
    """
    cfg = openarm_bimanual_lift_env_cfg(play=True)
    if customize is not None:
        customize(cfg)
    model = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(model)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
    mujoco.mj_forward(model, data)
    return cfg, model, data


def run(
    side,
    sequences=None,
    *,
    headless=False,
    plot_types=DEFAULT_PLOTS,
    stop_requested=None,
):
    """Run the selected arms with optional custom sequences keyed by arm name."""
    sides = ("left", "right") if side == "dual" else (side,)
    cfg, model, data = make_scene()
    sequences = (
        {
            arm: demo_sequence(
                arm,
                np.array(
                    [
                        data.joint(f"robot/openarm_{arm}_joint{i}").qpos[0]
                        for i in range(1, 8)
                    ]
                ),
                data.site(f"robot/{arm}_ee_control_point").xpos,
            )
            for arm in sides
        }
        if sequences is None
        else sequences
    )
    motions = {arm: tuple(sequences[arm]) for arm in sides}
    if any(not sequence for sequence in motions.values()):
        raise ValueError("Each selected arm needs at least one motion")

    arms = {
        arm: Arm(model, data, arm, motions.get(arm, ())) for arm in ("left", "right")
    }
    plot_types = tuple(dict.fromkeys(plot_types))
    duration = max(arms[arm].ends[-1] for arm in sides)

    with ExitStack() as windows:
        plots = {}
        for arm in sides:
            plot = TrackingPlot(
                arm, plot_types, data.site(arms[arm].site).xmat, show=not headless
            )
            plots[arm] = plot
            windows.callback(plot.close)
        viewer = None
        if not headless:
            viewer = mujoco.viewer.launch_passive(model, data)
            windows.callback(close_viewer, viewer)
            viewer.cam.lookat[:] = model.stat.center
            viewer.cam.distance = cfg.viewer.distance
            viewer.cam.elevation = cfg.viewer.elevation
            viewer.cam.azimuth = cfg.viewer.azimuth
        next_sample = next_draw = 0.0
        start = time.monotonic()
        while (viewer is None or viewer.is_running()) and not (
            stop_requested is not None and stop_requested()
        ):
            with viewer.lock() if viewer else nullcontext():
                mujoco.mj_forward(model, data)
                t = data.time
                done = headless and t + 1e-9 >= duration
                refs = {name: arm.command(model, data) for name, arm in arms.items()}
                if done or t + 1e-9 >= next_sample:
                    mujoco.mj_forward(model, data)
                    for name, plot in plots.items():
                        plot.record(data, arms[name], refs[name])
                    next_sample = t + 0.01
                if not done:
                    mujoco.mj_step(model, data)
            if done:
                break
            if viewer and t + 1e-9 >= next_draw:
                viewer.sync()
                for plot in plots.values():
                    plot.update()
                next_draw = t + 0.05
                time.sleep(max(0, start + data.time - time.monotonic()))
        if headless:
            for plot in plots.values():
                plot.update()
    return plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=("left", "right", "dual"))
    parser.add_argument(
        "--plot",
        nargs="+",
        choices=PLOT_TYPES,
        default=DEFAULT_PLOTS,
        help="subplots to show (default: cartesian)",
    )
    args = parser.parse_args()
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        run(args.side, plot_types=args.plot, stop_requested=lambda: stopping)
    finally:
        signal.signal(signal.SIGINT, previous_handler)


if __name__ == "__main__":
    main()
