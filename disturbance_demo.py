"""Disturbance test of the left arm alone (the right arm only holds its pose).

force: a virtual force along world z acts on the left gripper while the arm
    holds a fixed Cartesian target.
displacement: the left arm's Cartesian target moves straight down past the
    table top, so the table blocks the motion the reference asks for.

The left arm runs Cartesian impedance (Arm.impedance) or position CLIK
(Arm.clik + joint servo), chosen with --control. One window shows its wrist
F/T (gravity removed, world axes), EE position reference (dashed) and state
(solid), and joint torques.
"""

import argparse
import signal
import time
from contextlib import ExitStack, nullcontext

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np

from control_demo import (
    Arm,
    Pose,
    cartesian_position,
    close_viewer,
    interpolate_pose,
    make_scene,
    pose_from_euler,
    site_pose,
)
from leader_follower_demo import (
    CONTROLS,
    TABLE_TOP,
    pregrasp_pose,
    set_grippers,
    shifted,
)
from peg_in_hole_demo import WristWrench, add_ft_sensors, tool_body
from plot_process import PlotWindow

SIDE = "left"
TESTS = ("force", "displacement")
# Fingers along +x, closing vertically, about 23 mm above the table.
START_POSE = shifted(pregrasp_pose(SIDE), dz=-0.05)
BACK_OFF_POSE = (0.20, 0.30, 0.51, 0, -90, -90)  # clears the home pose first
SETUP_MOTIONS = (
    cartesian_position(1.5, BACK_OFF_POSE),
    cartesian_position(2.5, START_POSE),
)
SETUP_TIME = 4.5  # s: both motions, then 0.5 s of rest
SETTLE = 1.0  # s of rest before and after each disturbance
FORCE_TIME = 3.0  # s the virtual force acts
MOVE_TIME = 2.0  # s to press down and to come back up
PRESS_TIME = 2.0  # s held pressed


def disturbance_scene(cfg):
    """Robot and table only, with the wrist F/T sensors."""
    entities = cfg.scene.entities
    del entities["bar"]
    cfg.scene.sensors = ()  # the task's contact sensors name the bar geoms
    robot = entities["robot"]
    build = robot.spec_fn
    robot.spec_fn = lambda: add_ft_sensors(build())


def lowest_point(model, data, body):
    """Lowest world z of the collision meshes of body and its descendants."""
    lowest = np.inf
    for geom in range(model.ngeom):
        parent = model.geom_bodyid[geom]
        while parent not in (0, body):
            parent = model.body_parentid[parent]
        if (
            parent != body
            or not model.geom_contype[geom] | model.geom_conaffinity[geom]
        ):
            continue
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError("lowest_point handles mesh collision geoms only")
        mesh = model.geom_dataid[geom]
        first = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[first : first + model.mesh_vertnum[mesh]]
        z = vertices @ data.geom_xmat[geom].reshape(3, 3)[2] + data.geom_xpos[geom][2]
        lowest = min(lowest, z.min())
    return lowest


class DisturbanceTest:
    """Move the left arm to START_POSE, then run the test timeline on it."""

    def __init__(self, model, data, test, control, force, depth):
        self.model, self.test, self.control = model, test, control
        self.force, self.depth = force, depth
        self.left = Arm(model, data, SIDE, SETUP_MOTIONS)
        self.right = Arm(model, data, "right", ())  # holds its initial joints
        self.body = model.body(f"robot/{tool_body(SIDE)}").id
        self.wrench = WristWrench(model)
        self.hold = pose_from_euler(START_POSE)
        self.test_start = None
        self.duration = 2 * SETTLE + (
            FORCE_TIME if test == "force" else 2 * MOVE_TIME + PRESS_TIME
        )
        self.times, self.samples = [], []

    def step(self, data, dt):
        """Write this step's controls; return True when the test is over."""
        self.right.command(self.model, data)
        if data.time < SETUP_TIME:
            self.left.command(self.model, data)
            return False
        if self.test_start is None:
            self.begin(data)
        elapsed = data.time - self.test_start
        target, twist, applied = self.command(elapsed)
        data.xfrc_applied[self.body, :3] = applied
        self.sample(data, elapsed, target.position, applied)
        left = self.left
        if self.control == "impedance":
            data.ctrl[left.act] = left.impedance(
                self.model, data, target, twist, self.posture
            )[0]
            left.reference = data.qpos[left.qadr].copy()
        else:
            left.reference, rate, _ = left.clik(self.model, data, target, twist, dt)
            data.ctrl[left.act] = left.position_control(data, left.reference, rate)[0]
        return elapsed >= self.duration

    def begin(self, data):
        self.test_start = data.time
        self.posture = data.qpos[self.left.qadr].copy()
        gap = lowest_point(self.model, data, self.body) - TABLE_TOP
        self.pressed = Pose(
            self.hold.position - (0, 0, gap + self.depth), self.hold.rotation
        )
        detail = (
            f"force {self.force:+.1f} N along z"
            if self.test == "force"
            else f"target goes {1000 * self.depth:.1f} mm below table contact"
        )
        print(
            f"Test {self.test}, {self.control}: gripper {1000 * gap:.1f} mm "
            f"above the table, {detail}"
        )

    def command(self, elapsed):
        """Left EE target, its twist and the force on the gripper at elapsed."""
        still, none = np.zeros(6), np.zeros(3)
        t = elapsed - SETTLE
        if self.test == "force":
            on = 0 <= t < FORCE_TIME
            return self.hold, still, np.array((0, 0, self.force if on else 0.0))
        if t < 0:
            return self.hold, still, none
        if t < MOVE_TIME:
            pose, twist = interpolate_pose(
                self.hold, self.pressed, t / MOVE_TIME, MOVE_TIME
            )
            return pose, twist, none
        t -= MOVE_TIME + PRESS_TIME
        if t < 0:
            return self.pressed, still, none
        pose, twist = interpolate_pose(
            self.pressed, self.hold, min(t / MOVE_TIME, 1.0), MOVE_TIME
        )
        return pose, twist, none

    def sample(self, data, elapsed, reference, applied):
        if self.times and elapsed < self.times[-1] + 0.005:
            return
        state = site_pose(data, self.left.site).position
        self.times.append(elapsed)
        self.samples.append(
            np.concatenate(
                (
                    self.wrench(data)[0],  # left
                    1000 * reference,
                    1000 * state,
                    data.actuator_force[self.left.act],
                    applied,
                )
            )
        )


class DisturbanceView:
    """Window of DisturbancePlot, built in its plot process."""

    def __init__(self, control, test):
        fig, axes = plt.subplots(
            3, 2, sharex=True, figsize=(12, 8), layout="constrained"
        )
        fig.canvas.manager.set_window_title("OpenArm left arm disturbance test")
        fig.suptitle(f"Left arm, {control} control | {test} disturbance")
        self.fig, self.axes, self.lines = fig, axes, []
        rgb = ("red", "green", "blue")

        def plot(axis, column, label, color, style="-"):
            (line,) = axis.plot([], [], style, color=color, label=label)
            self.lines.append((line, column))

        for i, (name, color) in enumerate(zip("xyz", rgb)):
            plot(axes[0, 0], i, f"F{name}", color)
            plot(axes[1, 0], 3 + i, f"T{name}", color)
            plot(axes[i, 1], 6 + i, "ref", "black", "--")
            plot(axes[i, 1], 9 + i, "state", color)
            axes[i, 1].set_ylabel(f"EE {name} [mm]")
        if test == "force":
            plot(axes[0, 0], 21, "applied Fz", "black", "--")
        for j in range(7):
            plot(axes[2, 0], 12 + j, f"j{j + 1}", plt.cm.tab10(j))
        axes[0, 0].set_ylabel("Wrist force [N]")
        axes[1, 0].set_ylabel("Wrist torque [Nm]")
        axes[2, 0].set_ylabel("Joint torque [Nm]")
        for axis in axes.flat:
            axis.grid(alpha=0.3)
            axis.legend(loc="upper right", ncol=4, fontsize="small")
        for axis in axes[-1]:
            axis.set_xlabel("Test time [s]")

    def draw(self, data):
        times, values = data
        for line, column in self.lines:
            line.set_data(times, values[:, column])
        for axis in self.axes.flat:
            axis.relim()
            axis.autoscale_view()
        self.fig.canvas.draw_idle()


class DisturbancePlot:
    """Left arm wrist F/T, EE position reference and state, joint torques."""

    def __init__(self, test):
        self.test = test
        self.window = PlotWindow(DisturbanceView, test.control, test.test)

    def update(self):
        if not self.test.samples:
            return
        times, values = np.array(self.test.times), np.array(self.test.samples)
        self.window.send((times, values))


def run(test_name, control, force, depth, headless=False, stop_requested=None):
    """Run one test; the viewer stays open after it ends until closed."""
    cfg, model, data = make_scene(disturbance_scene)
    set_grippers(data, opened=False)  # closed fingers keep the gripper compact
    test = DisturbanceTest(model, data, test_name, control, force, depth)
    plot = None
    with ExitStack() as windows:
        viewer = None
        if not headless:
            plot = DisturbancePlot(test)
            viewer = mujoco.viewer.launch_passive(model, data)
            windows.callback(close_viewer, viewer)
            viewer.cam.lookat[:] = model.stat.center
            viewer.cam.distance = cfg.viewer.distance
            viewer.cam.azimuth = cfg.viewer.azimuth
            viewer.cam.elevation = cfg.viewer.elevation
        wall_start, next_draw, dt = time.monotonic(), 0.0, model.opt.timestep
        finished = False
        while (viewer is None or viewer.is_running()) and not (
            stop_requested is not None and stop_requested()
        ):
            with viewer.lock() if viewer else nullcontext():
                mujoco.mj_forward(model, data)
                finished = test.step(data, dt) or finished
                if headless and finished:
                    break
                mujoco.mj_step(model, data)
            if viewer is not None and data.time >= next_draw:
                viewer.sync()
                if not finished:
                    plot.update()
                next_draw = data.time + 0.05
                time.sleep(max(0, wall_start + data.time - time.monotonic()))
    return test, plot


def report(test):
    """Print the change from the undisturbed state, held and peak."""
    times, values = np.array(test.times), np.array(test.samples)
    if test.test == "force":
        held = (times > SETTLE + 0.5) & (times < SETTLE + FORCE_TIME)
    else:
        held = (times > SETTLE + MOVE_TIME + 0.5) & (
            times < SETTLE + MOVE_TIME + PRESS_TIME
        )
    values = values - values[times < SETTLE].mean(axis=0)  # undisturbed offset
    rows = (
        ("|dF| wrist [N]", values[:, 0:3]),
        ("|state - ref| [mm]", values[:, 9:12] - values[:, 6:9]),
        ("|d tau| joints [Nm]", values[:, 12:19]),
    )
    print(f"{'change from rest':22}{'held':>8}{'peak':>8}")
    for name, series in rows:
        norm = np.linalg.norm(series, axis=1)
        print(f"{name:22}{norm[held].mean():8.2f}{norm.max():8.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", choices=TESTS, default="force")
    parser.add_argument("--control", choices=CONTROLS, default="impedance")
    parser.add_argument(
        "--force", type=float, default=10.0, help="virtual force along world z, N"
    )
    parser.add_argument(
        "--depth",
        type=float,
        default=0.01,
        help="how far the target goes below table contact, m",
    )
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.depth <= 0:
        parser.error("--depth must be positive")
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        test, plot = run(
            args.test,
            args.control,
            args.force,
            args.depth,
            args.headless,
            lambda: stopping,
        )
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    if test.samples:
        report(test)
    if plot is not None and plot.window.is_open():
        plot.update()
        plot.window.wait()  # keep the plot open after the viewer closes


if __name__ == "__main__":
    main()
