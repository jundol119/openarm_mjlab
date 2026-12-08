"""Peg in hole: grasp the rod with both arms and insert it into the wall.

Leader-Follower CLIK carries the rod; a force/torque sensor at each wrist
(between link6 and the gripper base) shows the contact wrenches.
"""

import argparse
import signal
from collections import deque

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from leader_follower_demo import (
    PLOT_WINDOW,
    LiveFigure,
    CONTROLS,
    DEFAULT_RELATIVE_POSE,
    LIFT_HEIGHT,
    approach_motion,
    gripper,
    insertion_scene,
    leader_follower_position,
    run,
    shifted,
    grasp_pose,
    pregrasp_pose,
)
from plot_process import PlotWindow

SIDES = ("left", "right")
INSERTION_DEPTH = 0.06  # m pushed through the wall, along world -y
INSERTION_TIME = 4.0  # s; slow, so contact forces stay small


def tool_body(side):
    return f"openarm_{side}_ee_base_link"


def add_ft_sensors(spec):
    """Put a 6-axis F/T sensor at the origin of each gripper base body."""
    for side in SIDES:
        site = spec.body(tool_body(side)).add_site(name=f"{side}_ft_site")
        for kind, sensor in (
            ("force", mujoco.mjtSensor.mjSENS_FORCE),
            ("torque", mujoco.mjtSensor.mjSENS_TORQUE),
        ):
            spec.add_sensor(
                name=f"{side}_ft_{kind}",
                type=sensor,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                objname=site.name,
            )
    return spec


def peg_in_hole_scene(cfg):
    """The rod and wall scene with wrist F/T sensors on the robot."""
    insertion_scene(cfg)
    robot = cfg.scene.entities["robot"]
    build = robot.spec_fn
    robot.spec_fn = lambda: add_ft_sensors(build())


class WristWrench:
    """External wrench on each gripper from its wrist F/T sensor.

    MuJoCo's force and torque sensors give the wrench the arm (link6) applies
    to the gripper subtree, about the sensor site and in its frame. Removing
    the gripper's own weight (static compensation, accelerations neglected)
    leaves the wrench the environment applies to the gripper, which is shown
    in world coordinates about the sensor site.
    """

    def __init__(self, model):
        self.model = model
        self.parts = []
        for side in SIDES:
            body = model.body(f"robot/{tool_body(side)}").id
            self.parts.append(
                (
                    model.site(f"robot/{side}_ft_site").id,
                    model.sensor(f"robot/{side}_ft_force"),
                    model.sensor(f"robot/{side}_ft_torque"),
                    body,
                    model.body_subtreemass[body],
                )
            )

    def __call__(self, data):
        """(2, 6) array of [fx fy fz tx ty tz] for left and right, N and Nm."""
        gravity = self.model.opt.gravity
        wrenches = []
        for site, force, torque, body, mass in self.parts:
            rotation = data.site_xmat[site].reshape(3, 3)
            arm_force = rotation @ data.sensordata[force.adr[0] : force.adr[0] + 3]
            arm_torque = rotation @ data.sensordata[torque.adr[0] : torque.adr[0] + 3]
            lever = data.subtree_com[body] - data.site_xpos[site]
            weight = mass * gravity
            # Statics of the gripper: arm + weight + external = 0.
            wrenches.append(
                np.concatenate(
                    (-arm_force - weight, -arm_torque - np.cross(lever, weight))
                )
            )
        return np.array(wrenches)


class WrenchView:
    """Window of WrenchMonitor, built in its plot process."""

    def __init__(self):
        self.fig, axes = plt.subplots(
            2, 2, sharex=True, figsize=(10, 6), layout="constrained"
        )
        self.fig.canvas.manager.set_window_title("OpenArm wrist force/torque")
        self.fig.suptitle(
            "External wrench on each gripper, world axes, gravity removed"
        )
        self.lines = []
        for col, side in enumerate(SIDES):
            for row, (quantity, unit) in enumerate((("Force", "N"), ("Torque", "Nm"))):
                axis = axes[row, col]
                for label, color in zip("xyz", ("red", "green", "blue")):
                    (line,) = axis.plot([], [], color=color, label=label)
                    self.lines.append((line, col, 3 * row + "xyz".index(label)))
                axis.set_title(f"{side.capitalize()} arm {quantity.lower()}")
                axis.set_ylabel(f"{quantity} [{unit}]")
                axis.grid(alpha=0.3)
                axis.legend(loc="upper right", ncol=3)
        for axis in axes[-1]:
            axis.set_xlabel("Time from now [s]")
        self.live = LiveFigure(self.fig, axes.flat)

    def draw(self, data):
        times, values = data
        for line, side, index in self.lines:
            line.set_data(times, values[:, side, index])
        self.live.refresh()


class WrenchMonitor:
    """Record both wrist wrenches; plot the last PLOT_WINDOW s unless headless."""

    PERIOD = 0.01  # s between samples

    def __init__(self, model, headless):
        self.wrench = WristWrench(model)
        length = int(PLOT_WINDOW / self.PERIOD) + 1
        self.times, self.samples = deque(maxlen=length), deque(maxlen=length)
        self.window = None if headless else PlotWindow(WrenchView)

    def close(self):
        if self.window is not None:
            self.window.close()

    def record(self, time, data):
        if not self.times or time >= self.times[-1] + self.PERIOD:
            self.times.append(time)
            self.samples.append(self.wrench(data))

    def update(self):
        if self.window is None or not self.samples:
            return
        times = np.array(self.times) - self.times[-1]
        self.window.send((times, np.array(self.samples)))


def peg_in_hole_sequence(leader):
    """Pick the rod off its cradles and push it through the hole in the wall."""
    grasp = grasp_pose(leader)
    # Lifting by LIFT_HEIGHT puts the rod axis on the hole axis, with the rod
    # end 0.02 m in front of the wall.
    aligned = grasp_pose(leader, dz=LIFT_HEIGHT)
    inserted = shifted(aligned, dy=-INSERTION_DEPTH)
    return [
        *approach_motion(),  # each arm behind its grasp point
        leader_follower_position(2.0, grasp),  # slide the open fingers over it
        gripper(opened=False),
        leader_follower_position(2.5, aligned),  # pre-insertion pose
        leader_follower_position(INSERTION_TIME, inserted),  # insertion
        gripper(opened=True),
        leader_follower_position(
            1.5, shifted(pregrasp_pose(leader), dy=-INSERTION_DEPTH, dz=LIFT_HEIGHT)
        ),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leader", choices=SIDES, default="left")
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
    args = parser.parse_args()
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        run(
            args.leader,
            peg_in_hole_sequence(args.leader),
            relative_pose=DEFAULT_RELATIVE_POSE,
            headless=args.headless,
            stop_requested=lambda: stopping,
            scene=peg_in_hole_scene,
            monitors=(WrenchMonitor,),
            follower_control=args.follower,
            leader_control=args.leader_control,
        )
    finally:
        signal.signal(signal.SIGINT, previous_handler)


if __name__ == "__main__":
    main()
