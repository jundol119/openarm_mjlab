"""Teleoperate the Leader EE from the keyboard while the Follower keeps its pose.

While a key is held the Leader moves at a constant velocity, reached through
acceleration limits; when it is released the Leader stops.

--plot chooses the windows: relative (Follower pose in the Leader EE frame)
and ft (both wrist force/torque sensors); both by default, none with --plot.

The viewer opens on the left half of the screen, without its side panels
and showing contact points, with the plots stacked on the right half.

Keys are read from X with pynput (press and release events), whichever window
has focus; run it from a terminal, which hides and discards the typed keys.
"""

import argparse
import signal
import sys
import termios

import mujoco
import numpy as np
from pynput import keyboard

from control_demo import Pose, pose_error, pose_from_euler, rotate, site_pose
from leader_follower_demo import (
    CONTROLS,
    DEFAULT_RELATIVE_POSE,
    MotionSequence,
    approach_motion,
    grasp_pose,
    leader_follower_position,
    run,
    set_grippers,
)
from peg_in_hole_demo import WrenchMonitor, peg_in_hole_scene

PLOTS = ("relative", "ft")
# Jog velocity while a key is held, and the acceleration that ramps to it.
LINEAR_SPEED = 0.05  # m/s
ANGULAR_SPEED = np.deg2rad(10)  # rad/s
LINEAR_ACCELERATION = 0.15  # m/s^2
ANGULAR_ACCELERATION = np.deg2rad(22.5)  # rad/s^2
SPAWN_SETTLE = 1.0  # s the grippers get to close on the rod at the start
# Max distance of each position-controlled arm's setpoint from its measured
# pose. Beyond it the jog stops unless it moves back toward the arm, so the
# setpoint cannot run away while an arm is blocked or at a joint limit.
LEASH = (0.015, np.deg2rad(5))
# key: (axis, sign); axes 0-2 translate along world x, y, z and axes 3-5 rotate
# about world x, y, z through the Leader EE.
KEYS = {
    "w": (0, 1), "s": (0, -1),
    "a": (1, 1), "d": (1, -1),
    "r": (2, 1), "f": (2, -1),
    "u": (3, 1), "o": (3, -1),
    "i": (4, 1), "k": (4, -1),
    "j": (5, 1), "l": (5, -1),
}  # fmt: skip
HELP = """\
Keyboard teleop; hold keys to move:
  w/s  +x/-x     a/d  +y/-y     r/f  +z/-z      (world axes)
  u/o  roll      i/k  pitch     j/l  yaw        (about world axes)
  g  open/close grippers     Ctrl-C  quit (in this terminal)"""


def leash_distance(target, actual):
    """Pose distance in units of the leash, summing position and rotation."""
    position, rotation = (np.linalg.norm(e) for e in pose_error(target, actual))
    return position / LEASH[0] + rotation / LEASH[1]


class VelocityJog:
    """Leader setpoint integrated from a commanded twist.

    The twist approaches the command at no more than the linear and angular
    acceleration limits, and the pose integrates the twist (world-frame
    angular velocity about the EE).
    """

    def __init__(self, pose):
        self.reset(pose)

    def reset(self, pose):
        """Stop at pose."""
        self.pose = pose
        self.twist = np.zeros(6)

    def step(self, command, dt):
        for part, limit in (
            (slice(0, 3), LINEAR_ACCELERATION),
            (slice(3, 6), ANGULAR_ACCELERATION),
        ):
            change = command[part] - self.twist[part]
            norm = np.linalg.norm(change)
            if norm > limit * dt:
                change *= limit * dt / norm
            self.twist[part] += change
        self.pose = Pose(
            self.pose.position + self.twist[:3] * dt,
            rotate(self.pose.rotation, self.twist[3:] * dt),
        )
        return self.pose, self.twist


def solve_ik(model, data, arm, target, iterations=300):
    """Set the arm's joints to reach target by damped least squares IK."""
    jacobian = np.zeros((6, model.nv))
    for _ in range(iterations):
        mujoco.mj_forward(model, data)
        error = np.concatenate(pose_error(target, site_pose(data, arm.site)))
        if np.linalg.norm(error) < 1e-7:
            return
        mujoco.mj_jacSite(model, data, *jacobian.reshape(2, 3, model.nv), arm.site)
        j = jacobian[:, arm.dof]
        step = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), error)
        data.qpos[arm.qadr] = np.clip(data.qpos[arm.qadr] + step, *arm.limits.T)


def spawn_grasping(controller, data):
    """Start with both grippers closed on the rod at their grasp poses.

    The joint angles come from IK through the approach motion's waypoints,
    so each arm lands on the same branch the approach would reach. The
    fingers start fully open, then the arms hold still while the grippers
    close for SPAWN_SETTLE s, before the viewer opens.
    """
    model = controller.model
    for side, arm in zip(controller.sides, controller.arms):
        waypoints = [getattr(stage, side).target for stage in approach_motion()]
        for pose in (*waypoints, grasp_pose(side)):
            solve_ik(model, data, arm, pose_from_euler(pose))
        arm.reference = data.qpos[arm.qadr].copy()
        finger = model.joint(f"robot/openarm_{side}_finger_joint1")
        sign = 1 if side == "left" else -1  # + opens the left fingers
        data.qpos[model.jnt_qposadr[finger.id] + np.arange(2)] = sign * np.pi / 4
    data.qvel[:] = 0
    set_grippers(data, opened=False)
    for _ in range(round(SPAWN_SETTLE / model.opt.timestep)):
        mujoco.mj_forward(model, data)
        for arm in controller.arms:
            hold = np.zeros(len(arm.act))
            data.ctrl[arm.act] = arm.position_control(data, arm.reference, hold)[0]
        mujoco.mj_step(model, data)


class KeyboardTeleop:
    """Spawn both arms gripping the rod, then jog the Leader."""

    def __init__(self, controller, data, keys, relative_pose):
        self.controller = controller
        self.keys = keys
        spawn_grasping(controller, data)
        leader = controller.sides[0]
        # Link the arms at the grasp, aligning T_LF if it differs.
        moves = [leader_follower_position(0.5, grasp_pose(leader))]
        self.alignment = MotionSequence(controller, moves, relative_pose)
        self.jog = None
        self.grippers_open = False
        self.status = None

    def command(self):
        """Sum of the twists of the held keys."""
        twist = np.zeros(6)
        for key in self.keys.held & KEYS.keys():
            axis, sign = KEYS[key]
            twist[axis] += sign * (LINEAR_SPEED if axis < 3 else ANGULAR_SPEED)
        return twist

    def beyond_leash(self, data, previous, pose):
        """The position-controlled arm pose takes beyond the leash, if any.

        Only position-controlled arms are checked: they track with zero error
        unless blocked. An impedance arm deviates by F/K under contact by
        design, so its deviation is a contact force, not a lag.
        """
        relative = self.controller.relative
        for side, control, actual in zip(
            ("Leader", "Follower"),
            self.controller.controls,
            self.controller.measured_poses(data),
        ):
            if control != "position":
                continue
            old, new = (
                leash_distance(p if side == "Leader" else p.compose(relative), actual)
                for p in (previous, pose)
            )
            if new > 1 and new > old:
                return side
        return None

    def step(self, data, dt):
        if self.jog is None:
            linked, aligned = self.alignment.step(data, dt)
            if aligned:
                pose, _ = self.alignment.trajectory(np.inf)
                self.jog = VelocityJog(pose)
                print(HELP, flush=True)
            return linked, False
        for _ in range(self.keys.take_toggles()):
            self.grippers_open = not self.grippers_open
            set_grippers(data, self.grippers_open)
        previous = self.jog.pose
        pose, twist = self.jog.step(self.command(), dt)
        status = "".join(sorted(self.keys.held & KEYS.keys())) or "stop"
        blocked = self.beyond_leash(data, previous, pose)
        if blocked is not None:
            self.jog.reset(previous)
            pose, twist = self.jog.pose, self.jog.twist
            status = f"{blocked} limit"
        if status != self.status:
            self.status = status
            x, y, z = pose.position
            sys.stdout.write(
                f"\r{status:>15} | setpoint x {x:+.3f} y {y:+.3f} z {z:+.3f} m "
            )
            sys.stdout.flush()
        self.controller.step(data, pose, twist, dt)
        return True, False


class Keyboard:
    """Keys held down, from X press and release events.

    The typed keys also reach the terminal: echo is turned off and they are
    discarded on exit, so they do not end up in the shell.
    """

    def __enter__(self):
        self.held = set()
        self.toggles = 0
        self.terminal = sys.stdin.isatty()
        if self.terminal:
            self.attributes = termios.tcgetattr(sys.stdin)
            quiet = termios.tcgetattr(sys.stdin)
            quiet[3] &= ~termios.ECHO
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, quiet)
        self.listener = keyboard.Listener(
            on_press=self._press, on_release=self._release
        )
        self.listener.start()
        print("Spawning both grippers on the rod ...", flush=True)
        return self

    def __exit__(self, *_):
        self.listener.stop()
        if self.terminal:
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.attributes)
        print()

    @staticmethod
    def _name(key):
        char = getattr(key, "char", None)
        return char.lower() if char else None

    def _press(self, key):
        name = self._name(key)
        if name == "g" and name not in self.held:  # not on auto-repeat
            self.toggles += 1
        if name:
            self.held.add(name)

    def _release(self, key):
        self.held.discard(self._name(key))

    def take_toggles(self):
        toggles, self.toggles = self.toggles, 0
        return toggles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leader", choices=("left", "right"), default="left")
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
        "--relative-pose",
        type=float,
        nargs=6,
        metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
        default=DEFAULT_RELATIVE_POSE,
        help="Follower pose in Leader EE coordinates, in meters and degrees",
    )
    parser.add_argument(
        "--plot",
        nargs="*",
        choices=PLOTS,
        default=PLOTS,
        help="plot windows to show (default: all; none if given no names)",
    )
    args = parser.parse_args()
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        with Keyboard() as keys:
            run(
                args.leader,
                relative_pose=args.relative_pose,
                stop_requested=lambda: stopping,
                driver=lambda controller, data: KeyboardTeleop(
                    controller, data, keys, args.relative_pose
                ),
                scene=peg_in_hole_scene,  # adds the wrist F/T sensors
                monitors=(WrenchMonitor,) if "ft" in args.plot else (),
                relative_plot="relative" in args.plot,
                follower_control=args.follower,
                leader_control=args.leader_control,
                show_ui=False,
                contact_points=True,
                tile=True,  # viewer left, F/T top right, relative pose bottom right
            )
    finally:
        signal.signal(signal.SIGINT, previous_handler)


if __name__ == "__main__":
    main()
