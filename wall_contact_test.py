"""Push the grasped rod into the wall beside the hole, Leader right then left.

Both arms run Cartesian impedance. Each run starts as teleop_demo does, both
grippers closed on the rod, then gives the Leader the same rod motion: lift
to the hole height, move WALL_OFFSET_X along x so the rod end misses the
hole, push PUSH_DEPTH past the wall face along -y, hold, and back off.

The wall is on the -y side, so the right arm is the one next to the contact.
The question is whether that arm takes more force as the Leader or as the
Follower. Prints the wrist force/torque magnitudes of both arms during the
hold and saves a plot of both runs.

    uv run python wall_contact_test.py [--output wall_contact_test.png]
"""

import argparse

import matplotlib

matplotlib.use("Agg")  # file output only; runs headless without mjpython
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from leader_follower_demo import (
    DEFAULT_RELATIVE_POSE,
    LIFT_HEIGHT,
    ROD_CENTER,
    ROD_LENGTH,
    WALL_HALF,
    WALL_Y,
    MotionSequence,
    grasp_pose,
    leader_follower_position,
    run,
    shifted,
)
from peg_in_hole_demo import SIDES, WristWrench, peg_in_hole_scene
from teleop_demo import spawn_grasping

WALL_OFFSET_X = 0.06  # m; rod axis 60 mm from the hole axis, on the solid wall
PUSH_DEPTH = 0.008  # m the reference goes past the wall face
# Gap from the rod end to the wall face at the start, along -y.
GAP = (ROD_CENTER[1] - ROD_LENGTH / 2) - (WALL_Y + WALL_HALF[1])
STAGES = ("lift", "offset", "push", "hold", "retract")
DURATIONS = (2.0, 2.0, 3.0, 2.0, 2.0)  # s, one per stage


def wall_sequence(leader):
    """The same rod motion, as targets for the given Leader."""
    lifted = grasp_pose(leader, dz=LIFT_HEIGHT)  # rod on the hole axis
    beside = shifted(lifted, dx=WALL_OFFSET_X)
    pushed = shifted(beside, dy=-(GAP + PUSH_DEPTH))
    targets = (lifted, beside, pushed, pushed, beside)
    return [leader_follower_position(t, p) for t, p in zip(DURATIONS, targets)]


class ScriptedPush:
    """Driver for run(): spawn gripping the rod, then the wall sequence."""

    def __init__(self, controller, data, log):
        spawn_grasping(controller, data)
        leader = controller.sides[0]
        self.sequence = MotionSequence(
            controller, wall_sequence(leader), DEFAULT_RELATIVE_POSE
        )
        self.log = log

    def step(self, data, dt):
        linked, finished = self.sequence.step(data, dt)
        sequence = self.sequence
        # All five moves are one linked stage, after an optional alignment.
        elapsed = data.time - sequence.start_time - sequence.alignment
        ends = np.cumsum(DURATIONS)
        self.log["stage"] = int(np.searchsorted(ends, elapsed, side="right"))
        return linked, finished


class Recorder:
    """Monitor for run(): wrist wrenches and the rod-wall contact force."""

    def __init__(self, log):
        self.log = log
        self.times, self.wrenches, self.wall, self.stages = [], [], [], []

    def __call__(self, model, headless):
        self.model = model
        self.wrench = WristWrench(model)
        rod = model.body("rod/rod").id
        fixture = model.body("fixture/fixture").id
        self.pair = {rod, fixture}
        self.wall_geoms = {
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == fixture
            and not model.geom(g).name.startswith("fixture/cradle")
        }
        self.force = np.zeros(6)
        return self

    def record(self, time, data):
        total = np.zeros(3)
        for i in range(data.ncon):
            contact = data.contact[i]
            geoms = (contact.geom1, contact.geom2)
            bodies = {self.model.geom_bodyid[g] for g in geoms}
            if bodies != self.pair or not self.wall_geoms & set(geoms):
                continue
            mujoco.mj_contactForce(self.model, data, i, self.force)
            # Contact frame rows are the normal and tangents, in world axes.
            total += contact.frame.reshape(3, 3).T @ self.force[:3]
        self.times.append(time)
        self.wrenches.append(self.wrench(data))
        self.wall.append(np.linalg.norm(total))
        self.stages.append(self.log.get("stage", -1))

    def update(self):
        pass

    def close(self):
        pass

    def arrays(self):
        return (
            np.array(self.times),
            np.array(self.wrenches),
            np.array(self.wall),
            np.array(self.stages),
        )


def push_once(leader):
    log = {}
    recorder = Recorder(log)
    run(
        leader,
        headless=True,
        driver=lambda controller, data: ScriptedPush(controller, data, log),
        scene=peg_in_hole_scene,
        monitors=(recorder,),
        follower_control="impedance",
        leader_control="impedance",
    )
    return recorder.arrays()


def summarize(leader, times, wrenches, wall, stages):
    hold = stages == STAGES.index("hold")
    contact = stages >= STAGES.index("push")
    print(f"\nLeader = {leader}, Follower = {'left' if leader == 'right' else 'right'}")
    print(
        f"  rod-wall contact force: hold mean {wall[hold].mean():6.1f} N, "
        f"peak {wall[contact].max():6.1f} N"
    )
    print(
        f"  {'wrist':20}{'|F| hold':>10}{'|F| peak':>10}{'|T| hold':>10}{'|T| peak':>10}"
    )
    rows = {}
    for index, side in enumerate(SIDES):
        force = np.linalg.norm(wrenches[:, index, :3], axis=1)
        torque = np.linalg.norm(wrenches[:, index, 3:], axis=1)
        role = "Leader" if side == leader else "Follower"
        rows[side] = (force[hold].mean(), force[contact].max())
        print(
            f"  {side + ' (' + role + ')':20}"
            f"{force[hold].mean():10.1f}{force[contact].max():10.1f}"
            f"{torque[hold].mean():10.2f}{torque[contact].max():10.2f}"
        )
    return rows


def plot(results, output):
    fig, axes = plt.subplots(
        3, 2, sharex="col", figsize=(13, 9), layout="constrained", squeeze=False
    )
    colors = {"left": "tab:blue", "right": "tab:red"}
    for column, (leader, (times, wrenches, wall, stages)) in enumerate(results.items()):
        follower = "left" if leader == "right" else "right"
        push = times[np.argmax(stages >= STAGES.index("push"))]
        t = times - push
        for index, side in enumerate(SIDES):
            role = "Leader" if side == leader else "Follower"
            label = f"{side} ({role})"
            axes[0, column].plot(
                t,
                np.linalg.norm(wrenches[:, index, :3], axis=1),
                color=colors[side],
                label=label,
            )
            axes[1, column].plot(
                t,
                np.linalg.norm(wrenches[:, index, 3:], axis=1),
                color=colors[side],
                label=label,
            )
        axes[2, column].plot(t, wall, color="black", label="rod-wall contact")
        for stage in ("hold", "retract"):
            start = times[np.argmax(stages >= STAGES.index(stage))] - push
            for axis in axes[:, column]:
                axis.axvline(start, color="grey", linestyle=":", linewidth=1)
        axes[0, column].set_title(f"Leader {leader}, Follower {follower}")
        axes[0, column].set_ylabel("|F| wrist [N]")
        axes[1, column].set_ylabel("|T| wrist [Nm]")
        axes[2, column].set_ylabel("|F| contact [N]")
        axes[2, column].set_xlabel("Time from push start [s]")
        axes[2, column].set_xlim(-1.0, t[-1])
        for axis in axes[:, column]:
            axis.grid(alpha=0.3)
            axis.legend(loc="upper left", fontsize="small")
    for row in range(3):  # same y range in both columns
        low = min(axis.get_ylim()[0] for axis in axes[row])
        high = max(axis.get_ylim()[1] for axis in axes[row])
        for axis in axes[row]:
            axis.set_ylim(low, high)
    fig.suptitle(
        "Rod pushed into the wall (-y) beside the hole, both arms impedance; "
        "dotted lines: hold, retract"
    )
    fig.savefig(output, dpi=120)
    print(f"\nSaved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="wall_contact_test.png")
    args = parser.parse_args()
    results, rows = {}, {}
    for leader in ("right", "left"):
        results[leader] = push_once(leader)
        rows[leader] = summarize(leader, *results[leader])
    near = "right"  # the arm next to the wall
    print(
        f"\nRight arm (next to the wall) mean |F| during hold: "
        f"as Leader {rows['right'][near][0]:.1f} N, "
        f"as Follower {rows['left'][near][0]:.1f} N"
    )
    plot(results, args.output)


if __name__ == "__main__":
    main()
