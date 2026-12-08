"""Tile the MuJoCo passive viewer and the plot windows on the screen.

The viewer takes the left half of the screen's work area and the plot
windows share the right half, stacked top to bottom.

macOS: the viewer's GLFW window lives on the Cocoa main thread, where mjpython
runs its render loop, so the window is moved by a call dispatched there.
Linux: the render loop runs in its own thread and GLFW gives no handle to
the window, so it is moved with xdotool, when installed.
"""

import ctypes
import shutil
import subprocess
import sys
import time

import glfw

LINUX_TITLE_BAR = 30  # px; estimate, X11 does not report it before mapping


def tile_windows(plots):
    """Viewer on the left half of the screen, plots stacked on the right half.

    plots are PlotWindows, top to bottom. With no plots the viewer fills the
    screen. Call it after mujoco.viewer.launch_passive has returned.
    """
    if sys.platform == "darwin":
        slots = _place_viewer_macos(len(plots))
    elif sys.platform.startswith("linux"):
        slots = _place_viewer_x11(len(plots))
    else:
        slots = None
    if slots is None:
        return
    for plot, slot in zip(plots, slots):
        plot.place(*slot)


def _layout(x, y, width, height, count):
    """Viewer rectangle, then one per plot, as (x, y, width, height)."""
    if not count:
        return (x, y, width, height), []
    left = width // 2
    slot = height // count
    plots = [
        (
            x + left,
            y + i * slot,
            width - left,
            slot if i < count - 1 else height - i * slot,
        )
        for i in range(count)
    ]
    return (x, y, left, height), plots


def _place_viewer_macos(count):
    def place():
        window = glfw.get_current_context()  # the viewer's, on its thread
        if not window:
            return None
        monitor = glfw.get_primary_monitor()
        viewer, plots = _layout(*glfw.get_monitor_workarea(monitor), count)
        # GLFW places and sizes the content area, below the title bar.
        _, title, _, _ = glfw.get_window_frame_size(window)
        x, y, width, height = viewer
        glfw.set_window_pos(window, x, y + title)
        glfw.set_window_size(window, width, height - title)
        return plots

    for _ in range(20):  # the window may still be opening
        plots = _on_main_thread(place)
        if plots is not None:
            return plots
        time.sleep(0.1)
    print("Could not find the viewer window to tile it", file=sys.stderr)
    return None


_DISPATCH_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


def _on_main_thread(function):
    """Run function on the macOS main thread, wait and return its result."""
    system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    system.dispatch_sync_f.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        _DISPATCH_CALLBACK,
    )
    main_queue = ctypes.c_void_p.in_dll(system, "_dispatch_main_q")
    result, error = [], []

    @_DISPATCH_CALLBACK
    def call(_context):
        try:
            result.append(function())
        except BaseException as exception:  # re-raised on the calling thread
            error.append(exception)

    # ctypes releases the GIL during the call, so the main thread can take it.
    system.dispatch_sync_f(ctypes.addressof(main_queue), None, call)
    if error:
        raise error[0]
    return result[0]


def _place_viewer_x11(count):
    if shutil.which("xdotool") is None:
        print("Install xdotool to tile the windows", file=sys.stderr)
        return None
    viewer, plots = _layout(*_x11_workarea(), count)
    x, y, width, height = viewer
    try:
        subprocess.run(
            [
                "xdotool", "search", "--sync", "--limit", "1", "--name", "^MuJoCo",
                "windowsize", "%1", str(width), str(height - LINUX_TITLE_BAR),
                "windowmove", "%1", str(x), str(y),
            ],
            check=True,
            timeout=5,
            capture_output=True,
        )  # fmt: skip
    except (subprocess.SubprocessError, OSError) as exception:
        print(f"Could not tile the viewer window: {exception}", file=sys.stderr)
    return plots


def _x11_workarea():
    """Screen area without panels: _NET_WORKAREA, else the whole display."""
    try:
        output = subprocess.run(
            ["xprop", "-root", "_NET_WORKAREA"],
            check=True,
            timeout=2,
            capture_output=True,
            text=True,
        ).stdout
        return tuple(int(v) for v in output.split("=")[1].split(",")[:4])
    except (subprocess.SubprocessError, OSError, IndexError, ValueError):
        output = subprocess.run(
            ["xdotool", "getdisplaygeometry"], capture_output=True, text=True
        ).stdout
        width, height = (int(v) for v in output.split())
        return 0, 0, width, height
