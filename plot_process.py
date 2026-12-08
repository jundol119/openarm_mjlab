"""Live matplotlib windows that run in their own process.

On macOS, mujoco.viewer.launch_passive needs mjpython, which runs the script
off the Cocoa main thread, where matplotlib cannot open windows. A
PlotWindow therefore runs one figure in a spawned process: the simulation
sends it plain arrays, and that process draws them on its own main thread.
The same path is used on Linux so that the demos behave alike everywhere.
The windows use Tk, which can place them on the screen on both systems.
"""

import multiprocessing
import signal

_CONTEXT = multiprocessing.get_context("spawn")
EVENT_PERIOD = 0.02  # s the plot process spends handling GUI events per loop


class PlotWindow:
    """One figure in a child process, fed with the latest data.

    view(*args) builds the figure in the child and must set view.fig;
    view.draw(data) shows data there. view must be a module-level class so
    that the spawned process can import it. Frames sent while the child is
    still drawing replace each other, so a slow plot never stalls the
    simulation: only the newest one is drawn.
    """

    def __init__(self, view, *args):
        self._conn, child = _CONTEXT.Pipe()
        self._process = _CONTEXT.Process(
            target=_serve, args=(child, view, args), daemon=True
        )
        self._process.start()
        child.close()
        self._busy = False  # the child has a message it has not acknowledged
        self._commands = []  # delivered in order, unlike frames
        self._pending = None
        self._open = True

    def is_open(self):
        """Whether the window is still shown; False once the user closes it."""
        if self._open and not self._process.is_alive():
            self._open = False
        return self._open

    def send(self, data):
        """Show data without waiting for the window to draw it."""
        self._pending = data
        self._flush(block=False)

    def place(self, x, y, width, height):
        """Fit the window, title bar included, to this screen rectangle."""
        self._commands.append(("place", (x, y, width, height)))
        self._flush(block=False)

    def wait(self):
        """Draw the last frame sent, then block until the user closes the window."""
        self._flush(block=True)
        self._process.join()
        self._open = False

    def close(self):
        if self._process.is_alive():
            self._conn.close()  # the child closes its figure on end of input
            self._process.join(timeout=2.0)
            if self._process.is_alive():
                self._process.terminate()
        self._conn.close()
        self._open = False

    def _flush(self, block):
        try:
            while self._busy and (block or self._conn.poll()):
                if block and not self._conn.poll(0.1):
                    if not self._process.is_alive():
                        raise EOFError
                    continue
                self._conn.recv()
                self._busy = False
            if self._busy:
                return
            if self._commands:
                self._conn.send(self._commands.pop(0))
                self._busy = True
            elif self._pending is not None:
                self._conn.send(("draw", self._pending))
                self._pending, self._busy = None, True
            else:
                return
            if block:
                self._flush(block=True)
        except (EOFError, OSError):
            self._open = False


def _serve(conn, view, args):
    """Child process body: draw each received frame until the window closes."""
    import matplotlib

    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    # Ctrl+C reaches the whole process group; the parent closes us instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    view = view(*args)
    plt.show(block=False)
    try:
        while plt.fignum_exists(view.fig.number):
            if conn.poll():
                kind, payload = conn.recv()
                if kind == "place":
                    _place(view.fig.canvas.manager.window, *payload)
                else:
                    view.draw(payload)
                conn.send(None)
            view.fig.canvas.start_event_loop(EVENT_PERIOD)
    except (EOFError, OSError):
        pass  # the simulation ended
    finally:
        plt.close("all")


def _place(window, x, y, width, height):
    """Fit a Tk window's frame to a rectangle; Tk sizes only its content."""
    title = 0
    for _ in range(2):  # the title bar height is known once the window is placed
        window.wm_geometry(f"{width}x{max(height - title, 100)}+{x}+{y}")
        window.update()
        title = max(window.winfo_rooty() - y, 0)
