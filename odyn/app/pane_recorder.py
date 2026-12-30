"""
The recorder tab: the live traces and the Start/Stop around a `Recording`.

What is recorded is an experiment of the session picked in the right bar
(`e1`, a loop or a grab; z-stacks are not recorded). The file is written on
this computer,
`~/.odyn/sync/<session folder>/<part>/<mouse>_<part>_<started>.h5`, so a
share that drops never stops a recording, and copied at Stop (in the
background) to where `submit` looks for it: `<main folder>/<session folder>/
<part>/sync/`. A copy that fails is retried by Submit (see `recordings`).

The draft notes every recording (`Draft.add_recording`) and from then on the
session's mouse and date are fixed, since the file is named for them.
Recording an experiment again asks first, and replaces the earlier file.

"Open camera" opens the camera window (`camera_window`), Live for setting
the pupil camera up. With the window open, Start first arms the camera
(`camera`) on a thread of its own, and starts the file only once the camera
waits for its triggers; a camera that cannot start asks whether to record
without it. The window then shows the frames being recorded. Stop ends the
camera first, and the file once the camera is done, so the strobes of its
last frames are in the file. The camera settings go into the file, and its
raw frames beside it (`recordings.camera_folder`). The camera can also stop
on its own during a recording, from the window, and the file goes on.

Once the file is closed, the frames become videos, which go to the share,
and then the raw frames are deleted (`recordings.finish_camera`, in the
background); what is left when the app closes, Submit finishes.

"Test" runs the source and shows the traces without writing anything: it is
what the rig runs to check the wiring. It leaves the camera alone.

The source is the DAQ board. Without one (no `nidaqmx`, no driver, the board
unplugged) nothing starts. The app records from a stand-in only when started
with `--simulate` (invented signals) or `--replay FILE` (a recorded sync file
played back); a replay stops by itself at the end of its file.
"""

from __future__ import annotations

import threading

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..utils import logger
from .context import Context
from ..drafts.draft import Draft
from .camera import Camera, CameraSettings
from .camera_window import CameraWindow
from .forms import Rows, section
from .recorder import (
    RATE,
    RESP_HP_DEFAULT,
    RESP_LP_DEFAULT,
    DaqSource,
    Recording,
    Source,
    minmax_decimate,
    sync_file_name,
)
from ..drafts.recordings import (
    camera_folder,
    copy_to_share,
    finish_camera,
    hide_on_share,
    local_path,
    make_part_folders,
    share_path,
)

TICK_MS = 50
REDRAW_MS = 200
WINDOW_S = 10.0
POINTS_PER_TRACE = 1500

TEST_MOUSE = "test"

# The file label, wide enough for a session path on one line
TARGET_WIDTH_PX = 640

TRACES = (
    ("vel", "velocity (cm/s)"),
    ("respf", "respiration (V)"),
    ("frame", "frame clock (V)"),
    ("odor", "odor pulse (V)"),
    ("cam", "camera strobe (V)"),
)


def recording_path(
    local_root: Path,
    draft: Draft,
    part: str,
    started: None | datetime = None,
) -> tuple[Path, str, str]:
    """
    Where the next file goes `(on this computer, on the share relative to
    the main folder, the mouse name it is stamped with)`.
    """
    mouse = f"m{draft.mouse_id}"
    name = sync_file_name(mouse, part, started or datetime.now())

    return (
        local_path(local_root, draft.folder, part, name),
        share_path(draft.folder, part, name),
        mouse,
    )


class Copier(QObject):
    """
    Copies a finished recording to the share on a thread of its own, so a
    slow share never freezes the window. `done(draft path, part, file,
    error)` comes back on the GUI thread, `error` empty when it worked.
    """

    done = Signal(str, str, str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.running: set[str] = set()  # files being copied

    def copy(self, draft: Draft, part: str, record: dict, main_folder: Path):
        file = str(record["file"])
        self.running.add(file)

        def run():
            try:
                copy_to_share(
                    Path(record["local"]), Path(main_folder) / record["share"]
                )
                error = ""
            except OSError as failure:
                error = str(failure) or type(failure).__name__

            self.done.emit(str(draft.path), part, file, error)

        threading.Thread(target=run, name=f"copy {file}", daemon=True).start()


class CameraRunner(QObject):
    """
    Arms and stops the camera on a thread of its own, since Micro-Manager
    can take seconds to answer. `armed(settings, error)` and
    `stopped(frames, error)` come back on the GUI thread, `error` empty when
    it worked.
    """

    armed = Signal(object, str)
    stopped = Signal(int, str)

    def __init__(self, camera: Camera, parent=None):
        super().__init__(parent)
        self.camera = camera
        self._thread: None | threading.Thread = None

    def arm(self, folder: Path, name: str) -> None:
        def run():
            try:
                settings, error = self.camera.arm(folder, name), ""
            except Exception as failure:
                logger.exception("The camera did not start")
                settings, error = None, str(failure) or type(failure).__name__

            self.armed.emit(settings, error)

        self._run(run, "arm camera")

    def stop(self) -> None:
        def run():
            try:
                error = ""
                self.camera.stop()
            except Exception as failure:
                logger.exception("The camera did not stop cleanly")
                error = str(failure) or type(failure).__name__

            self.stopped.emit(self.camera.frames_saved, error)

        self._run(run, "stop camera")

    def wait(self) -> None:
        """Let an arm or a stop that runs finish (as the window closes)."""
        if self._thread is not None:
            self._thread.join()

    def _run(self, run, name: str) -> None:
        self._thread = threading.Thread(target=run, name=name, daemon=True)
        self._thread.start()


class CameraFinisher(QObject):
    """
    Turns the camera frames of a finished recording into videos and copies
    them to the share, on a thread of its own (`recordings.finish_camera`).
    `noted(draft path, part, file, camera entry)` comes back on the GUI
    thread as each step ends, and `done(draft path, part, file, local,
    error)` at the end, `error` empty when it worked.
    """

    noted = Signal(str, str, str, object)
    done = Signal(str, str, str, str, str)

    def finish(self, draft: Draft, part: str, record: dict, main_folder: Path):
        file, local = str(record["file"]), str(record["local"])

        def note(camera: dict) -> None:
            self.noted.emit(str(draft.path), part, file, dict(camera))

        def run():
            try:
                finish_camera(Path(main_folder), record, note)
                error = ""
            except Exception as failure:
                logger.exception(f"The camera videos of {file} are not done")
                error = str(failure) or type(failure).__name__

            self.done.emit(str(draft.path), part, file, local, error)

        name = f"camera videos of {file}"
        threading.Thread(target=run, name=name, daemon=True).start()


@dataclass
class Plan:
    """A recording about to start, while the camera arms."""

    draft: Draft
    name: str
    earlier: None | dict
    started: datetime
    local: Path
    share: str
    mouse: str


class TraceBuffer:
    """The last `WINDOW_S` seconds of each trace, thinned for drawing."""

    def __init__(self):
        self.chunks: deque[dict[str, np.ndarray]] = deque()
        self.latest = 0.0

    def clear(self) -> None:
        self.chunks.clear()
        self.latest = 0.0

    def add(self, chunk: dict[str, np.ndarray]) -> None:
        self.chunks.append(chunk)
        self.latest = float(chunk["t"][-1])

        while self.chunks and self.chunks[0]["t"][-1] < self.latest - WINDOW_S:
            self.chunks.popleft()

    def trace(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        if not self.chunks:
            return np.empty(0), np.empty(0)

        t = np.concatenate([c["t"] for c in self.chunks])
        y = np.concatenate([c[key] for c in self.chunks])

        return minmax_decimate(t, y, POINTS_PER_TRACE)


class RecorderPane(QWidget):
    """The widget: draft-aware naming, filter controls, live plot."""

    def __init__(
        self,
        context: Context,
        source: None | Source = None,
        camera: None | Camera = None,
        parent=None,
    ):
        super().__init__(parent)
        self.context = context
        self.source: None | Source = source
        self.recording: None | Recording = None
        self.camera_runner: None | CameraRunner = None
        self._arming: None | Plan = None  # waiting for the camera to start
        self._camera_on = False  # the camera records with the file
        self._camera_stopping = False
        self._camera_only = False  # stopping the camera, not the file
        self._final_read = True  # what `stop` was asked, while the camera stops

        if camera is not None:
            self.camera_runner = CameraRunner(camera, self)
            self.camera_runner.armed.connect(self._armed)
            self.camera_runner.stopped.connect(self._camera_stopped)
        self.buffer = TraceBuffer()

        layout = QVBoxLayout(self)

        where_form = Rows()
        where = section("File details", where_form, first=True)
        self.session_label = QLabel("no session selected")
        self.part = QLabel("")
        self.target = QLabel("")
        self.target.setMinimumWidth(TARGET_WIDTH_PX)
        where_form.addRow("Session", self.session_label)
        where_form.addRow("Folder", self.part)
        where_form.addRow("File", self.target)
        layout.addWidget(where)

        controls = QHBoxLayout()
        self.start_button = QPushButton("Start recording")
        self.start_button.clicked.connect(self.start)
        self.test_button = QPushButton("Test")
        self.test_button.clicked.connect(self.test)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        self.camera_window: None | CameraWindow = None
        self.open_camera = QPushButton("Open camera")
        self.open_camera.clicked.connect(self.show_camera)
        self.open_camera.setEnabled(camera is not None)
        self.open_camera.setToolTip(
            f"Set the pupil camera up, and record it ({camera.label})"
            if camera is not None
            else "No camera (camera_config in settings.json, and pymmcore-plus)"
        )
        self.status = QLabel("idle")
        controls.addWidget(self.start_button)
        controls.addWidget(self.test_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(self.open_camera)
        controls.addWidget(self.status, stretch=1)

        controls.addWidget(QLabel("Resp HP (Hz)"))
        self.hp = QDoubleSpinBox()
        self.hp.setRange(0.0, 100.0)
        self.hp.setDecimals(2)
        self.hp.setValue(RESP_HP_DEFAULT)
        controls.addWidget(self.hp)
        controls.addWidget(QLabel("Resp LP (Hz)"))
        self.lp = QDoubleSpinBox()
        self.lp.setRange(0.0, RATE / 2)
        self.lp.setDecimals(1)
        self.lp.setValue(RESP_LP_DEFAULT)
        controls.addWidget(self.lp)
        apply = QPushButton("Apply filter")
        apply.clicked.connect(self._apply_filter)
        controls.addWidget(apply)
        layout.addLayout(controls)

        self.canvas = None
        self.lines = {}
        self._make_plot(layout)

        self.tick_timer = QTimer(self)
        self.tick_timer.setInterval(TICK_MS)
        self.tick_timer.timeout.connect(self._tick)
        self.redraw_timer = QTimer(self)
        self.redraw_timer.setInterval(REDRAW_MS)
        self.redraw_timer.timeout.connect(self._redraw)

        self.copier = Copier(self)
        self.copier.done.connect(self._copied)
        self.finisher = CameraFinisher(self)
        self.finisher.noted.connect(self._camera_noted)
        self.finisher.done.connect(self._camera_done)
        self._writing: None | tuple[Draft, str, dict] = None  # draft, exp, record

        context.selection_changed.connect(self.follow)
        context.draft_changed.connect(self.follow)
        self.follow()

    # ----------------------------------------------------------------- #
    # The plot
    # ----------------------------------------------------------------- #

    def _make_plot(self, layout: QVBoxLayout) -> None:
        try:
            import matplotlib

            matplotlib.use("QtAgg", force=False)
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure

        except Exception as error:  # pragma: no cover - depends on the machine
            logger.warning(f"No live plot ({error})")
            layout.addWidget(QLabel(f"Live plot unavailable: {error}"))
            return

        figure = Figure(figsize=(8, 6), tight_layout=True)
        self.axes = figure.subplots(len(TRACES), 1, sharex=True)
        self.canvas = FigureCanvasQTAgg(figure)

        for axis, (key, label) in zip(self.axes, TRACES):
            (line,) = axis.plot([], [], linewidth=0.8)
            axis.set_ylabel(label, fontsize=8)
            axis.tick_params(labelsize=8)
            self.lines[key] = line

        self.axes[-1].set_xlabel("time (s)", fontsize=8)
        layout.addWidget(self.canvas, stretch=1)

    def _redraw(self) -> None:
        if self.canvas is None or not self.buffer.chunks:
            return

        latest = self.buffer.latest

        for key, line in self.lines.items():
            t, y = self.buffer.trace(key)
            line.set_data(t, y)
            axis = line.axes
            axis.set_xlim(max(0.0, latest - WINDOW_S), max(WINDOW_S, latest))

            if y.size:
                lo, hi = float(y.min()), float(y.max())
                pad = 0.1 * (hi - lo) or 0.5
                axis.set_ylim(lo - pad, hi + pad)

        self.canvas.draw_idle()

    # ----------------------------------------------------------------- #
    # Naming
    # ----------------------------------------------------------------- #

    @property
    def draft(self) -> None | Draft:
        return self.context.draft

    @property
    def picked(self) -> None | str:
        """The part selected in the right bar: what Start records."""
        name = self.context.selected_part
        draft = self.draft

        return name if draft is not None and draft.part(name or "") else None

    @property
    def active(self) -> bool:
        """Recording, or the camera arming or stopping for a recording."""
        return self.recording is not None or self._arming is not None

    def follow(self) -> None:
        """Show the selected session and part (frozen while recording)."""
        if self.active:
            return  # the names are frozen while a file is being written

        draft = self.draft

        if draft is None:
            self.session_label.setText("no session selected")
        elif draft.mouse_id is None:
            self.session_label.setText(f"{draft.label} (pick a mouse first)")
        else:
            self.session_label.setText(draft.label)

        self.part.setText(self.picked or "")
        self._refresh_target()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.follow()
        super().showEvent(event)

    def _refresh_target(self) -> None:
        if self.recording is not None:
            return

        name = self.picked

        if not name:
            self.target.setText("select an experiment on the right (or click on test)")
            return

        if self.draft is None or self.draft.mouse_id is None:
            self.target.setText("select an experiment on the right (or click on test)")
            return

        _, share, _ = recording_path(self.context.recordings, self.draft, name)
        self.target.setText(share)

    # ----------------------------------------------------------------- #
    # Start / stop
    # ----------------------------------------------------------------- #

    def test(self) -> None:
        """Run the source and show the traces; nothing is written."""
        self._begin(None, TEST_MOUSE, self.picked or "test")

    def start(self) -> None:
        if self.active:
            return

        name = self.picked
        draft = self.draft

        if draft is None or draft.mouse_id is None:
            self.context.report(
                "Recorder",
                "Select an experiment on the right\n(or just click on test)",
            )
            return

        if name is None:
            self.context.report(
                "Recorder",
                "Select an experiment on the right\n(or just click on test)",
            )
            return

        entry = draft.part(name) or {}
        kind = entry.get("kind", "experiment")

        if kind == "zstack":
            self.context.report(
                "Recorder",
                "Z-stacks are not recorded\n(pick a different experiment)",
            )
            return

        # The camera window records the camera, once the camera opened
        if self.camera_shown and not self.camera_window.ready:
            self.context.report(
                "Recorder",
                "The camera is not ready\n(wait for Live, or close the camera "
                "window to record without the camera)",
            )
            return

        earlier = Draft.latest(entry)

        if earlier is not None and not self.context.confirm(
            "Recorder",
            f"{name} already has a recording:\n{earlier['file']}\n\n"
            "Do you want to record a new one?\n"
            "(Only the new one will be used.)",
            "Record again",
        ):
            return

        started = datetime.now()
        local, share, mouse = recording_path(
            self.context.recordings, draft, name, started
        )

        # The experiment's folders on the server, if it is reachable (made again
        # at the copy)
        try:
            make_part_folders(self.context.main_folder / draft.folder / name, kind)
        except OSError as error:
            logger.warning(f"Could not create the experiment folders (yet): {error}")

        plan = Plan(draft, name, earlier, started, local, share, mouse)

        if not self.camera_shown:
            self._start_file(plan, None)
            return

        self._arming = plan
        self._set_buttons(running=True)
        self.stop_button.setEnabled(False)
        self.status.setText("starting camera")
        self.camera_window.set_recording(True)
        self.camera_runner.arm(camera_folder(local), local.stem)

    @property
    def camera_shown(self) -> bool:
        """Whether the camera window is open: Start then records the camera."""
        window = self.camera_window

        return window is not None and window.isVisible()

    def show_camera(self) -> None:
        """Open the camera window (opening the camera), or bring it up."""
        if self.camera_runner is None:
            return

        if self.camera_window is None:
            window = CameraWindow(self.camera_runner.camera, self)
            window.closed.connect(self._camera_window_closed)
            window.stop_camera.connect(self._stop_camera_only)
            self.camera_window = window

            if not self._camera_on:
                window.start()
            else:
                window.ready = True
                window.set_recording(True)

        self.camera_window.show()
        self.camera_window.raise_()
        self.camera_window.activateWindow()

    def _camera_window_closed(self) -> None:
        """The window closed and let the camera go."""
        window, self.camera_window = self.camera_window, None

        if window is not None:
            window.deleteLater()

    def _armed(self, settings: None | CameraSettings, error: str) -> None:
        """The camera waits for triggers (`settings`), or could not start."""
        plan, self._arming = self._arming, None

        if plan is None:
            return  # the window closed meanwhile

        self._set_buttons(running=False)
        self.status.setText("idle")

        if settings is None and self.camera_window is not None:
            self.camera_window.set_recording(False)

        if settings is None:
            if self.context.confirm(
                "Recorder",
                f"The camera did not start:\n\n{error}\n\n"
                "Record without the camera?",
                "Record without camera",
            ):
                self._start_file(plan, None)

            return

        # The file did not start, so the camera goes back to Micro-Manager
        if not self._start_file(plan, settings):
            self.camera_runner.stop()

    def _start_file(self, plan: Plan, camera: None | CameraSettings) -> bool:
        """Start the file planned, the camera armed or not; whether it did."""
        draft, name, local = plan.draft, plan.name, plan.local
        attributes = {
            "writer_started": plan.started.isoformat(),
            "session_folder": draft.folder,
            "experiment_folder": name,
        }

        if camera is not None:
            attributes.update(camera.attributes())

        if not self._begin(local, plan.mouse, name, attributes):
            return False

        record = {
            "file": local.name,
            "local": str(local),
            "share": plan.share,
            "started": plan.started.isoformat(sep=" ", timespec="seconds"),
        }

        if camera is not None and self.camera_runner.camera.saves_frames:
            record["camera"] = {"raw": str(camera_folder(local))}

        self._camera_on = camera is not None
        draft.add_recording(name, record)
        self._writing = (draft, name, record)
        self.context.recording_now = str(local)

        if plan.earlier is not None and plan.earlier.get("copied"):
            self._hide(draft, name, plan.earlier)

        self.context.announce_draft()

        return True

    def _begin(
        self,
        path: None | Path,
        mouse: str,
        name: str,
        attributes: None | dict = None,
    ) -> bool:
        """Start recording (into `path`, or nowhere for a test); whether it did."""
        if self.recording is not None:
            return False

        if self.source is None:
            try:
                self.source = DaqSource()

            except Exception as error:  # no nidaqmx, no driver, or no board
                logger.exception("No DAQ")
                self.context.report(
                    "Recorder",
                    f"Cannot reach the DAQ board:\n\n{error}\n\nCheck that it is "
                    "plugged in and that NI-DAQmx and `nidaqmx` are installed",
                )
                return False

        self.recording = Recording(
            path,
            mouse=mouse,
            experiment=name,
            source=self.source,
            hp_hz=self.hp.value(),
            lp_hz=self.lp.value(),
            extra_attributes=attributes,
        )

        try:
            self.recording.start()

        except Exception as error:
            self.recording = None
            self.context.report("Recorder", f"Could not start:\n\n{error}")
            return False

        self.buffer.clear()
        self.target.setText(
            "(this is a test, nothing is saved)" if path is None else str(path)
        )
        self._set_buttons(running=True)
        self.tick_timer.start()
        self.redraw_timer.start()
        label = getattr(self.source, "label", None)
        self.context.status.emit(
            f"{'Testing' if path is None else 'Recording ' + path.name}"
            + (f" ({label})" if label else "")
        )

        return True

    def stop(self, *, final_read: bool = True) -> None:
        """
        Stop and close the file. `final_read` first takes what the source
        still holds. A read that failed (which stops the recording) skips it.

        With the camera, the camera stops first (in the background, the file
        still recording its strobes meanwhile), then the file.
        """
        if self.recording is None:
            return

        if not final_read:
            self.tick_timer.stop()  # a failed source has nothing more to read

        if self._camera_on:
            if not self._camera_stopping:
                self._camera_stopping = True
                self._final_read = final_read
                self.stop_button.setEnabled(False)
                self.status.setText("stopping camera")
                self.camera_runner.stop()

            return

        self._stop_file(final_read)

    def _stop_camera_only(self) -> None:
        """Stop the camera (asked from its window); the file goes on."""
        if self._camera_on and not self._camera_stopping:
            self._camera_stopping = self._camera_only = True
            self.camera_runner.stop()

    def _camera_stopped(self, frames: int, error: str) -> None:
        """
        The camera is done and put back; note it, then close the file
        (unless only the camera was asked to stop). Its window shows Live
        again, paused, or, closed meanwhile, the camera is let go.
        """
        only = self._camera_only
        self._camera_on = self._camera_stopping = self._camera_only = False
        window = self.camera_window

        if window is not None and window.isVisible():
            window.set_recording(False)
        elif window is not None:
            window.recording = False
            window.shut_down()
            self._camera_window_closed()

        if self._writing is not None and "camera" in self._writing[2]:
            draft, name, record = self._writing
            record["camera"] = {**record["camera"], "frames": frames}
            draft = self.context.live_draft(draft.path) or draft
            draft.update_recording(name, record["file"], camera=record["camera"])

        if error:
            self.context.report("Recorder", f"Trouble stopping the camera:\n\n{error}")

        if only:
            self.context.status.emit("The camera stopped; the recording goes on")
        elif self.recording is not None:
            self._stop_file(self._final_read)

    def _stop_file(self, final_read: bool) -> None:
        """Stop the source and close the file, then copy it to the share."""
        self.tick_timer.stop()
        self.redraw_timer.stop()

        if final_read:
            self._tick()

            if self.recording is None:
                return  # that read failed, and stopped everything already

        recording, self.recording = self.recording, None

        try:
            recording.stop()

        except Exception as error:
            self.context.report("Recorder", f"Trouble closing the file:\n\n{error}")

        self.status.setText(f"stopped after {recording.duration_s:.1f} s")
        self._set_buttons(running=False)
        self.follow()  # the selection may have moved meanwhile

        if self._writing is not None:
            draft, name, record = self._writing
            self._writing = None
            self.context.recording_now = None
            draft = self.context.live_draft(draft.path) or draft
            draft.update_recording(
                name,
                record["file"],
                stopped=datetime.now().isoformat(sep=" ", timespec="seconds"),
            )
            self.context.status.emit(
                f"Saved {record['file']} (copying it to the server)"
            )
            self.copier.copy(draft, name, record, self.context.main_folder)

            if record.get("camera"):
                self.context.converting.add(record["local"])
                self.finisher.finish(draft, name, record, self.context.main_folder)

    def _copied(self, draft_path: str, name: str, file: str, error: str) -> None:
        """A copy to the share ended: note it in the draft, or say it did not."""
        self.copier.running.discard(file)
        draft = self.context.live_draft(Path(draft_path))

        if error:
            message = (
                f"Could not copy {file} to the server ({error})\n"
                f"'Submit' will try to copy it again."
            )
            self.status.setText(message)
            self.context.status.emit(message)
            return

        if draft is None:
            return  # submitted or gone meanwhile: Submit found the copy itself

        draft.update_recording(
            name, file, copied=datetime.now().isoformat(sep=" ", timespec="seconds")
        )
        record = next(
            (r for r in draft.recordings(name) if r.get("file") == file), None
        )

        if record is not None and record.get("replaced"):
            self._hide(draft, name, record)  # re-recorded while it copied

        self.context.status.emit(f"Copied {file} to the server")

    def _camera_noted(self, draft_path: str, name: str, file: str, camera) -> None:
        """A step of the camera videos ended: note it in the draft."""
        draft = self.context.live_draft(Path(draft_path))

        if draft is not None:
            draft.update_recording(name, file, camera=camera)

        if camera.get("copied"):
            self.context.status.emit(
                f"Copied the camera videos of {file} to the server"
            )
        elif camera.get("problems"):
            self.context.status.emit(
                f"Camera videos of {file}: {'; '.join(camera['problems'])}"
            )

    def _camera_done(
        self, draft_path: str, name: str, file: str, local: str, error: str
    ) -> None:
        """The camera videos are done, or stopped at a step Submit retries."""
        self.context.converting.discard(local)

        if error:
            message = (
                f"Could not finish the camera videos of {file} ({error})\n"
                f"'Submit' will try again."
            )
            self.status.setText(message)
            self.context.status.emit(message)

    def _hide(self, draft: Draft, name: str, record: dict) -> None:
        """A replaced recording's copy, out of `process_sync`'s sight (or at Submit)."""
        try:
            hide_on_share(self.context.main_folder / record["share"])
            draft.update_recording(name, record["file"], hidden=True)

        except OSError as error:
            logger.warning(
                f"Could not rename the old recording {record['file']} (yet): {error}"
            )

    def _tick(self) -> None:
        if self.recording is None:
            return

        try:
            chunk = self.recording.tick()

        except Exception as error:
            logger.exception("Recording tick failed")
            self.stop(final_read=False)
            self.context.report("Recorder", f"Recording stopped:\n\n{error}")
            return

        if chunk is not None:
            self.buffer.add(chunk)

        # While the camera stops, the status says so
        if chunk is not None and not self._camera_stopping:
            text = f"recording {self.recording.duration_s:.1f} s"

            if self._camera_on:
                text += f", camera {self.camera_runner.camera.frames_saved} frames"

            self.status.setText(text)

        # A replay that reached the end of its file (not when `stop` is the
        # caller: it stops the timer first)
        if self.tick_timer.isActive() and getattr(
            self.recording.source, "finished", False
        ):
            self.stop()

    def _apply_filter(self) -> None:
        if self.recording is not None:
            self.recording.apply_filter(self.hp.value(), self.lp.value())

    def _set_buttons(self, *, running: bool) -> None:
        self.start_button.setEnabled(not running)
        self.test_button.setEnabled(not running)
        self.stop_button.setEnabled(running)

    def close_down(self) -> None:
        """
        Stop a recording that is still running when the window closes. The
        camera stops here, on this thread, since no signal comes back once
        the window is gone.
        """
        runner = self.camera_runner

        if runner is not None:
            runner.wait()  # an arm or a stop that runs

            if self._arming is not None or self._camera_on:
                self._arming, error = None, ""

                try:
                    runner.camera.stop()
                except Exception as failure:
                    logger.warning(f"Trouble stopping the camera: {failure}")
                    error = str(failure) or type(failure).__name__

                if self._camera_on:
                    self._camera_stopped(runner.camera.frames_saved, error)

        if self.recording is not None:
            self._stop_file(True)

    def close_camera(self) -> None:
        """Close the camera window and let the camera go (the app closes)."""
        window, self.camera_window = self.camera_window, None

        if window is not None:
            window.recording = False
            window.shut_down()
            window.hide()
            window.deleteLater()
