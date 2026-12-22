"""
The camera window: what the pupil camera sees (`camera`), Live while the
camera is set up, and the frames being recorded during a recording.

The recorder tab opens it ("Open camera"), which opens the camera and starts
Live; with the window open, Start records the camera with the file. Closed
before Start, the camera is let go and the recording has none. Closed while
recording, it asks whether to keep recording (the window only hides, and
opens again as it was) or to stop the camera (the file goes on without it).

Above, Live (Play and Pause) and the exposure, the one camera setting
changed here; the rest is the camera configuration of the rig. Both are
fixed while recording. The image shows as its video will have it (8 bits,
`camera_video.to_8bit`), with its brightest pixel under it. The wheel zooms
at the pointer and a drag pans.
"""

from __future__ import annotations

import threading

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..camera_video import to_8bit
from ..utils import logger
from .camera import Camera
from .canvas import CellCanvas

FRAME_MS = 33  # how often the image is drawn again
EXPOSURE_RANGE_MS = (0.05, 1000.0)
WINDOW_PX = (820, 680)  # the size it opens at

# What to do with the camera when the window closes during a recording
KEEP, STOP = "keep", "stop"


class CameraWindow(QWidget):
    """
    The camera window of `camera`. `opened(error)` says the camera is open,
    or why not (`error`); `closed()` that the window closed and let the
    camera go; `stop_camera()` that it closed during a recording and the
    camera should stop.
    """

    opened = Signal(str)
    closed = Signal()
    stop_camera = Signal()

    def __init__(self, camera: Camera, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Camera")
        self.camera = camera
        self.recording = False
        self.ready = False  # the camera opened
        self._shape: None | tuple[int, ...] = None

        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.play = QPushButton("Play")
        self.play.setToolTip("Live view (the camera runs free)")
        self.play.clicked.connect(self._toggle_live)
        self.exposure = QDoubleSpinBox()
        self.exposure.setRange(*EXPOSURE_RANGE_MS)
        self.exposure.setDecimals(2)
        self.exposure.setSuffix(" ms")
        self.exposure.setValue(camera.exposure_ms or 10.0)
        self.exposure.setKeyboardTracking(False)  # a value once typed
        self.exposure.valueChanged.connect(self._exposure_changed)
        bar.addWidget(self.play)
        bar.addSpacing(12)
        bar.addWidget(QLabel("Exposure"))
        bar.addWidget(self.exposure)
        bar.addStretch(1)
        layout.addLayout(bar)

        self.canvas = CellCanvas()
        self.canvas.message = "opening the camera"
        layout.addWidget(self.canvas, stretch=1)
        self.line = QLabel("")
        layout.addWidget(self.line)

        self.timer = QTimer(self)
        self.timer.setInterval(FRAME_MS)
        self.timer.timeout.connect(self._refresh)
        self.opened.connect(self._opened)
        self._set_controls()
        self.resize(*WINDOW_PX)

    # ----------------------------------------------------------------- #
    # Opening and closing
    # ----------------------------------------------------------------- #

    def start(self) -> None:
        """Open the camera (in the background), then start Live."""
        self.ready = False
        self._set_controls()
        self.line.setText("opening the camera")

        def run():
            try:
                self.camera.open()
                error = ""
            except Exception as failure:
                logger.exception("The camera did not open")
                error = str(failure) or type(failure).__name__

            self.opened.emit(error)

        threading.Thread(target=run, name="open camera", daemon=True).start()

    def _opened(self, error: str) -> None:
        if error:
            self.canvas.message = "no camera"
            self.canvas.update()
            self.line.setText(f"Could not open the camera: {error}")
            return

        self.ready = True

        if not self.recording:
            self._set_live(True)

        self._set_controls()

    def shut_down(self) -> None:
        """Stop showing and let the camera go (not during a recording)."""
        self.timer.stop()

        if self.camera.recording:
            return

        try:
            self.camera.close()
        except Exception as error:
            logger.warning(f"Trouble closing the camera: {error}")

        self.ready = False

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if self.recording:
            answer = self.ask_while_recording()

            if answer is None:
                event.ignore()
                return

            event.accept()

            if answer == STOP:
                self.stop_camera.emit()

            return  # hidden: the recording owns the camera now

        self.shut_down()
        event.accept()
        self.closed.emit()

    def ask_while_recording(self) -> None | str:
        """Keep recording the camera (`KEEP`), stop it (`STOP`), or cancel."""
        box = QMessageBox(
            QMessageBox.Icon.Question,
            "Camera",
            "The camera is recording.\nKeep recording it without the window?",
            parent=self,
        )
        # Yes, No and Cancel, so the system puts them in its usual order
        # (Windows: Keep recording, Stop camera, Cancel)
        keep = box.addButton("Keep recording", QMessageBox.ButtonRole.YesRole)
        stop = box.addButton("Stop camera", QMessageBox.ButtonRole.NoRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.exec()

        return {keep: KEEP, stop: STOP}.get(box.clickedButton())

    def showEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.timer.start()
        super().showEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.timer.stop()
        super().hideEvent(event)

    # ----------------------------------------------------------------- #
    # Live and recording
    # ----------------------------------------------------------------- #

    def set_recording(self, recording: bool) -> None:
        """The camera records (Live off, controls fixed), or not any more."""
        self.recording = recording
        self._shape = None  # a recording has its own size (its ROI)
        self._set_controls()
        self.line.setText("recording" if recording else "paused")

    def _toggle_live(self) -> None:
        self._set_live(not self.camera.live)

    def _set_live(self, on: bool) -> None:
        try:
            if on:
                self.camera.start_live()
            else:
                self.camera.stop_live()

        except Exception as error:
            logger.exception("Live did not start")
            self.line.setText(f"Live did not start: {error}")

        self._shape = None
        self._set_controls()

        if not on:
            self.line.setText("paused")

    def _exposure_changed(self, value: float) -> None:
        try:
            self.camera.set_exposure(value)
        except Exception as error:
            logger.exception("The exposure did not change")
            self.line.setText(f"The exposure did not change: {error}")

    def _set_controls(self) -> None:
        free = self.ready and not self.recording
        self.play.setEnabled(free)
        self.play.setText("Pause" if free and self.camera.live else "Play")
        self.exposure.setEnabled(free)

    def _refresh(self) -> None:
        """The newest frame: of Live, or of the recording."""
        if not self.ready and not self.recording:
            return

        if self.recording:
            frame = self.camera.latest_frame
        else:
            frame = self.camera.live_frame() if self.camera.live else None

        if frame is None:
            return

        image = to_8bit(frame, self.camera.bit_depth)
        self.canvas.set_image(image)

        if image.shape != self._shape:  # a new size: fit it in the window
            self._shape = image.shape
            self.canvas.fit()

        brightest = f"brightest {int(image.max())} of 255"

        if self.recording:
            frames = self.camera.frames_saved
            self.line.setText(f"recording, {frames} frames, {brightest}")
        else:
            self.line.setText(f"Live, {brightest}")
