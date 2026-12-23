"""
The camera window: what the pupil camera sees (`camera`), Live while the
camera is set up, and the frames being recorded during a recording.

The recorder tab opens it ("Open camera"), which opens the camera and starts
Live; with the window open, Start records the camera with the file. Closed
before Start, the camera is let go and the recording has none. Closed while
recording, it asks whether to keep recording (the window only hides, and
opens again as it was) or to stop the camera (the file goes on without it).

The bar on top: Live (play and pause), zoom in and out, the whole image,
the two modes of a drag (pan, or draw the ROI), clearing the ROI, fitting
the ROI in the window, and the exposure. The ROI and the exposure are what
a recording uses, and the only camera settings changed here (the rest is the
camera configuration of the rig); both are fixed while recording. The ROI
is drawn on the whole sensor, which Live shows; the window opens without
one (the whole sensor is recorded then), and fitting it only changes the
view. The image shows as its video will have it (8 bits,
`camera_video.to_8bit`), with its brightest pixel under it. The wheel zooms
at the pointer.
"""

from __future__ import annotations

import math
import threading

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QLabel,
    QMessageBox,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..camera_video import to_8bit
from ..utils import logger
from . import style
from .camera import Camera
from .canvas import COLORS, MAX_ZOOM, ZOOM_STEP, CellCanvas
from .symbols import icon

FRAME_MS = 33  # how often the image is drawn again
EXPOSURE_RANGE_MS = (0.05, 1000.0)
WINDOW_PX = (820, 700)  # the size it opens at

# The ROI over the image: its color, the line width (screen points, whole
# and even, so every side comes out as wide on any screen), and the smallest
# side one can have (pixels)
ROI_COLOR = COLORS["image"]
ROI_PX = 2
MIN_ROI_SIDE = 8

# What to do with the camera when the window closes during a recording
KEEP, STOP = "keep", "stop"

# The tools of the bar: what each does, and its key
TOOLS = {
    "play": ("Live view", "Space"),
    "zoom-in": ("Zoom in", "+"),
    "zoom-out": ("Zoom out", "-"),
    "fit": ("Show whole image", "0"),
    "pan": ("Drag to pan", "H"),
    "draw-roi": ("Drag to draw the ROI", "R"),
    "reset-roi": ("Clear the ROI (record the whole sensor)", "Backspace"),
    "fit-roi": ("Fit to ROI", "F"),
}


class CameraCanvas(CellCanvas):
    """
    `CellCanvas` with the ROI drawn over the image (`roi`, in pixels, or
    `None`), and a drag that draws a new one instead of panning while
    `drawing`: `roi_drawn(x, y, width, height)` gives it, in whole pixels,
    within the image, at least `MIN_ROI_SIDE` a side (a smaller one is
    taken for a click and left out).
    """

    roi_drawn = Signal(int, int, int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.roi: None | QRectF = None
        self.drawing = False
        self._start: None | QPointF = None
        self._rubber: None | QRectF = None  # the ROI being drawn

    def set_drawing(self, drawing: bool) -> None:
        self.drawing = drawing
        self.setCursor(
            Qt.CursorShape.CrossCursor if drawing else Qt.CursorShape.ArrowCursor
        )

    def zoom_by(self, factor: float) -> None:
        """Zoom in (`factor` above 1) or out around the middle of the view."""
        self.zoom = min(max(self.zoom * factor, 1.0), MAX_ZOOM)
        self._clamp()

    def look_at(self, rect: QRectF) -> None:
        """Show `rect` (pixels) as large as it fits, in the middle."""
        if self.image is None or rect.isEmpty():
            return

        width, height = self.image.width(), self.image.height()
        self.zoom = min(
            max(min(width / rect.width(), height / rect.height()), 1.0), MAX_ZOOM
        )
        self.center = QPointF(rect.center().x() / width, rect.center().y() / height)
        self._clamp()

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if not self.drawing:
            super().mousePressEvent(event)
            return

        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.image_point(event.position()) is not None
        ):
            self._start = self._pixel(event.position())
            self._rubber = QRectF(self._start, self._start)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if not self.drawing:
            super().mouseMoveEvent(event)
            return

        if self._start is not None:
            self._rubber = QRectF(self._start, self._pixel(event.position()))
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if not self.drawing:
            super().mouseReleaseEvent(event)
            return

        if self._start is None:
            return

        rect = QRectF(self._start, self._pixel(event.position())).normalized()
        self._start = self._rubber = None
        left, top = math.floor(rect.left()), math.floor(rect.top())
        right, bottom = math.ceil(rect.right()), math.ceil(rect.bottom())

        if min(right - left, bottom - top) >= MIN_ROI_SIDE:
            self.roi_drawn.emit(left, top, right - left, bottom - top)

        self.update()

    def _pixel(self, position: QPointF) -> QPointF:
        """Where a canvas point is on the image, held within it."""
        target, source = self.target_rect(), self.source_rect()
        x = source.x() + (position.x() - target.x()) / target.width() * source.width()
        y = source.y() + (position.y() - target.y()) / target.height() * source.height()

        return QPointF(
            min(max(x, 0.0), float(self.image.width())),
            min(max(y, 0.0), float(self.image.height())),
        )

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        super().paintEvent(event)

        if self.image is None:
            return

        painter = QPainter(self)
        painter.setClipRect(self.target_rect())

        for rect, dashed in ((self.roi, False), (self._rubber, True)):
            if rect is None:
                continue

            rect = rect.normalized()
            corner = self.canvas_point(rect.top(), rect.left())
            far = self.canvas_point(rect.bottom(), rect.right())

            # On whole screen points: a line between two of them comes out
            # wider on one side than on the others
            left, top = round(corner.x()), round(corner.y())
            shown = QRectF(left, top, round(far.x()) - left, round(far.y()) - top)
            pen = QPen(QColor(ROI_COLOR), ROI_PX)

            if dashed:
                pen.setDashPattern([4, 3])

            painter.setPen(pen)
            painter.drawRect(shown)

        painter.end()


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
        layout.addWidget(self._toolbar())

        self.canvas = CameraCanvas()
        self.canvas.message = "opening the camera"
        self.canvas.roi_drawn.connect(self._roi_drawn)
        layout.addWidget(self.canvas, stretch=1)
        self.line = QLabel("")
        layout.addWidget(self.line)

        self.timer = QTimer(self)
        self.timer.setInterval(FRAME_MS)
        self.timer.timeout.connect(self._refresh)
        self.opened.connect(self._opened)
        self._set_controls()
        self.resize(*WINDOW_PX)

    def _toolbar(self) -> QToolBar:
        bar = QToolBar("Camera")
        bar.setMovable(False)
        bar.setIconSize(QSize(style.BAR_ICON_PX, style.BAR_ICON_PX))
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.play = self._action(bar, "play", self._toggle_live)
        bar.addSeparator()
        self._action(bar, "zoom-in", lambda: self.canvas.zoom_by(ZOOM_STEP))
        self._action(bar, "zoom-out", lambda: self.canvas.zoom_by(1 / ZOOM_STEP))
        self._action(bar, "fit", self.canvas_fit)
        bar.addSeparator()

        # A drag pans or draws the ROI, one at a time
        self.modes = QActionGroup(self)
        self.pan = self._action(bar, "pan", lambda: self._set_drawing(False))
        self.draw = self._action(bar, "draw-roi", lambda: self._set_drawing(True))

        for action in (self.pan, self.draw):
            action.setCheckable(True)
            self.modes.addAction(action)

        self.pan.setChecked(True)
        self.reset_roi = self._action(bar, "reset-roi", self.clear_roi)
        self.fit_roi = self._action(bar, "fit-roi", self._fit_roi)
        bar.addSeparator()

        bar.addWidget(QLabel(" Exposure "))
        self.exposure = QDoubleSpinBox()
        self.exposure.setRange(*EXPOSURE_RANGE_MS)
        self.exposure.setDecimals(2)
        self.exposure.setSuffix(" ms")
        self.exposure.setValue(self.camera.exposure_ms or 10.0)
        self.exposure.setKeyboardTracking(False)  # a value once typed
        self.exposure.valueChanged.connect(self._exposure_changed)
        bar.addWidget(self.exposure)

        return bar

    def _action(self, bar: QToolBar, name: str, then) -> QAction:
        """A bar button doing `then`, its icon, tooltip and key in `TOOLS`."""
        title, key = TOOLS[name]
        action = QAction(icon(name), title, self)
        action.setToolTip(f"{title} ({key})")
        action.setShortcut(key)
        action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        action.triggered.connect(lambda _=False: then())
        bar.addAction(action)
        button = bar.widgetForAction(action)

        if isinstance(button, QToolButton):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        return action

    # ----------------------------------------------------------------- #
    # Opening and closing
    # ----------------------------------------------------------------- #

    def start(self) -> None:
        """Open the camera (in the background), then start Live, no ROI."""
        self.ready = False
        self.clear_roi()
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

        if recording:
            self.pan.setChecked(True)
            self._set_drawing(False)

        self._set_controls()
        self.line.setText("recording" if recording else "paused")

    def _toggle_live(self) -> None:
        if self.ready and not self.recording:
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
        live = free and self.camera.live
        self.play.setEnabled(free)
        self.play.setIcon(icon("pause" if live else "play"))
        self.play.setText("Pause Live view" if live else "Live view")
        self.play.setToolTip(f"{self.play.text()} ({TOOLS['play'][1]})")
        self.exposure.setEnabled(free)

        # The ROI is drawn on the whole sensor, which a recording does not show
        for action in (self.draw, self.reset_roi):
            action.setEnabled(free)

        self.fit_roi.setEnabled(free and self.canvas.roi is not None)

    # ----------------------------------------------------------------- #
    # The ROI and the view
    # ----------------------------------------------------------------- #

    def _set_drawing(self, drawing: bool) -> None:
        self.canvas.set_drawing(drawing and not self.recording)

    def _roi_drawn(self, x: int, y: int, width: int, height: int) -> None:
        self.camera.roi = (x, y, width, height)
        self.canvas.roi = QRectF(x, y, width, height)
        self.canvas.update()
        self._set_controls()

    def clear_roi(self) -> None:
        """No ROI: a recording takes the whole sensor."""
        self.camera.roi = None
        self.canvas.roi = None
        self.canvas.update()
        self._set_controls()

    def canvas_fit(self) -> None:
        self.canvas.fit()

    def _fit_roi(self) -> None:
        if self.canvas.roi is not None:
            self.canvas.look_at(self.canvas.roi)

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

        # The ROI belongs to the whole sensor, not to the recorded frames
        self.canvas.roi = (
            None
            if self.recording or self.camera.roi is None
            else QRectF(*self.camera.roi)
        )
        brightest = f"brightest {int(image.max())} of 255"

        if self.recording:
            frames = self.camera.frames_saved
            self.line.setText(f"recording, {frames} frames, {brightest}")
        else:
            self.line.setText(f"Live, {brightest}")
