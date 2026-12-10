"""
The mean image of a group on the screen, with outlines over it, as the ROI
curation window shows it (`curation_window`): `CellCanvas`, zoomed by the
wheel at the pointer, panned by a drag, and clicked.

The image shows as the survey viewer shows it: linear between two
percentiles (`levels16`), then raised to a gamma and times a brightness
(`gray8`). The outlines run along the edges of the pixels (`outline`).
"""

from __future__ import annotations

import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QTransform,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

# The mean image on the screen: linear between these percentiles
LOW_PERCENT, HIGH_PERCENT = 0.1, 99.95

ZOOM_STEP = 1.25
MAX_ZOOM = 32.0
DRAG_PX = 4  # a press that moves less than this is a click
CROSS_PX = 8  # the seed of a selected cell with no pixels left

# The outlines, on the dark image in either theme (the colors of the survey
# viewer)
OUTLINE_PX = 1.4
COLORS = {
    "cellpose": "#3fd8ec",
    "resized": "#ff72dc",
    "added": "#7dff6b",
    "image": "#ffb13b",
    "rejected": "#ff5b61",
    "excluded": "#8e9a95",
    "dropped": "#b392f0",
    "selected": "#ffffff",
}


def outline(pixels: np.ndarray, width: int) -> tuple[QPainterPath, QRectF]:
    """
    The outline of the pixels `pixels` (indices into an image `width` wide)
    along the edges of the pixels, as lines in image units (pixel `(y, x)`
    spans `x` to `x + 1` and `y` to `y + 1`), and the box around it.
    """
    ys, xs = np.divmod(np.asarray(pixels, np.int64), width)
    top, left = int(ys.min()), int(xs.min())

    # One pixel of room all round, so every edge is between two cells of it
    inside = np.zeros((int(ys.max()) - top + 3, int(xs.max()) - left + 3), bool)
    inside[ys - top + 1, xs - left + 1] = True
    path = QPainterPath()

    # Edges between a row and the next (horizontal), joined into runs
    across = inside[1:] != inside[:-1]

    for row, start, end in _runs(across):
        y = top + row
        path.moveTo(left + start - 1, y)
        path.lineTo(left + end - 1, y)

    # Edges between a column and the next (vertical)
    down = (inside[:, 1:] != inside[:, :-1]).T

    for column, start, end in _runs(down):
        x = left + column
        path.moveTo(x, top + start - 1)
        path.lineTo(x, top + end - 1)

    box = QRectF(left, top, inside.shape[1] - 2, inside.shape[0] - 2)

    return path, box


def _runs(lines: np.ndarray) -> list[tuple[int, int, int]]:
    """The runs of `True` along each row of `lines`: `(row, start, end)`."""
    padded = np.zeros((lines.shape[0], lines.shape[1] + 2), np.int8)
    padded[:, 1:-1] = lines
    steps = np.diff(padded, axis=1)
    starts = np.argwhere(steps == 1)
    ends = np.argwhere(steps == -1)

    return [(int(r), int(s), int(e)) for (r, s), (_, e) in zip(starts, ends)]


def levels16(image: np.ndarray) -> np.ndarray:
    """
    `image` on 16 bits, between its `LOW_PERCENT` and `HIGH_PERCENT`
    percentiles (what the screen shows of it), for `gray8`.
    """
    black, white = np.percentile(image, [LOW_PERCENT, HIGH_PERCENT])
    span = max(float(white) - float(black), 1e-12)
    scaled = np.clip((image - black) / span, 0.0, 1.0)

    return (scaled * 65535 + 0.5).astype(np.uint16)


def gray8(levels: np.ndarray, gamma: float, brightness: float) -> np.ndarray:
    """The 16-bit `levels` shown: raised to `gamma`, times `brightness`."""
    ramp = np.linspace(0.0, 1.0, 65536) ** gamma * brightness
    table = np.clip(ramp * 255 + 0.5, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(table[levels])


class CellCanvas(QWidget):
    """
    The mean image and the outlines on it. The wheel zooms at the pointer
    and a drag pans; `clicked(row, column)` gives the pixel clicked.
    `shapes` are what is drawn over the image: `(outline, box, kind)`, in
    image units, with `kind` one of `COLORS`, `-dashed` added for a dashed
    line (or another kind, with its own pens: `_pens`); `overlay`, an image
    as large, between the two; `cross` the pixel the selected cell grows
    from, when it has no pixels; `message` shows while there is no image.
    `viewed` fires when the part of the image shown changes (a zoom, a pan,
    a new size). Without `image_shown`, black stands in for the image.
    """

    clicked = Signal(int, int)
    viewed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image: None | QImage = None
        self.zoom = 1.0
        self.center = QPointF(0.5, 0.5)
        self.shapes: list[tuple[QPainterPath, QRectF, str]] = []
        self.overlay: None | QImage = None
        self.cross: None | tuple[int, int] = None
        self.outlines = True
        self.image_shown = True
        self.message = ""
        self._press: None | QPointF = None
        self._dragged = False
        self.setMinimumSize(320, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    def set_image(self, gray: np.ndarray) -> None:
        height, width = gray.shape
        self.image = QImage(
            gray.data, width, height, width, QImage.Format.Format_Grayscale8
        ).copy()  # the array goes away
        self.update()

    def fit(self) -> None:
        self.zoom = 1.0
        self.center = QPointF(0.5, 0.5)
        self.update()
        self.viewed.emit()

    def source_rect(self) -> QRectF:
        """
        The part of the image shown, at the zoom and center. Zoomed in, it
        widens (or heightens) to the shape of the canvas, as far as the image
        goes, so the canvas is filled.
        """
        if self.image is None:
            return QRectF()

        width, height = self.image.width(), self.image.height()
        w, h = width / self.zoom, height / self.zoom

        if self.zoom > 1 and self.width() > 0 and self.height() > 0:
            shape = self.width() / self.height()

            if w / h < shape:
                w = min(width, h * shape)
            else:
                h = min(height, w / shape)

        x = min(max(self.center.x() * width - w / 2, 0), width - w)
        y = min(max(self.center.y() * height - h / 2, 0), height - h)

        return QRectF(x, y, w, h)

    def target_rect(self) -> QRectF:
        """Where the image goes in the canvas: as large as fits, in shape."""
        inner, source = QRectF(self.rect()), self.source_rect()

        if source.isEmpty() or inner.isEmpty():
            return inner

        scale = min(inner.width() / source.width(), inner.height() / source.height())
        w, h = source.width() * scale, source.height() * scale

        return QRectF(
            inner.x() + (inner.width() - w) / 2,
            inner.y() + (inner.height() - h) / 2,
            w,
            h,
        )

    def image_point(self, position: QPointF) -> None | QPointF:
        """Where a canvas point is on the image (in pixels), if on it."""
        target, source = self.target_rect(), self.source_rect()

        if self.image is None or not target.contains(position):
            return None

        return QPointF(
            source.x() + (position.x() - target.x()) / target.width() * source.width(),
            source.y()
            + (position.y() - target.y()) / target.height() * source.height(),
        )

    def canvas_point(self, row: float, column: float) -> QPointF:
        """Where a point of the image (in pixels) is on the canvas."""
        target, source = self.target_rect(), self.source_rect()

        return QPointF(
            target.x() + (column - source.x()) / source.width() * target.width(),
            target.y() + (row - source.y()) / source.height() * target.height(),
        )

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0))

        if self.image is None:
            painter.setPen(QColor(220, 220, 220))
            painter.drawText(
                QRectF(self.rect()).adjusted(24, 24, -24, -24),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self.message,
            )
            painter.end()
            return

        target, source = self.target_rect(), self.source_rect()
        scale = target.width() / source.width()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, scale < 1)

        if self.image_shown:
            painter.drawImage(target, self.image, source)

        if self.outlines:
            if self.overlay is not None:
                painter.drawImage(target, self.overlay, source)

            painter.save()
            painter.setClipRect(target)
            painter.setTransform(
                QTransform(
                    scale,
                    0,
                    0,
                    target.height() / source.height(),
                    target.x() - source.x() * scale,
                    target.y() - source.y() * target.height() / source.height(),
                )
            )

            pens: dict[str, list[QPen]] = {}

            for path, box, kind in self.shapes:
                if box.intersects(source):
                    if kind not in pens:
                        pens[kind] = self._pens(kind, scale)

                    for pen in pens[kind]:
                        painter.setPen(pen)
                        painter.drawPath(path)

            painter.restore()

            if self.cross is not None:
                at = self.canvas_point(self.cross[0] + 0.5, self.cross[1] + 0.5)
                painter.setPen(QPen(QColor(COLORS["selected"]), OUTLINE_PX * 1.8))
                painter.drawLine(at - QPointF(CROSS_PX, 0), at + QPointF(CROSS_PX, 0))
                painter.drawLine(at - QPointF(0, CROSS_PX), at + QPointF(0, CROSS_PX))

        painter.end()

    def _pens(self, kind: str, scale: float) -> list[QPen]:
        """The pens an outline of `kind` is drawn with, in turn (`_pen`)."""
        return [self._pen(kind, scale)]

    @staticmethod
    def _pen(kind: str, scale: float) -> QPen:
        """
        The pen of the outlines of `kind`, in image units at `scale` (screen
        points per pixel): as wide at every zoom and on every screen (a
        cosmetic pen would be thinner on a high-density one).
        """
        name, _, dashed = kind.partition("-")
        width = OUTLINE_PX * (1.8 if name == "selected" else 1.0) / scale
        pen = QPen(QColor(COLORS[name]), width)

        if dashed:
            pen.setDashPattern([3, 2])  # in widths

        return pen

    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        at = self.image_point(event.position())

        if at is None or not event.angleDelta().y():
            return

        step = ZOOM_STEP if event.angleDelta().y() > 0 else 1 / ZOOM_STEP
        old, new = self.zoom, min(max(self.zoom * step, 1.0), MAX_ZOOM)
        point = QPointF(at.x() / self.image.width(), at.y() / self.image.height())

        # The point under the pointer stays under it
        c = self.center
        self.center = QPointF(
            point.x() + (c.x() - point.x()) * old / new,
            point.y() + (c.y() - point.y()) * old / new,
        )
        self.zoom = new
        self._clamp()
        event.accept()

    def _clamp(self) -> None:
        half = 0.5 / self.zoom
        c = self.center
        self.center = QPointF(
            min(max(c.x(), half), 1 - half), min(max(c.y(), half), 1 - half)
        )
        self.update()
        self.viewed.emit()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        super().resizeEvent(event)
        self.viewed.emit()

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if event.button() == Qt.MouseButton.LeftButton:
            self._press = event.position()
            self._dragged = False

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if self._press is None or self.image is None:
            return

        moved = event.position() - self._press

        if abs(moved.x()) + abs(moved.y()) < DRAG_PX and not self._dragged:
            return

        self._dragged = True
        self._press = event.position()
        target, source = self.target_rect(), self.source_rect()

        if target.width() and target.height():
            self.center = self.center - QPointF(
                moved.x() / target.width() * source.width() / self.image.width(),
                moved.y() / target.height() * source.height() / self.image.height(),
            )
            self._clamp()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if self._press is not None and not self._dragged:
            at = self.image_point(event.position())

            if at is not None:
                row = min(int(at.y()), self.image.height() - 1)
                column = min(int(at.x()), self.image.width() - 1)
                self.clicked.emit(row, column)

        self._press = None
        self._dragged = False
