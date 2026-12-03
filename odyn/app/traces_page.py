"""
The trace page of the ROI curation window (`curation_window`): what the
ROIs of a group do, from the newest ROI traces file of the group
(`Group.save_roi_traces`), read from the share without the database
(`RoiTraces.read`).

Above, the trials shown and how: the condition (the program of the trials:
before or after anesthesia, as the experiments so far are), the odor, the
measure, and how much of the neuropil around each ROI is taken out (a in
F - a Fneu, 0.7 at first, as suite2p does). Each trial is measured against
its own frames before the odor: its difference from their mean (ΔF), or
that in units of how much they vary (z-score). Then the trials are averaged.

- **The map**: the mean image the ROIs were curated on, each ROI filled
  with the color of its response (its mean while the odor is on), and the
  selected ROIs outlined in their colors, with their neuropil.
- **The heatmap**: every ROI over time, the most excited at the top and the
  most inhibited at the bottom, with two strips at its left (the area of
  each ROI, and how much brighter it is than its neuropil). Its colors are
  those of the map: gray at 0, red above, and blue below, as far as the
  responses to every odor in every condition go, so all of them compare.
- **The plots**, of the selected ROIs over time: the measure (the mean of
  the trials, and each trial lighter), F, Fneu, and F - a Fneu (means),
  and the wheel speed in those trials. Past eight ROIs (more than there are
  colors), every ROI is gray and their mean is drawn over them.

A click on a ROI, on the map or the heatmap, selects it (again: lets it
go), and Shift adds it or takes it away; Select all and Clear selection
are on the bar of the window. The wheel zooms the map and a drag pans it.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile

from PySide6.QtCore import (
    QPointF,
    QRectF,
    QSignalBlocker,
    QSize,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QSplitter,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ..groups import NEUROPIL_FACTOR, RoiTraces, neuropil_masks
from ..segmentation import read_curated
from . import style
from .canvas import OUTLINE_PX, CellCanvas, gray8, levels16, outline

# The experiments so far: odors presented passively, before and after
# anesthesia, a program each. One program is one condition, and more than
# two are each their own
TWO_CONDITIONS = ("Pre-anesthesia", "Post-anesthesia")
ALL_TRIALS = "All trials"

# The measures, each trial against its frames before the odor
MEASURES = ("z-score", "ΔF")

# The slider of a, in F - a Fneu, from 0 to 1 in these steps
NEUROPIL_STEP = 0.05

# How far the colors go: this percentile of the size of the responses, to
# every odor in every condition, rounded up to one of these times a power of
# 10
LIMIT_PERCENT = 99.0
ROUND_STEPS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)

# The responses, on black: gray at 0, lighter and redder above it and bluer
# below, each arm one hue, its lightness (OKLab) rising evenly from the
# middle to the end of the arm, where the limit is
MIDDLE = "#383838"
COLOR_STEPS = 257  # odd, so 0 has a step of its own
ABOVE = ("#5e3f3e", "#7d4947", "#9b5452", "#b8605e", "#d66c6a", "#f47977", "#ff9591")
BELOW = ("#3a4a5d", "#415c7c", "#486e9b", "#5180b9", "#5a93d7", "#64a7f6", "#83bbff")

# The strips, gray from their lowest to their highest
STRIP_LOW, STRIP_HIGH = "#383838", "#e6e6e6"

# The selected ROIs, each with the first color free as it is selected: on
# the window, in its theme, and on the black of the map and the heatmap
SLOTS = {
    "light": (
        "#257de0",
        "#f47230",
        "#00b894",
        "#f2a600",
        "#ee7fac",
        "#008a17",
        "#6a4ce2",
        "#ec4647",
    ),
    "dark": (
        "#338ced",
        "#e76624",
        "#00a888",
        "#d28e05",
        "#e24d8b",
        "#0aac23",
        "#9887ef",
        "#eb6263",
    ),
}
MANY = "#ffffff"  # the outlines of the selected ROIs past the colors

# Over the image (of 255): the ROIs, and the neuropil of those selected
FILL_ALPHA = 200
NEUROPIL_ALPHA = 120

# The lines of the plots: the trials, lighter; F dashed and Fneu dotted
# (in widths of the line)
TRIAL_ALPHA = 80
DASHED = (4.0, 3.0)
DOTTED = (0.01, 2.5)

OLD_TRACES = (
    "These traces were saved by an older version, without the programs and "
    "the wheel speed. The cluster saves them again: python -m odyn.cluster "
    "<main folder> traces --stale --submit"
)
NO_TRACES = (
    "No traces for this group yet. The cluster saves them after ROIs are "
    "submitted; by hand: python -m odyn.cluster <main folder> traces --group "
    "{group_id}"
)


# --------------------------------------------------------------------------- #
# What is shown
# --------------------------------------------------------------------------- #


def conditions(traces: RoiTraces) -> list[tuple[str, np.ndarray]]:
    """
    The conditions of the trials of `traces`, each a name and which of its
    acquisitions are in it (a mask): the programs, in the order they ran,
    named as `TWO_CONDITIONS` says.
    """
    ran = traces.acquisitions["program_id"].to_numpy(float, na_value=np.nan)
    programs = traces.programs

    if programs is not None:
        programs = programs.sort_values("program_start")

    order = [] if programs is None else [p for p in programs.index if (ran == p).any()]

    if len(order) < 2:
        return [(ALL_TRIALS, np.ones(len(ran), bool))]

    if len(order) == 2:
        names = TWO_CONDITIONS
    else:
        names = tuple(f"Program {number}" for number in range(1, len(order) + 1))

    return [(name, ran == program) for name, program in zip(names, order)]


def odor_trials(traces: RoiTraces, among: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """
    The odors of the acquisitions of `traces` in `among` (a mask), by name
    (case aside), each with which acquisitions are its trials (indices);
    acquisitions with no odor are left out.
    """
    odors = traces.acquisitions["odor"].to_numpy(object)
    names = sorted({odor for odor in odors[among] if odor}, key=str.casefold)

    return [(name, np.flatnonzero(among & (odors == name))) for name in names]


def trial_signals(traces: RoiTraces, measure: str, neuropil: float) -> np.ndarray:
    """
    Every trial of `traces` as `measure` shows it, acquisition x frame x ROI,
    once `neuropil` of Fneu is taken out of F (`RoiTraces.corrected`): its
    difference from its mean before the odor (ΔF), or that in units of how
    much it varies then (z-score, `RoiTraces.z_scores`).
    """
    if measure == "z-score":
        return traces.z_scores(neuropil=neuropil)

    signal = traces.corrected(neuropil)

    return signal - signal[:, traces.times < 0, :].mean(axis=1, keepdims=True)


def odor_window(traces: RoiTraces, trials: np.ndarray) -> tuple[float, float]:
    """When the odor is on in `trials`, in seconds (its end, their median)."""
    return 0.0, float(np.nanmedian(traces.odor_off[trials]))


def responses(
    means: np.ndarray, times: np.ndarray, window: tuple[float, float]
) -> np.ndarray:
    """The mean of each ROI (column of `means`) while the odor is on."""
    on = (times >= window[0]) & (times <= window[1])

    return means[on].mean(axis=0)


def color_limit(
    traces: RoiTraces, signals: np.ndarray, groups: list[np.ndarray]
) -> float:
    """
    How far from 0 the colors go for `signals` (`trial_signals` of
    `traces`): the `LIMIT_PERCENT` percentile of the size of the responses
    of every ROI to each group of trials of `groups` (every odor in every
    condition, so they compare), rounded up (`rounded_up`).
    """
    sizes = []

    for trials in groups:
        window = odor_window(traces, trials)
        means = signals[trials].mean(axis=0)
        sizes.append(np.abs(responses(means, traces.times, window)))

    joined = np.concatenate([np.zeros(0), *sizes])
    joined = joined[np.isfinite(joined)]

    if not joined.size:
        return 1.0

    return rounded_up(float(np.percentile(joined, LIMIT_PERCENT)))


def rounded_up(value: float) -> float:
    """`value` rounded up to one of `ROUND_STEPS` times a power of 10."""
    if not value > 0:
        return 1.0

    power = 10.0 ** math.floor(math.log10(value))

    return next(
        step * power for step in ROUND_STEPS if step * power >= value * (1 - 1e-9)
    )


def strips(traces: RoiTraces) -> list[tuple[str, np.ndarray, str]]:
    """
    What the strips beside the heatmap show of each ROI, by name, with how
    to write it: its area, and its brightness over that of its neuropil
    (their means over every frame).
    """
    shown = []

    if traces.rois is not None and "area_um2" in traces.rois.columns:
        areas = traces.rois.set_index("label")["area_um2"].reindex(traces.roi_labels)
        shown.append(("Area", areas.to_numpy(float), "µm²"))

    if traces.Fneu is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = traces.F.mean(axis=(0, 1)) / traces.Fneu.mean(axis=(0, 1))

        shown.append(("F/Fneu", ratio.astype(float), ""))

    return shown


@lru_cache(maxsize=None)
def _diverging_table() -> np.ndarray:
    """The colors of `diverging` from -1 to 1 (RGB), 0 the middle one."""
    anchors = [*reversed(BELOW), MIDDLE, *ABOVE]
    rgb = np.array([QColor(color).getRgb()[:3] for color in anchors], float)
    at = np.linspace(-1, 1, len(anchors))
    steps = np.linspace(-1, 1, COLOR_STEPS)
    table = np.stack([np.interp(steps, at, rgb[:, i]) for i in range(3)], axis=1)

    return np.round(table).astype(np.uint8)


def diverging(values: np.ndarray, limit: float) -> np.ndarray:
    """
    The colors of `values` (RGB, on a last axis): gray at 0, to the ends of
    the arms at `limit` and past it, and black where there is no value.
    """
    values = np.asarray(values, float)
    known = np.isfinite(values)
    share = np.clip((np.where(known, values, 0) / limit + 1) / 2, 0, 1)
    where = share * (COLOR_STEPS - 1)
    colors = _diverging_table()[np.rint(where).astype(np.intp)]
    colors[~known] = 0

    return colors


def grays(values: np.ndarray) -> np.ndarray:
    """
    `values` as grays (RGB, on a last axis), from `STRIP_LOW` at their 2nd
    percentile to `STRIP_HIGH` at their 98th; black where there is none.
    """
    values = np.asarray(values, float)
    known = np.isfinite(values)
    low, high = np.percentile(values[known], [2, 98]) if known.any() else (0, 1)
    share = np.clip((np.where(known, values, low) - low) / ((high - low) or 1), 0, 1)
    dark, light = QColor(STRIP_LOW).red(), QColor(STRIP_HIGH).red()
    level = np.round(dark + share * (light - dark)).astype(np.uint8)
    colors = np.repeat(level[..., None], 3, axis=-1)
    colors[~known] = 0

    return colors


def _number(value: float) -> str:
    """A value on an axis or a bar: whole from 1000, else 3 digits."""
    text = f"{value:.0f}" if abs(value) >= 1000 else f"{value:.3g}"

    return text.replace("-", "−")


def _pen(color, width: float, alpha: int = 255, dashes=None) -> QPen:
    """A pen of `color` (with `alpha`), dashed as `dashes` says, or solid."""
    color = QColor(color)
    color.setAlpha(alpha)
    pen = QPen(color, width)

    if dashes:
        pen.setDashPattern(list(dashes))
        pen.setCapStyle(
            Qt.PenCapStyle.RoundCap if dashes == DOTTED else Qt.PenCapStyle.FlatCap
        )

    return pen


def _rgb_image(colors: np.ndarray) -> QImage:
    """An image of `colors` (rows x columns x RGB)."""
    colors = np.ascontiguousarray(colors, np.uint8)
    height, width = colors.shape[:2]

    return QImage(
        colors.data, width, height, width * 3, QImage.Format.Format_RGB888
    ).copy()  # the array goes away


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #


def load(path: Path, main_folder: Path, mean: Path) -> dict:
    """
    The traces in `path` and what the page needs of the ROIs they are of,
    from their mask in `main_folder`: which ROI each pixel is in (1 + its
    column in `F`, 0 for none), the pixels of each and of its neuropil, the
    mean image they were curated on (`mean` if the mask does not name it),
    and what the mask says of them. The neuropil is found again as the
    traces say it was (`neuropil_masks`), and left out of a ROI where that
    finds another number of pixels than the traces had (as another version
    would). Raises `ValueError` for traces saved by an older version
    (`OLD_TRACES`).
    """
    traces = RoiTraces.read(path)

    if traces.version < 2:
        raise ValueError(OLD_TRACES)

    curated, about = read_curated(Path(main_folder) / traces.mask_path)
    labels = curated.labels
    column = np.zeros(int(labels.max(initial=0)) + 1, np.int32)
    column[traces.roi_labels] = np.arange(1, len(traces.roi_labels) + 1)
    where = column[labels]

    flat = where.ravel()
    order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[order], np.arange(1, len(traces.roi_labels) + 2))
    pixels = [order[a:b] for a, b in zip(bounds[:-1], bounds[1:])]

    settings = traces.neuropil
    neuropils = neuropil_masks(
        labels,
        traces.roi_labels,
        curated.cells,
        gap=settings["gap_um"],
        area=settings["area_um2"],
        sampling=tuple(settings["um_per_px"]),
    )

    if traces.rois is not None and "neuropil_pixels" in traces.rois.columns:
        counts = traces.rois.set_index("label")["neuropil_pixels"]
        had = counts.reindex(traces.roi_labels).to_numpy()
        neuropils = [
            pixels if len(pixels) == count else pixels[:0]
            for pixels, count in zip(neuropils, had)
        ]

    if about.get("mean_path"):
        mean = Path(main_folder) / about["mean_path"]

    return {
        "traces": traces,
        "where": where,
        "pixels": pixels,
        "neuropils": neuropils,
        "levels": levels16(np.asarray(tifffile.imread(mean), np.float32)),
        "about": about,
    }


class _Loader(QThread):
    """Runs `load` on its own thread; `loaded` gets a dict or a problem."""

    loaded = Signal(object)

    def __init__(self, path: Path, main_folder: Path, mean: Path, parent=None):
        super().__init__(parent)
        self.arguments = (path, main_folder, mean)

    def run(self) -> None:  # noqa: D102 (Qt's)
        try:
            self.loaded.emit(load(*self.arguments))
        except ValueError as error:
            self.loaded.emit(str(error))
        except FileNotFoundError as error:
            self.loaded.emit(f"Could not find {error.filename or error}")
        except Exception as error:
            self.loaded.emit(
                f"Could not read the traces: {type(error).__name__}: {error}"
            )


# --------------------------------------------------------------------------- #
# The map
# --------------------------------------------------------------------------- #


class TraceCanvas(CellCanvas):
    """
    The map: the canvas of the curation (`CellCanvas`), the ROIs filled in
    its `overlay`, and the selected outlined in `colors` (by kind) over a
    dark ring, so they show on any fill (thin and with none past the
    colors, `many`). `modifiers` are those of the last click.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.colors: dict[str, QColor] = {}
        self.modifiers = Qt.KeyboardModifier.NoModifier

    def _pens(self, kind: str, scale: float) -> list[QPen]:
        if kind == "many":  # thin, so the fills still show
            return [QPen(self.colors[kind], OUTLINE_PX / scale)]

        width = OUTLINE_PX * 1.8 / scale

        return [QPen(QColor(0, 0, 0, 200), width * 2.4), QPen(self.colors[kind], width)]

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.modifiers = event.modifiers()
        super().mouseReleaseEvent(event)


# --------------------------------------------------------------------------- #
# The heatmap
# --------------------------------------------------------------------------- #


class ResponseHeatmap(QWidget):
    """
    Every ROI over time, a row each in the order given, with the strips at
    its left (`strips`, each named above it), the color bar at its right,
    and lines where the odor starts and stops. The selected ROIs are marked
    at the left of their rows (`marks`). A click on a row picks its ROI
    (`picked(roi, shift)`), and hovering it says what it is.
    """

    picked = Signal(int, bool)

    HEADER_PX = 58  # the names of the strips, upright
    STRIP_PX = 12
    GAP_PX = 3
    MARK_PX = 6
    BAR_PX = 12
    AXIS_PX = 22

    def __init__(self, parent=None):
        super().__init__(parent)
        self.values: None | np.ndarray = None  # frame x ROI
        self.order = np.zeros(0, int)
        self.limit = 1.0
        self.times = np.zeros(0)
        self.window = (0.0, 0.0)
        self.response = np.zeros(0)
        self.labels = np.zeros(0, int)
        self.strips: list[tuple[str, np.ndarray, str]] = []
        self.measure = ""
        self.marks: dict[int, QColor] = {}
        self._image: None | QImage = None
        self._strip_images: list[QImage] = []
        self._bar: None | QImage = None
        self.setMouseTracking(True)
        self.setMinimumWidth(240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_data(
        self,
        values: np.ndarray,
        order: np.ndarray,
        limit: float,
        times: np.ndarray,
        window: tuple[float, float],
        response: np.ndarray,
        labels: np.ndarray,
        shown_strips: list[tuple[str, np.ndarray, str]],
        measure: str,
    ) -> None:
        self.values, self.order, self.limit = values, order, limit
        self.times, self.window, self.response = times, window, response
        self.labels, self.strips, self.measure = labels, shown_strips, measure
        self._image = _rgb_image(diverging(values[:, order].T, limit))
        self._strip_images = [
            _rgb_image(grays(strip[order])[:, None, :]) for _, strip, _ in shown_strips
        ]
        steps = np.linspace(limit, -limit, COLOR_STEPS)[:, None]
        self._bar = _rgb_image(diverging(steps, limit))
        self.update()

    def set_marks(self, marks: dict[int, QColor]) -> None:
        self.marks = marks
        self.update()

    def _areas(self) -> tuple[list[QRectF], QRectF, QRectF, QRectF]:
        """Where the strips, the marks, the heatmap, and the color bar are."""
        metrics = QFontMetricsF(self.font())
        top = self.HEADER_PX
        height = max(1.0, self.height() - top - self.AXIS_PX)
        x = 2.0
        strip_areas = []

        for _ in self.strips:
            strip_areas.append(QRectF(x, top, self.STRIP_PX, height))
            x += self.STRIP_PX + self.GAP_PX

        marks = QRectF(x, top, self.MARK_PX, height)
        labels = metrics.horizontalAdvance("−8.88") + 8
        right = self.width() - labels - self.BAR_PX - 10
        heat = QRectF(
            marks.right() + 2, top, max(1.0, right - marks.right() - 2), height
        )
        bar = QRectF(right + 8, top, self.BAR_PX, height)

        return strip_areas, marks, heat, bar

    def _x(self, heat: QRectF, time: float) -> float:
        first, last = float(self.times[0]), float(self.times[-1])
        step = (last - first) / max(1, len(self.times) - 1)

        # Each frame a column, its time at the middle of it
        return (
            heat.left()
            + (time - first + step / 2) / (last - first + step) * heat.width()
        )

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        painter = QPainter(self)
        text = self.palette().color(QPalette.ColorRole.WindowText)

        if self._image is None or self.values is None:
            painter.end()
            return

        strip_areas, marks, heat, bar = self._areas()
        rows = self._image.height()
        smooth = rows > heat.height()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)
        painter.drawImage(heat, self._image)

        for area, image in zip(strip_areas, self._strip_images):
            painter.drawImage(area, image)

        painter.drawImage(bar, self._bar)

        # The odor, on and off
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(QPen(QColor(255, 255, 255, 170), 1, Qt.PenStyle.DashLine))

        for time in self.window:
            x = round(self._x(heat, time))
            painter.drawLine(QPointF(x, heat.top()), QPointF(x, heat.bottom()))

        # The selected ROIs, at the left of their rows
        place = {int(roi): row for row, roi in enumerate(self.order)}

        for roi, color in self.marks.items():
            if roi in place:
                y = heat.top() + place[roi] / rows * heat.height()
                tall = max(3.0, heat.height() / rows)
                painter.fillRect(QRectF(marks.left(), y, marks.width(), tall), color)

        # The names of the strips, upright, and the seconds under the heatmap
        painter.setPen(text)
        metrics = QFontMetricsF(self.font())

        for area, (name, _, _) in zip(strip_areas, self.strips):
            painter.save()
            painter.translate(
                area.center().x() + metrics.ascent() / 2 - 1, area.top() - 4
            )
            painter.rotate(-90)
            painter.drawText(QPointF(0, 0), name)
            painter.restore()

        for second in range(math.ceil(self.times[0]), math.floor(self.times[-1]) + 1):
            if second % 2:
                continue

            x = self._x(heat, second)
            painter.drawLine(QPointF(x, heat.bottom()), QPointF(x, heat.bottom() + 3))
            box = QRectF(x - 20, heat.bottom() + 3, 40, self.AXIS_PX - 3)
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, _number(second))

        unit = QRectF(heat.right() - 30, heat.bottom() + 3, 30, self.AXIS_PX - 3)
        painter.drawText(
            unit, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "s"
        )

        # The color bar: the limit, 0, and minus the limit
        for value, y in (
            (self.limit, bar.top()),
            (0.0, bar.center().y()),
            (-self.limit, bar.bottom()),
        ):
            box = QRectF(bar.right() + 4, y - 10, self.width() - bar.right() - 4, 20)
            painter.drawText(
                box,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                _number(value),
            )

        title = QRectF(heat.left(), 0, self.width() - heat.left(), self.HEADER_PX - 6)
        painter.drawText(
            title,
            Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
            f"{len(self.order)} ROIs by response ({self.measure})",
        )
        painter.end()

    def _at(self, position: QPointF) -> None | tuple[int, None | int]:
        """The ROI at `position` and the frame (`None` off the heatmap)."""
        if self._image is None:
            return None

        strip_areas, marks, heat, _ = self._areas()
        left = strip_areas[0].left() if strip_areas else marks.left()

        if not (heat.top() <= position.y() < heat.bottom()) or not (
            left <= position.x() < heat.right()
        ):
            return None

        rows = len(self.order)
        row = min(int((position.y() - heat.top()) / heat.height() * rows), rows - 1)
        frame = None

        if position.x() >= heat.left():
            share = (position.x() - heat.left()) / heat.width()
            frame = min(int(share * len(self.times)), len(self.times) - 1)

        return int(self.order[row]), frame

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        found = self._at(event.position())

        if found is not None and event.button() == Qt.MouseButton.LeftButton:
            shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self.picked.emit(found[0], shift)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        found = self._at(event.position())

        if found is None:
            QToolTip.hideText()
            return

        roi, frame = found
        lines = [f"ROI {self.labels[roi]}, response {_number(self.response[roi])}"]

        if frame is not None:
            value = self.values[frame, roi]
            lines.append(f"{_number(value)} at {self.times[frame]:.2f} s")

        for name, values, unit in self.strips:
            lines.append(f"{name} {_number(values[roi])}{' ' + unit if unit else ''}")

        QToolTip.showText(event.globalPosition().toPoint(), "\n".join(lines), self)


# --------------------------------------------------------------------------- #
# The plots
# --------------------------------------------------------------------------- #


@dataclass
class Line:
    """
    Values over the times of the plots, drawn with `pen`, named if listed;
    for a trial, `spread`: only its middle 96% sets the range of its row.
    """

    values: np.ndarray
    pen: QPen
    name: str = ""
    spread: bool = False


@dataclass
class PlotRow:
    """
    A row of the plots: its label, its lines (in the order drawn), whether 0
    gets a line, and what it says when it has none.
    """

    label: str
    lines: list[Line] = field(default_factory=list)
    zero: bool = False
    note: str = ""


class TracePlots(QWidget):
    """
    Rows of lines over the same times (`set_plots`), each with its label and
    range at the left (a trial far out of it is cut), the odor shaded while
    on, the seconds under the last row, and the legend above. Hovering marks
    the time, and names the values of the row there.
    """

    LEFT_PX = 84
    LEGEND_PX = 24
    AXIS_PX = 20
    GAP_PX = 8
    ROW_MIN_PX = 48

    def __init__(self, parent=None):
        super().__init__(parent)
        self.times = np.zeros(0)
        self.window = (0.0, 0.0)
        self.rows: list[PlotRow] = []
        self.legend: list[tuple[QPen, str]] = []
        self.ranges: list[None | tuple[float, float]] = []
        self.marker: None | float = None
        self._picture: None | QPixmap = None
        self.setMouseTracking(True)
        self.setMinimumHeight(3 * self.ROW_MIN_PX + self.LEGEND_PX + self.AXIS_PX)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_plots(
        self,
        times: np.ndarray,
        window: tuple[float, float],
        rows: list[PlotRow],
        legend: list[tuple[QPen, str]],
    ) -> None:
        self.times, self.window, self.rows, self.legend = times, window, rows, legend
        self.ranges = []

        for row in rows:
            ends = []

            for spread in (False, True):
                values = [line.values for line in row.lines if line.spread == spread]
                joined = np.concatenate([np.zeros(0), *[np.ravel(v) for v in values]])
                joined = joined[np.isfinite(joined)]

                if joined.size:
                    ends += list(np.percentile(joined, [2, 98] if spread else [0, 100]))

            if not ends:
                self.ranges.append(None)
                continue

            low, high = float(min(ends)), float(max(ends))

            if row.zero:
                low, high = min(low, 0.0), max(high, 0.0)

            pad = (high - low) * 0.05 or 1.0
            self.ranges.append((low - pad, high + pad))

        self._picture = None
        self.update()

    def _areas(self) -> list[QRectF]:
        count = max(1, len(self.rows))
        top = self.LEGEND_PX
        height = (
            self.height() - top - self.AXIS_PX - (count - 1) * self.GAP_PX
        ) / count
        width = self.width() - self.LEFT_PX - 10

        return [
            QRectF(self.LEFT_PX, top + i * (height + self.GAP_PX), width, height)
            for i in range(count)
        ]

    def _x(self, area: QRectF, time: float) -> float:
        first, last = float(self.times[0]), float(self.times[-1])

        return area.left() + (time - first) / ((last - first) or 1) * area.width()

    def _y(self, area: QRectF, span: tuple[float, float], value: float) -> float:
        low, high = span

        return area.bottom() - (value - low) / (high - low) * area.height()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        """The plots, kept as a picture, and the marker over them."""
        ratio = self.devicePixelRatioF()
        size = QSize(round(self.width() * ratio), round(self.height() * ratio))

        if self._picture is None or self._picture.size() != size:
            picture = QPixmap(size)
            picture.setDevicePixelRatio(ratio)
            picture.fill(Qt.GlobalColor.transparent)
            self._draw(QPainter(picture))
            self._picture = picture

        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._picture)

        if self.marker is not None and len(self.times):
            painter.setPen(QPen(self.palette().color(QPalette.ColorRole.WindowText), 1))

            for area in self._areas():
                x = self._x(area, self.marker)
                painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))

        painter.end()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self._picture = None
        super().resizeEvent(event)

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self._picture = None  # a theme change, say
        super().changeEvent(event)

    def _draw(self, painter: QPainter) -> None:
        text = self.palette().color(QPalette.ColorRole.WindowText)
        faint = QColor(text)
        faint.setAlpha(40)
        shade = QColor(text)
        shade.setAlpha(18)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        metrics = QFontMetricsF(self.font())
        self._draw_legend(painter, text, metrics)

        if not len(self.times):
            painter.end()
            return

        areas = self._areas()

        for area, row, span in zip(areas, self.rows, self.ranges):
            painter.setPen(QPen(faint, 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(area)
            left, right = self._x(area, self.window[0]), self._x(area, self.window[1])
            painter.fillRect(
                QRectF(left, area.top(), right - left, area.height()), shade
            )
            label = QRectF(0, area.top(), self.LEFT_PX - 8, area.height())
            painter.setPen(text)
            painter.drawText(
                label,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                row.label,
            )

            if span is None:
                painter.drawText(area, Qt.AlignmentFlag.AlignCenter, row.note)
                continue

            for value, align in (
                (span[1], Qt.AlignmentFlag.AlignTop),
                (span[0], Qt.AlignmentFlag.AlignBottom),
            ):
                painter.drawText(
                    label, Qt.AlignmentFlag.AlignRight | align, _number(value)
                )

            if row.zero:
                painter.setPen(QPen(faint, 1))
                y = self._y(area, span, 0.0)
                painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))

            painter.save()
            painter.setClipRect(area)

            for line in row.lines:
                painter.setPen(line.pen)
                painter.drawPath(self._path(area, span, line.values))

            painter.restore()

        # The seconds, under the last row
        last = areas[-1]
        painter.setPen(text)

        for second in range(math.ceil(self.times[0]), math.floor(self.times[-1]) + 1):
            if second % 2:
                continue

            x = self._x(last, second)
            painter.drawLine(QPointF(x, last.bottom()), QPointF(x, last.bottom() + 3))
            box = QRectF(x - 20, last.bottom() + 3, 40, self.AXIS_PX - 3)
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, _number(second))

        unit = QRectF(last.right() - 30, last.bottom() + 3, 30, self.AXIS_PX - 3)
        painter.drawText(
            unit, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "s"
        )
        painter.end()

    def _draw_legend(self, painter: QPainter, text: QColor, metrics) -> None:
        x = float(self.LEFT_PX)
        y = self.LEGEND_PX / 2 - 2

        for pen, name in self.legend:
            width = metrics.horizontalAdvance(name)

            if x + 22 + width > self.width():
                break

            painter.setPen(pen)
            painter.drawLine(QPointF(x, y), QPointF(x + 18, y))
            painter.setPen(text)
            painter.drawText(QPointF(x + 22, y + metrics.ascent() / 2 - 1), name)
            x += 22 + width + 14

    def _path(self, area: QRectF, span: tuple[float, float], values) -> QPainterPath:
        path = QPainterPath()
        drawing = False

        for time, value in zip(self.times, values):
            if not np.isfinite(value):
                drawing = False
                continue

            point = QPointF(self._x(area, time), self._y(area, span, value))

            if drawing:
                path.lineTo(point)
            else:
                path.moveTo(point)
                drawing = True

        return path

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if not len(self.times):
            return

        position = event.position()

        for area, row in zip(self._areas(), self.rows):
            if not (area.left() <= position.x() <= area.right()):
                break

            if not (area.top() <= position.y() <= area.bottom()):
                continue

            first, last = float(self.times[0]), float(self.times[-1])
            time = first + (position.x() - area.left()) / area.width() * (last - first)
            frame = int(np.abs(self.times - time).argmin())
            self.marker = float(self.times[frame])
            self.update()
            lines = [f"{self.times[frame]:.2f} s"]
            lines += [
                f"{line.name}: {_number(line.values[frame])}"
                for line in row.lines
                if line.name
            ]
            QToolTip.showText(event.globalPosition().toPoint(), "\n".join(lines), self)
            return

        self.leaveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if self.marker is not None:
            self.marker = None
            self.update()

        QToolTip.hideText()


# --------------------------------------------------------------------------- #
# The page
# --------------------------------------------------------------------------- #


class TracesPage(QWidget):
    """
    The page (see the module description). `load` reads a traces file, and
    `show_image` shows the mean image at a gamma and a brightness.
    `selection_changed` fires as ROIs are selected or let go.
    """

    selection_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.traces: None | RoiTraces = None
        self.path: None | Path = None
        self.levels: None | np.ndarray = None  # the mean image (`levels16`)
        self.look = (0.5, 1.0)  # its gamma and brightness
        self.where: None | np.ndarray = None  # 1 + the ROI of each pixel
        self.pixels: list[np.ndarray] = []
        self.neuropils: list[np.ndarray] = []
        self.about: dict = {}
        self.conditions: list[tuple[str, np.ndarray]] = []
        self.odors: list[tuple[str, np.ndarray]] = []  # of the condition shown
        self.groups: list[np.ndarray] = []  # every odor in every condition
        self.strips: list[tuple[str, np.ndarray, str]] = []
        self.selected: list[int] = []  # ROIs (columns of F), in order
        self.slots: dict[int, int] = {}  # the color of each, by ROI
        self.shown: dict = {}  # what `refresh` worked out
        self.loader: None | _Loader = None
        self._signals: None | tuple[tuple, np.ndarray] = None
        self._limits: dict[tuple, float] = {}  # by measure and neuropil
        self._outlines: dict[int, tuple[QPainterPath, QRectF]] = {}

        self.refreshing = QTimer(self)
        self.refreshing.setSingleShot(True)
        self.refreshing.setInterval(0)  # the latest of a drag, not every one
        self.refreshing.timeout.connect(self.refresh)

        self.canvas = TraceCanvas()
        self.canvas.clicked.connect(self._clicked)
        self.heatmap = ResponseHeatmap()
        self.heatmap.picked.connect(self.pick)
        self.plots = TracePlots()
        self.line = QLabel("")
        self.line.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(self.canvas)
        left.addWidget(self.plots)
        left.setChildrenCollapsible(False)
        left.setSizes([360, 400])
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(self.heatmap)
        split.setChildrenCollapsible(False)
        split.setSizes([800, 420])

        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self._controls())
        column.addWidget(split, stretch=1)
        column.addWidget(self.line)
        self._enable()

    def _controls(self) -> QWidget:
        """Above, the trials shown and how."""
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 8, 6)
        self.condition = QComboBox()
        self.condition.currentIndexChanged.connect(self._condition_changed)
        self.odor = QComboBox()
        self.odor.currentIndexChanged.connect(lambda _: self.refreshing.start())
        self.measure = QComboBox()
        self.measure.addItems(MEASURES)

        for box in (self.condition, self.odor, self.measure):
            box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)

        self.measure.setToolTip("Each trial against its baseline")
        self.measure.currentIndexChanged.connect(lambda _: self.refreshing.start())
        self.neuropil = QSlider(Qt.Orientation.Horizontal)
        self.neuropil.setRange(0, round(1 / NEUROPIL_STEP))
        self.neuropil.setValue(round(NEUROPIL_FACTOR / NEUROPIL_STEP))
        self.neuropil.setToolTip("a in F − a·Fneu")
        self.neuropil.setMaximumWidth(200)
        self.neuropil.valueChanged.connect(self._neuropil_moved)
        self.neuropil_line = QLabel("")
        self.neuropil_line.setStyleSheet(style.text_style("computed"))
        self.neuropil_line.setMinimumWidth(
            self.neuropil_line.fontMetrics().horizontalAdvance("0.00") + 4
        )

        for name, control in (
            ("Condition", self.condition),
            ("Odor", self.odor),
            ("Measure", self.measure),
            ("Neuropil", self.neuropil),
        ):
            row.addWidget(QLabel(name))
            row.addWidget(control)
            row.addSpacing(12)

        row.insertWidget(row.count() - 1, self.neuropil_line)
        row.addStretch(1)
        self._neuropil_moved(self.neuropil.value())

        return bar

    # ----------------------------------------------------------------- #
    # Loading
    # ----------------------------------------------------------------- #

    def load(self, path: Path, main_folder: Path, mean: Path) -> None:
        """
        Read the traces in `path`, off the main thread, unless they are
        those shown, or being read.
        """
        if path == self.path or (self.loader is not None and self.loader.isRunning()):
            return

        self.path = path
        self.canvas.image = None
        self.canvas.message = "Reading the traces..."
        self.canvas.update()
        self.loader = _Loader(path, main_folder, mean, self)
        self.loader.loaded.connect(self._loaded)
        self.loader.start()

    def missing(self, group_id: int) -> None:
        """Say that the group has no traces yet."""
        self.path = None
        self.canvas.image = None
        self.canvas.message = NO_TRACES.format(group_id=group_id)
        self.canvas.update()

    def _loaded(self, result) -> None:
        if isinstance(result, str):
            self.path = None  # so it is read again next time
            self.canvas.message = result
            self.canvas.update()
            return

        self.traces = result["traces"]
        self.where, self.about = result["where"], result["about"]
        self.pixels, self.neuropils = result["pixels"], result["neuropils"]
        self.levels = result["levels"]
        self.strips = strips(self.traces)
        self.selected, self.slots, self.shown = [], {}, {}
        self._signals, self._limits, self._outlines = None, {}, {}
        self.canvas.fit()
        self.show_image()
        self.conditions = conditions(self.traces)
        self.groups = [
            trials
            for _, among in self.conditions
            for _, trials in odor_trials(self.traces, among)
        ]

        with QSignalBlocker(self.condition):
            self.condition.clear()
            self.condition.addItems([name for name, _ in self.conditions])

        self._condition_changed()
        self._enable()
        self.selection_changed.emit()

    def show_image(self, look: None | tuple[float, float] = None) -> None:
        """The mean image, at `look` (gamma, brightness) or as before."""
        self.look = look or self.look

        if self.levels is not None:
            self.canvas.set_image(gray8(self.levels, *self.look))

    def wait(self) -> None:
        """Let the reading finish (as the window closes)."""
        if self.loader is not None:
            self.loader.wait()

    # ----------------------------------------------------------------- #
    # Changing
    # ----------------------------------------------------------------- #

    def _condition_changed(self, *_) -> None:
        """The odors of the condition, keeping the one shown if it has it."""
        if self.traces is None or not self.conditions:
            return

        kept = self.odor.currentData()
        _, among = self.conditions[max(0, self.condition.currentIndex())]
        self.odors = odor_trials(self.traces, among)

        with QSignalBlocker(self.odor):
            self.odor.clear()

            for name, trials in self.odors:
                self.odor.addItem(f"{name} ({len(trials)})", name)

            found = self.odor.findData(kept)
            self.odor.setCurrentIndex(max(found, 0))

        self.refresh()

    def _neuropil_moved(self, position: int) -> None:
        self.neuropil_line.setText(f"{position * NEUROPIL_STEP:.2f}")
        self.refreshing.start()

    def pick(self, roi: int, add: bool = False) -> None:
        """
        Select `roi` alone (or let it go, if it was the one), or with `add`,
        add it to the selection or take it away.
        """
        if add:
            if roi in self.selected:
                self.selected.remove(roi)
            else:
                self.selected.append(roi)
        elif self.selected == [roi]:
            self.selected = []
        else:
            self.selected = [roi]

        self._selection_changed()

    def select_all(self) -> None:
        """Every ROI, those selected first (so they keep their order)."""
        if self.traces is not None:
            chosen = set(self.selected)
            count = len(self.traces.roi_labels)
            self.selected += [roi for roi in range(count) if roi not in chosen]
            self._selection_changed()

    def clear_selection(self) -> None:
        self.selected = []
        self._selection_changed()

    def _clicked(self, row: int, column: int) -> None:
        """A click on the map: the ROI there, if any."""
        if self.where is None:
            return

        roi = int(self.where[row, column]) - 1

        if roi >= 0:
            shift = self.canvas.modifiers & Qt.KeyboardModifier.ShiftModifier
            self.pick(roi, bool(shift))

    def _many(self) -> bool:
        """Whether more ROIs are selected than there are colors."""
        return len(self.selected) > len(SLOTS["dark"])

    def _selection_changed(self) -> None:
        """
        Each selected ROI keeps its color, and those without one take the
        first free (while there are colors for all).
        """
        chosen = set(self.selected)
        self.slots = {roi: slot for roi, slot in self.slots.items() if roi in chosen}

        if not self._many():
            free = [
                s for s in range(len(SLOTS["dark"])) if s not in self.slots.values()
            ]

            for roi in self.selected:
                if roi not in self.slots:
                    self.slots[roi] = free.pop(0)

        self._paint_map()
        self._mark()
        self._plot()
        self._enable()
        self.selection_changed.emit()

    def _enable(self) -> None:
        ready = self.traces is not None

        for control in (self.condition, self.odor, self.measure, self.neuropil):
            control.setEnabled(ready)

    # ----------------------------------------------------------------- #
    # Showing
    # ----------------------------------------------------------------- #

    def refresh(self) -> None:
        """Work out what the controls say, and show it everywhere."""
        traces = self.traces

        if traces is None or not self.odors:
            return

        measure = self.measure.currentText()
        neuropil = round(self.neuropil.value() * NEUROPIL_STEP, 6)
        key = (measure, neuropil)

        if self._signals is None or self._signals[0] != key:
            self._signals = (key, trial_signals(traces, measure, neuropil))

        signals = self._signals[1]
        condition = max(0, self.condition.currentIndex())

        if key not in self._limits:
            self._limits[key] = color_limit(traces, signals, self.groups)

        odor, trials = self.odors[max(0, self.odor.currentIndex())]
        means = signals[trials].mean(axis=0)
        window = odor_window(traces, trials)
        response = responses(means, traces.times, window)
        known = np.where(np.isfinite(response), response, -np.inf)
        self.shown = {
            "measure": measure,
            "neuropil": neuropil,
            "condition": self.conditions[condition][0],
            "odor": odor,
            "trials": trials,
            "means": means,
            "window": window,
            "response": response,
            "order": np.argsort(-known, kind="stable"),
            "limit": self._limits[key],
        }
        self.heatmap.set_data(
            means,
            self.shown["order"],
            self.shown["limit"],
            traces.times,
            window,
            response,
            traces.roi_labels,
            self.strips,
            measure,
        )
        self._paint_map()
        self._mark()
        self._plot()
        self._say()

    def _paint_map(self) -> None:
        """The ROIs in the colors of their response, the selected outlined."""
        shown = self.shown

        if self.where is None or not shown:
            return

        count = len(self.pixels)
        table = np.zeros((count + 1, 4), np.uint8)
        table[1:, :3] = diverging(shown["response"], shown["limit"])
        table[1:, 3] = np.where(np.isfinite(shown["response"]), FILL_ALPHA, 0)
        colors = table[self.where]
        many = self._many()

        if not many:
            flat = colors.reshape(-1, 4)

            for roi in self.selected:
                color = QColor(SLOTS["dark"][self.slots[roi]])
                flat[self.neuropils[roi]] = (*color.getRgb()[:3], NEUROPIL_ALPHA)

        height, width = self.where.shape
        self.canvas.overlay = QImage(
            colors.data, width, height, width * 4, QImage.Format.Format_RGBA8888
        ).copy()
        self.canvas.colors = {
            f"slot-{slot}": QColor(color) for slot, color in enumerate(SLOTS["dark"])
        }
        self.canvas.colors["many"] = QColor(MANY)
        self.canvas.shapes = [
            (*self._outline(roi), "many" if many else f"slot-{self.slots[roi]}")
            for roi in self.selected
        ]
        self.canvas.update()

    def _outline(self, roi: int) -> tuple[QPainterPath, QRectF]:
        if roi not in self._outlines:
            self._outlines[roi] = outline(self.pixels[roi], self.where.shape[1])

        return self._outlines[roi]

    def _mark(self) -> None:
        """The selected ROIs, at the left of their rows of the heatmap."""
        many = self._many()
        self.heatmap.set_marks(
            {
                roi: QColor(MANY if many else SLOTS["dark"][self.slots[roi]])
                for roi in self.selected
            }
        )

    def _plot(self) -> None:
        """The plots of the selected ROIs, and the wheel speed."""
        shown, traces = self.shown, self.traces

        if not shown or traces is None:
            return

        palette = self.palette()
        text = palette.color(QPalette.ColorRole.WindowText)
        behind = palette.color(QPalette.ColorRole.Window)
        colors = SLOTS["dark" if style.is_dark() else "light"]
        trials, means = shown["trials"], shown["means"]
        signals = self._signals[1]
        a = shown["neuropil"]
        rows = [
            PlotRow(shown["measure"], zero=True),
            PlotRow("F"),
            PlotRow("Wheel (cm/s)", zero=True, note="No wheel speed"),
        ]
        legend: list[tuple[QPen, str]] = []

        # F and Fneu, and what is left of F (means)
        brightness = [
            (traces.F[trials].mean(axis=0), "F", DASHED),
            (traces.Fneu[trials].mean(axis=0), "Fneu", DOTTED),
        ]
        left = brightness[0][0] - a * brightness[1][0]
        brightness.append((left, f"F − {a:.2f}·Fneu", None))

        if not self.selected:
            rows[0].note = rows[1].note = "Select ROIs on map or heatmap"
        elif self._many():
            chosen = np.array(self.selected)
            each = _pen(style.mix(text, behind, 0.75), 1)  # opaque: no pile-up

            for roi in chosen:
                rows[0].lines.append(Line(means[:, roi], each))

            name = f"Mean of {len(chosen)} ROIs"
            mean = np.nanmean(means[:, chosen], axis=1)
            rows[0].lines.append(Line(mean, _pen(text, 2.5), name))
            legend += [(_pen(text, 2.5), name), (each, "Each ROI")]

            for values, label, dashes in brightness:
                line = np.nanmean(values[:, chosen], axis=1)
                rows[1].lines.append(Line(line, _pen(text, 2, dashes=dashes), label))
        else:
            for roi in self.selected:  # the trials under every mean
                faint = _pen(colors[self.slots[roi]], 1, TRIAL_ALPHA)

                for trial in signals[trials, :, roi]:
                    rows[0].lines.append(Line(trial, faint, spread=True))

            for roi in self.selected:
                color = colors[self.slots[roi]]
                name = f"ROI {traces.roi_labels[roi]}"
                rows[0].lines.append(Line(means[:, roi], _pen(color, 2), name))
                legend.append((_pen(color, 2), name))

                for values, label, dashes in brightness:
                    pen = _pen(color, 2, dashes=dashes)
                    rows[1].lines.append(Line(values[:, roi], pen, f"{name} {label}"))

            legend.append((_pen(text, 1, TRIAL_ALPHA), "Trials"))

        if self.selected:
            legend += [(_pen(text, 2, dashes=d), label) for _, label, d in brightness]

        wheel = None if traces.wheel is None else traces.wheel[trials]

        if wheel is not None and np.isfinite(wheel).any():
            faint = _pen(text, 1, TRIAL_ALPHA)
            rows[2].lines += [Line(trial, faint, spread=True) for trial in wheel]
            rows[2].lines.append(
                Line(np.nanmean(wheel, axis=0), _pen(text, 2), "Wheel")
            )

        self.plots.set_plots(traces.times, shown["window"], rows, legend)

    def _say(self) -> None:
        """What is shown, and whose ROIs, under the page."""
        shown, about = self.shown, self.about
        count = len(shown["trials"])
        who = str(about.get("user") or "someone")
        when = str(about.get("submitted_at") or "")[:16].replace("T", " at ")
        self.line.setText(
            f"{count} {'trial' if count == 1 else 'trials'}, odor on for "
            f"{shown['window'][1]:.1f} s; {len(self.pixels)} ROIs submitted by "
            f"{who}" + (f" on {when}" if when else "")
        )
