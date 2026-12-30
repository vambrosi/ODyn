"""
The trace page of the ROI curation window (`curation_window`): what the
ROIs of a group do, from the newest ROI traces file of the group
(`Group.save_roi_traces`), read from the share without the database
(`RoiTraces.read`).

Above, the trials shown and how: the condition (noted for each acquisition
on the session page, or else the program), the odor (by its id and name),
the measure, how much of the neuropil around each ROI is taken out (a in
F - a Fneu, 0.7 at first, as suite2p does), and what sorts the heatmap.
Each trial is measured against its own frames before the odor, as z-scores
(in units of how much it varies then), and then the trials are averaged.

- **The map**: the mean image the ROIs were curated on (or black, as
  asked), each ROI filled with the color of its mean, corrected, in the
  odor window (while the valve is open), or of its value at a time picked
  on the plots; the selected ROIs outlined in their colors, with their
  neuropil.
- **The heatmap**: every ROI over time, sorted by its mean in the odor
  window, in a reference condition and to a reference odor (at first, the
  first condition and the odor shown), or by the largest such mean there,
  up or down, to any odor (`OVERALL`): the most excited at the top and the
  most inhibited at the bottom. Two strips at its left: the area of each
  ROI, and its neuropil over its brightness. Its colors are those of the
  map: gray at 0, red above, and blue below, as far as the means in the
  odor window go for every odor in every condition, so all of them compare,
  or as far as typed on the color bar.
- **The plots**, of the selected ROIs over time: the cell, its neuropil,
  and the cell once a of its neuropil is taken out (corrected), each trial
  lighter and their mean over them; and the wheel speed in those trials,
  when the file has it for any trial.
  The three plots of z-scores share one range, and the wheel speed has its
  own; each stays as ROIs, odors, and conditions change, so they compare.
  At first, the range of the z-scores holds all but the 10% of ROIs that
  go furthest each way. Past five ROIs (more than there are colors), every
  ROI is gray and their mean is drawn over them.

A click on a ROI, on the map or the heatmap, selects it (again: lets it
go), and Shift adds it or takes it away; a drag with Shift on the map adds
the ROIs whose middles are in the rectangle it draws. Select all and Clear
selection are on the bar of the window. A click or a drag on the plots
shows that time on the map, and the window steps it a frame (arrows left
and right), goes back to the odor window (Back to average), and steps the
odor (arrows up and down). The wheel zooms the map and a drag pans it.

Trials with no odor go together, after the odors, as one stimulus
(`NO_ODOR`); in a file with no odor at all (a stimulus of another kind,
timed by annotations, say), the page names the stimulus where it would name
the odor.

The ranges of the plots change only as asked: the wheel over a plot zooms
its range around the pointer, a drag on the numbers at its left moves it,
and a double-click on one of them types it; F fits the ranges to every
line shown, and Shift+F to the means of every ROI, odor, and condition.
The colors go as far as typed after a double-click on either number of the
color bar, the same way each side, until they are fitted again (H) or
other traces are read.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile

from PySide6.QtCore import (
    QEvent,
    QPointF,
    QRect,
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
    QLineEdit,
    QSizePolicy,
    QSlider,
    QSplitter,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ..groups import NEUROPIL_FACTOR, RoiTraces, baseline_z_scores, neuropil_masks
from ..segmentation import read_curated
from . import style
from .canvas import DRAG_PX, OUTLINE_PX, CellCanvas, gray8, levels16, outline

# The trials by the condition noted for each acquisition, those without one
# apart; with none noted, by program; with one program or none, all of them
NO_CONDITION = "No condition"
ALL_TRIALS = "All trials"

# The trials with no odor, together after the odors: a stimulus of another
# kind, timed by the sync file or by annotations (`Group._stimulus_frames`)
NO_ODOR = "Stimulus"

# The measures, each trial against its frames before the odor: by name, how,
# from a signal and which of its frames are the baseline
MEASURES = {"z-score": baseline_z_scores}

# What the first three plots show of each ROI: its brightness (F), that of
# its neuropil (Fneu), and what is left of it once a of the neuropil is
# taken out (F - a Fneu)
CELL, NEUROPIL, CORRECTED = "Cell", "Neuropil", "Corrected"

# The reference of the order of the heatmap: the condition and odor shown,
# or, for each ROI, its largest mean in the odor window to any odor, up or down
CURRENT_CONDITION = "Current condition"
CURRENT_ODOR = "Current odor"
OVERALL = "Overall max activity"

# The slider of a, in F - a Fneu, from 0 to 1 in these steps
NEUROPIL_STEP = 0.05

# How far the colors go: this percentile of the size of the means in the
# odor window, of every odor in every condition, rounded up to one of these
# times a power of 10
LIMIT_PERCENT = 99.0
ROUND_STEPS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)

# The values on the map and the heatmap, on black: gray at 0, lighter and
# redder above it and bluer below, each arm one hue, its lightness (OKLab)
# rising evenly from the middle to the end of the arm, where the limit is
MIDDLE = "#383838"
COLOR_STEPS = 257  # odd, so 0 has a step of its own
ABOVE = ("#5e3f3e", "#7d4947", "#9b5452", "#b8605e", "#d66c6a", "#f47977", "#ff9591")
BELOW = ("#3a4a5d", "#415c7c", "#486e9b", "#5180b9", "#5a93d7", "#64a7f6", "#83bbff")

# The strips, gray from the low end of their range to the high end, the same
# for every group: the area (µm²), and the neuropil over the brightness
STRIP_LOW, STRIP_HIGH = "#383838", "#e6e6e6"
AREA_RANGE = (0.0, 250.0)
NEUROPIL_RANGE = (0.0, 1.0)

# The range of the wheel speed (cm/s) at the least, so a still mouse is flat
WHEEL_LEAST = (-2.0, 10.0)

# At first, the range of the z-scores holds the means of every ROI but this
# percent of them furthest out each way, so a typical ROI fills about half
# its plot (the strongest run off it); the fits leave none out
START_PERCENT = 10.0

# The least room between two marks of a time axis, in pixels, so their
# numbers (each centered in 40 px) never touch
TICK_PX = 48

# A notch of the mouse wheel over a plot narrows its range this much
ZOOM_STEP = 0.8

# The selected ROIs, each with the first color free as it is selected: on
# the window, in its theme, and on the black of the map, the dark set. No
# blue, orange, or red, which are near the colors of the map and the heatmap
SLOTS = {
    "light": ("#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"),
    "dark": ("#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"),
}
MANY = "#ffffff"  # the outlines of the selected ROIs past the colors

# Over the image (of 255): the ROIs, and the neuropil of those selected
FILL_ALPHA = 200
NEUROPIL_ALPHA = 120

# The trials in the plots, lighter than their mean, and the time hovered
TRIAL_ALPHA = 80
HOVER_ALPHA = 120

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
    acquisitions are in it (a mask): the condition noted for each
    acquisition, in the order they first come (`NO_CONDITION` for those
    without one); with none noted, the programs, in the order they ran
    ("Program 1", ...); with one program or none, all the trials.
    """
    acquisitions = traces.acquisitions
    noted = [str(name) for name in _column(acquisitions, "condition")]

    if any(noted):
        named = np.array([name or NO_CONDITION for name in noted], object)

        return [(name, named == name) for name in dict.fromkeys(named)]

    ran = acquisitions["program_id"].to_numpy(float, na_value=np.nan)
    programs = traces.programs

    if programs is not None:
        programs = programs.sort_values("program_start")

    order = [] if programs is None else [p for p in programs.index if (ran == p).any()]

    if len(order) < 2:
        return [(ALL_TRIALS, np.ones(len(ran), bool))]

    return [
        (f"Program {number}", ran == program)
        for number, program in enumerate(order, start=1)
    ]


def odor_label(odor_id: float, name: str) -> str:
    """An odor as the lists show it: its id and name, or its name alone."""
    return f"{int(odor_id)} - {name}" if np.isfinite(odor_id) else name


def stimulus_word(traces: RoiTraces) -> str:
    """
    What the page calls the stimulus of `traces`: "odor" when one of its
    acquisitions has an odor, else "stimulus".
    """
    return "odor" if any(_column(traces.acquisitions, "odor")) else "stimulus"


def odor_trials(traces: RoiTraces, among: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """
    The odors of the acquisitions of `traces` in `among` (a mask), by id
    (`odor_label`), each with which acquisitions are its trials (indices);
    the acquisitions with no odor together after them, as `NO_ODOR`.
    """
    acquisitions = traces.acquisitions
    ids = acquisitions["odor_id"].to_numpy(float, na_value=np.nan)
    names = [str(name) for name in _column(acquisitions, "odor")]
    labels = np.array(
        [odor_label(i, name) if name else NO_ODOR for i, name in zip(ids, names)]
    )
    order = {
        label: (math.isnan(i), 0.0 if math.isnan(i) else i, name.casefold())
        for i, name, label in zip(ids, names, labels)
    }
    order[NO_ODOR] = (True, math.inf, "")
    shown = sorted(set(labels[among]), key=order.get)

    return [(label, np.flatnonzero(among & (labels == label))) for label in shown]


def _column(table, name: str) -> list:
    """The values of column `name` of `table`, "" where missing or none."""
    if name not in table.columns:
        return [""] * len(table)

    return list(table[name].fillna(""))


def part_signals(
    traces: RoiTraces, part: str, measure: str, neuropil: float
) -> np.ndarray:
    """
    Every trial of `part` of each ROI of `traces` (`CELL`, `NEUROPIL`, or
    `CORRECTED`, once `neuropil` of Fneu is taken out of F) as `measure`
    shows it, acquisition x frame x ROI: each trial against its own frames
    before the odor (`MEASURES`).
    """
    if part == CELL:
        signal = traces.F
    elif part == NEUROPIL:
        signal = traces.Fneu
    else:
        signal = traces.corrected(neuropil)

    return MEASURES[measure](signal, traces.times < 0)


def odor_window(traces: RoiTraces, trials: np.ndarray) -> tuple[float, float]:
    """When the odor is on in `trials`, in seconds (its end, their median)."""
    return 0.0, float(np.nanmedian(traces.odor_off[trials]))


def window_means(
    means: np.ndarray, times: np.ndarray, window: tuple[float, float]
) -> np.ndarray:
    """The mean of each ROI (column of `means`) in the odor `window`."""
    on = (times >= window[0]) & (times <= window[1])

    return means[on].mean(axis=0)


def color_limit(
    traces: RoiTraces, signals: np.ndarray, groups: list[np.ndarray]
) -> float:
    """
    How far from 0 the colors go for `signals` (`part_signals` of
    `traces`): the `LIMIT_PERCENT` percentile of the size of the means in
    the odor window of every ROI in each group of trials of `groups` (every
    odor in every condition, so they compare), rounded up (`rounded_up`).
    """
    sizes = []

    for trials in groups:
        window = odor_window(traces, trials)
        means = signals[trials].mean(axis=0)
        sizes.append(np.abs(window_means(means, traces.times, window)))

    joined = np.concatenate([np.zeros(0), *sizes])
    joined = joined[np.isfinite(joined)]

    if not joined.size:
        return 1.0

    return rounded_up(float(np.percentile(joined, LIMIT_PERCENT)))


def strongest(
    traces: RoiTraces, signals: np.ndarray, groups: list[np.ndarray]
) -> np.ndarray:
    """
    The largest mean in the odor window of each ROI, up or down, in any
    group of trials of `groups` (the odors of a condition), with its sign:
    `OVERALL`.
    """
    found = np.stack(
        [
            window_means(
                signals[trials].mean(axis=0),
                traces.times,
                odor_window(traces, trials),
            )
            for trials in groups
        ]
    )
    sizes = np.where(np.isfinite(found), np.abs(found), -1.0)

    return np.take_along_axis(found, sizes.argmax(axis=0)[None], axis=0)[0]


def sorted_rois(values: np.ndarray) -> np.ndarray:
    """The ROIs by `values`, the largest first and those without one last."""
    known = np.where(np.isfinite(values), values, -np.inf)

    return np.argsort(-known, kind="stable")


def kept_span(
    values: np.ndarray,
    groups: list[np.ndarray],
    trials: bool = True,
    least: None | tuple[float, float] = None,
    percent: float = 0.0,
) -> None | tuple[float, float]:
    """
    The range that holds a plot of `values` (acquisition x frame, and ROI
    maybe), whatever the ROI, odor, and condition: the means of every
    group of trials of `groups` (every odor in every condition, say) of
    every ROI but the `percent` furthest out each way, and with `trials`,
    the middle 96% of those trials; with 0 in it, and `least` at the least.
    `None` without values.
    """
    if not groups:
        return None

    means = np.stack([values[group].mean(axis=0) for group in groups])
    rois = means.shape[2] if means.ndim == 3 else 1  # one for the wheel
    each = means.reshape(-1, rois)  # the means of each ROI, a column each
    each = each[:, np.isfinite(each).any(axis=0)]
    ends = []

    if each.size:
        lows, highs = np.sort(np.nanmin(each, axis=0)), np.sort(np.nanmax(each, axis=0))
        out = int(len(lows) * percent / 100)  # the ROIs left out each way
        ends += [float(lows[out]), float(highs[-1 - out])]

    if trials:
        # Every seventh value is plenty to find the middle 96%, and quicker
        ends += _ends(values[np.concatenate(groups)].reshape(-1)[::7], (2, 98))

    return _padded(ends, least)


def held_span(
    *values: np.ndarray, least: None | tuple[float, float] = None
) -> None | tuple[float, float]:
    """
    The range that holds every one of `values`, with 0 in it and `least` at
    the least, padded as `kept_span` pads; `None` without values.
    """
    ends = []

    for array in values:
        finite = array[np.isfinite(array)]

        if finite.size:
            ends += [float(finite.min()), float(finite.max())]

    return _padded(ends, least)


def _padded(
    ends: list[float], least: None | tuple[float, float] = None
) -> None | tuple[float, float]:
    """
    The range from the lowest of `ends` to the highest, with 0 and `least`
    in it and 5% more each way; `None` without ends.
    """
    if not ends:
        return None

    if least is not None:
        ends = [*ends, *least]

    low, high = min(min(ends), 0.0), max(max(ends), 0.0)
    pad = (high - low) * 0.05 or 1.0

    return low - pad, high + pad


def _ends(values: np.ndarray, percents: tuple[float, float]) -> list[float]:
    """The percentiles `percents` of the finite `values`, if any."""
    finite = values[np.isfinite(values)]

    return [float(v) for v in np.percentile(finite, percents)] if finite.size else []


def _union(*spans: None | tuple[float, float]) -> None | tuple[float, float]:
    """The range that holds every one of `spans` (`None` for none)."""
    known = [span for span in spans if span is not None]

    if not known:
        return None

    return min(low for low, _ in known), max(high for _, high in known)


def rounded_up(value: float) -> float:
    """`value` rounded up to one of `ROUND_STEPS` times a power of 10."""
    if not value > 0:
        return 1.0

    power = 10.0 ** math.floor(math.log10(value))

    return next(
        step * power for step in ROUND_STEPS if step * power >= value * (1 - 1e-9)
    )


def middles(pixels: list[np.ndarray], width: int) -> np.ndarray:
    """
    The middle of each ROI of `pixels` (indices into an image `width` wide),
    as (row, column) in image units, a pixel spanning one; NaN for none.
    """
    found = np.full((len(pixels), 2), np.nan)

    for roi, each in enumerate(pixels):
        if len(each):
            rows, columns = np.divmod(each, width)
            found[roi] = rows.mean() + 0.5, columns.mean() + 0.5

    return found


def strips(traces: RoiTraces) -> list[tuple[str, np.ndarray, str, tuple]]:
    """
    What the strips beside the heatmap show of each ROI, by name, with its
    unit and its range: its area (`AREA_RANGE`), and the brightness of its
    neuropil over its own (their means over every frame, `NEUROPIL_RANGE`).
    """
    shown = []

    if traces.rois is not None and "area_um2" in traces.rois.columns:
        areas = traces.rois.set_index("label")["area_um2"].reindex(traces.roi_labels)
        shown.append(("Area", areas.to_numpy(float), "µm²", AREA_RANGE))

    if traces.Fneu is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = traces.Fneu.mean(axis=(0, 1)) / traces.F.mean(axis=(0, 1))

        shown.append(("Fneu/F", ratio.astype(float), "", NEUROPIL_RANGE))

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


def grays(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """
    `values` as grays (RGB, on a last axis), from `STRIP_LOW` at `low` (and
    under) to `STRIP_HIGH` at `high` (and over); black where there is none.
    """
    values = np.asarray(values, float)
    known = np.isfinite(values)
    share = np.clip((np.where(known, values, low) - low) / ((high - low) or 1), 0, 1)
    dark, light = QColor(STRIP_LOW).red(), QColor(STRIP_HIGH).red()
    level = np.round(dark + share * (light - dark)).astype(np.uint8)
    colors = np.repeat(level[..., None], 3, axis=-1)
    colors[~known] = 0

    return colors


def time_ticks(first: float, last: float, width: float) -> list[float]:
    """
    The times marked on an axis from `first` to `last` (seconds) over `width`
    pixels: the multiples of the smallest step of 1, 2, or 5 times a power of
    10 that keeps the marks `TICK_PX` apart.
    """
    span = last - first

    if span <= 0 or width <= 0:
        return []

    least = span * TICK_PX / width
    power = 10.0 ** math.floor(math.log10(least))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= least)

    # A little room each way, so 0.3 / 0.1 (2.9999...) still marks 0.3, and
    # rounded so 3 x 0.1 is marked 0.3
    marks = range(math.ceil(first / step - 1e-9), math.floor(last / step + 1e-9) + 1)

    return [round(mark * step, 9) for mark in marks]


def _number(value: float) -> str:
    """A value on an axis or a bar: whole from 1000, else 3 digits."""
    text = f"{value:.0f}" if abs(value) >= 1000 else f"{value:.3g}"

    return text.replace("-", "−")


def _pen(color, width: float, alpha: int = 255) -> QPen:
    """A pen of `color`, with `alpha`."""
    color = QColor(color)
    color.setAlpha(alpha)

    return QPen(color, width)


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
    its `overlay`, and the selected outlined in `colors` (by kind), thin so
    their fills still show; what the fills show is in `caption`, at the top
    left. `modifiers` are those of the last click. A drag with Shift draws a
    rectangle instead of panning, and `boxed(rectangle)` gives it, in image
    units, as the drag ends.
    """

    boxed = Signal(QRectF)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.colors: dict[str, QColor] = {}
        self.caption = ""
        self.modifiers = Qt.KeyboardModifier.NoModifier
        self._band_from: None | QPointF = None  # where a drag with Shift began
        self._band: None | QRectF = None  # the rectangle it has drawn so far

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        super().paintEvent(event)

        if self.image is None:
            return

        painter = QPainter(self)

        if self._band is not None:
            painter.setPen(QPen(QColor(255, 255, 255), 1, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(255, 255, 255, 40))
            painter.drawRect(self._band)

        if self.caption and self.outlines:
            metrics = QFontMetricsF(self.font())
            box = QRectF(
                8, 8, metrics.horizontalAdvance(self.caption) + 14, metrics.height() + 8
            )
            painter.fillRect(box, QColor(0, 0, 0, 170))
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, self.caption)

        painter.end()

    def _pens(self, kind: str, scale: float) -> list[QPen]:
        return [QPen(self.colors[kind], OUTLINE_PX / scale)]

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        shift = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        left = event.button() == Qt.MouseButton.LeftButton
        self._band_from = event.position() if shift and left else None
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if self._band_from is None:
            super().mouseMoveEvent(event)
            return

        moved = event.position() - self._band_from

        if self._band is not None or abs(moved.x()) + abs(moved.y()) >= DRAG_PX:
            self._band = QRectF(self._band_from, event.position()).normalized()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.modifiers = event.modifiers()
        band, self._band, self._band_from = self._band, None, None

        if band is None:  # a click, or a drag that pans
            super().mouseReleaseEvent(event)
            return

        self._press = None  # so the canvas takes it for no click
        self.update()
        band = band.intersected(self.target_rect())

        if not band.isEmpty():
            corners = (
                self.image_point(band.topLeft()),
                self.image_point(band.bottomRight()),
            )
            self.boxed.emit(QRectF(*corners).normalized())


# --------------------------------------------------------------------------- #
# The heatmap
# --------------------------------------------------------------------------- #


class TraceHeatmap(QWidget):
    """
    Every ROI over time, a row each in the order given, with the strips at
    its left (`strips`, each named above it with its range), the color bar
    at its right, dashed lines where the odor starts and stops, and a solid
    one at the time the map shows (`moment`, a frame). The selected ROIs are
    marked at the left of their rows (`marks`). A click on a row picks its
    ROI (`picked(roi, shift)`), and hovering it says what it is. A
    double-click on the number at either end of the color bar types how far
    the colors go each way (`limit_typed`).
    """

    picked = Signal(int, bool)
    limit_typed = Signal(float)

    TITLE_PX = 24  # above the heatmap, or the names of the strips if taller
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
        self.window_means = np.zeros(0)
        self.labels = np.zeros(0, int)
        self.strips: list[tuple[str, np.ndarray, str, tuple]] = []
        self.measure = ""
        self.word = "odor"  # what the stimulus is called (`stimulus_word`)
        self.marks: dict[int, QColor] = {}
        self.moment: None | int = None
        self._image: None | QImage = None
        self._strip_images: list[QImage] = []
        self._bar: None | QImage = None
        self.editor = EndEdit(self)
        self.editor.typed.connect(lambda value: self.limit_typed.emit(abs(value)))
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
        window_means: np.ndarray,
        labels: np.ndarray,
        shown_strips: list[tuple[str, np.ndarray, str, tuple]],
        measure: str,
    ) -> None:
        self.values, self.order, self.limit = values, order, limit
        self.times, self.window, self.window_means = times, window, window_means
        self.labels, self.strips, self.measure = labels, shown_strips, measure
        self._image = _rgb_image(diverging(values[:, order].T, limit))
        self._strip_images = [
            _rgb_image(grays(strip[order], *span)[:, None, :])
            for _, strip, _, span in shown_strips
        ]
        steps = np.linspace(limit, -limit, COLOR_STEPS)[:, None]
        self._bar = _rgb_image(diverging(steps, limit))
        self.update()

    def set_marks(self, marks: dict[int, QColor]) -> None:
        self.marks = marks
        self.update()

    def set_moment(self, moment: None | int) -> None:
        self.moment = moment
        self.update()

    @staticmethod
    def _strip_name(name: str, unit: str, span: tuple) -> str:
        """The name of a strip, with its range: Area 0–250 µm², say."""
        low, high = span

        return f"{name} {low:g}–{high:g}" + (f" {unit}" if unit else "")

    def _areas(self) -> tuple[list[QRectF], QRectF, QRectF, QRectF]:
        """Where the strips, the marks, the heatmap, and the color bar are."""
        metrics = QFontMetricsF(self.font())
        names = [self._strip_name(n, u, s) for n, _, u, s in self.strips]
        tallest = max([metrics.horizontalAdvance(name) for name in names] or [0])
        top = max(self.TITLE_PX, tallest + 10)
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

        # The time the map shows
        if self.moment is not None:
            painter.setPen(QPen(QColor(255, 255, 255), 2))
            x = self._x(heat, float(self.times[self.moment]))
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

        for area, (name, _, unit, span) in zip(strip_areas, self.strips):
            painter.save()
            painter.translate(
                area.center().x() + metrics.ascent() / 2 - 1, area.top() - 4
            )
            painter.rotate(-90)
            painter.drawText(QPointF(0, 0), self._strip_name(name, unit, span))
            painter.restore()

        for second in time_ticks(self.times[0], self.times[-1], heat.width()):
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

        title = QRectF(heat.left(), 0, self.width() - heat.left(), heat.top() - 6)
        painter.drawText(
            title,
            Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
            f"{len(self.order)} ROIs ({self.measure})",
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

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        """On the number at the top or the bottom of the color bar: type it."""
        if self._image is None:
            return

        bar = self._areas()[3]
        position = event.position()
        near = QFontMetricsF(self.font()).height()

        if position.x() < bar.left():
            return

        for value, y in ((self.limit, bar.top()), (-self.limit, bar.bottom())):
            if abs(position.y() - y) <= near:
                self._type(value, y)
                return

    def _type(self, value: float, y: float) -> None:
        """The editor over the color bar number `value`, at height `y`."""
        left = round(self._areas()[3].left())
        tall = round(QFontMetricsF(self.font()).height() + 8)
        self.editor.fits = lambda typed: typed != 0  # either sign, the same
        self.editor.setGeometry(
            QRect(left, round(y - tall / 2), self.width() - left - 2, tall)
        )
        self.editor.setText(f"{value:.3g}")
        self.editor.show()
        self.editor.setFocus()
        self.editor.selectAll()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        found = self._at(event.position())

        if found is None:
            QToolTip.hideText()
            return

        roi, frame = found
        mean = _number(self.window_means[roi])
        lines = [f"ROI {self.labels[roi]}, {self.word} window {mean}"]

        if frame is not None:
            value = self.values[frame, roi]
            lines.append(f"{_number(value)} at {self.times[frame]:.2f} s")

        for name, values, unit, _ in self.strips:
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
    gets a line, what it says when it has none, its range (`span`; from its
    lines when `None`), and the rows it shares that range with (`group`).
    """

    label: str
    lines: list[Line] = field(default_factory=list)
    zero: bool = False
    note: str = ""
    span: None | tuple[float, float] = None
    group: str = ""


class EndEdit(QLineEdit):
    """
    An end of a range, typed over its number: Return takes it (`typed`),
    if `fits` it; Esc, or a click elsewhere, leaves it as it was.
    """

    typed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.fits = lambda value: True
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.hide()

    def event(self, event) -> bool:  # noqa: D102 (Qt's)
        # Esc is this one's, not the window's (which clears the selection)
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and event.key() == Qt.Key.Key_Escape
        ):
            event.accept()
            return True

        return super().event(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            return

        if event.key() not in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            super().keyPressEvent(event)
            return

        try:
            value = float(self.text().strip().replace("−", "-"))
        except ValueError:
            value = math.nan

        if not (math.isfinite(value) and self.fits(value)):
            self.selectAll()  # to type again
            return

        self.hide()
        self.typed.emit(value)

    def focusOutEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        super().focusOutEvent(event)
        self.hide()


class TracePlots(QWidget):
    """
    Rows of lines over the same times (`set_plots`), each with its label and
    range at the left (a trial far out of it is cut), the odor shaded while
    on, the seconds under the last row, and the legend above, after the
    unit. A solid line in the color of the text marks the time the map
    shows (`moment`, a frame). Hovering marks the time, fainter, and names
    the values of the row there; a click or a drag picks the time
    (`moment_picked(frame)`).

    The rows of a group share a range, which the mouse changes: the wheel
    over a row zooms it around the pointer, a drag on the numbers at the
    left moves it, and a double-click on one of them types it (`EndEdit`).
    Each change says the new range (`spans_changed({group: span})`).
    """

    moment_picked = Signal(int)
    spans_changed = Signal(dict)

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
        self.unit = ""
        self.ranges: list[None | tuple[float, float]] = []
        self.marker: None | float = None
        self.moment: None | int = None
        self._picture: None | QPixmap = None
        self._moving: None | tuple[int, float, tuple[float, float]] = None
        self._typing: tuple[int, int] = (0, 0)  # the row, and its end (high 1)
        self.editor = EndEdit(self)
        self.editor.typed.connect(self._typed)
        self.setMouseTracking(True)
        self.setMinimumHeight(3 * self.ROW_MIN_PX + self.LEGEND_PX + self.AXIS_PX)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_plots(
        self,
        times: np.ndarray,
        window: tuple[float, float],
        rows: list[PlotRow],
        legend: list[tuple[QPen, str]],
        unit: str = "",
    ) -> None:
        self.times, self.window, self.rows, self.legend = times, window, rows, legend
        self.unit = unit
        self.ranges = []

        for row in rows:
            if row.span is not None:
                self.ranges.append(row.span)
                continue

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

    def set_moment(self, moment: None | int) -> None:
        self.moment = moment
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

        text = self.palette().color(QPalette.ColorRole.WindowText)
        marks = []

        if self.moment is not None and len(self.times):
            marks.append((float(self.times[self.moment]), QPen(text, 2)))

        if self.marker is not None and len(self.times):
            marks.append((self.marker, _pen(text, 1, HOVER_ALPHA)))

        for time, pen in marks:
            painter.setPen(pen)

            for area in self._areas():
                x = self._x(area, time)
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

            if span is None or not row.lines:
                painter.drawText(area, Qt.AlignmentFlag.AlignCenter, row.note)

            if span is None:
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

        for second in time_ticks(self.times[0], self.times[-1], last.width()):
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
        painter.setPen(text)
        painter.drawText(
            QRectF(0, 0, self.LEFT_PX - 8, self.LEGEND_PX - 4),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            self.unit,
        )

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

    def _frame_at(self, x: float) -> None | int:
        """The frame at `x`, on the plots, if any."""
        area = self._areas()[0]

        if not len(self.times) or not (area.left() <= x <= area.right()):
            return None

        first, last = float(self.times[0]), float(self.times[-1])
        time = first + (x - area.left()) / area.width() * (last - first)

        return int(np.abs(self.times - time).argmin())

    def _row_at(self, y: float) -> None | int:
        """The row at height `y` with a range, if any."""
        for index, (area, span) in enumerate(zip(self._areas(), self.ranges)):
            if span is not None and area.top() <= y <= area.bottom():
                return index

        return None

    def _set_span(self, index: int, span: tuple[float, float]) -> None:
        """
        The range of row `index`, and of the rows of its group, at `span`,
        if it is one (its low under its high); said with `spans_changed`.
        """
        low, high = float(span[0]), float(span[1])

        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            return

        group = self.rows[index].group

        for other, row in enumerate(self.rows):
            if other == index or (group and row.group == group):
                row.span = self.ranges[other] = (low, high)

        self._picture = None
        self.update()

        if group:
            self.spans_changed.emit({group: (low, high)})

    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        """The range of the row under the pointer, zoomed around it."""
        y = event.position().y()
        index = self._row_at(y)
        steps = event.angleDelta().y() / 120  # a notch is 120

        if index is None or not steps:
            event.ignore()
            return

        area, (low, high) = self._areas()[index], self.ranges[index]
        at = low + (area.bottom() - y) / area.height() * (high - low)
        scale = ZOOM_STEP**steps
        self._set_span(index, (at - (at - low) * scale, at + (high - at) * scale))
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self._moving = None  # a drag let go outside, say

        if event.button() != Qt.MouseButton.LeftButton:
            return

        position = event.position()

        if position.x() < self.LEFT_PX:  # on the numbers: a drag moves them
            index = self._row_at(position.y())

            if index is not None:
                self._moving = (index, position.y(), self.ranges[index])

            return

        frame = self._frame_at(position.x())

        if frame is not None:
            self.moment_picked.emit(frame)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self._moving = None

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        """On the top or the bottom number at the left of a row: type it."""
        position = event.position()
        index = self._row_at(position.y())

        if index is None or position.x() >= self.LEFT_PX:
            return

        area = self._areas()[index]
        tall = QFontMetricsF(self.font()).height() + 4

        if position.y() <= area.top() + tall:
            self._type(index, 1)
        elif position.y() >= area.bottom() - tall:
            self._type(index, 0)

    def _type(self, index: int, end: int) -> None:
        """The editor over the `end` number (0 low, 1 high) of row `index`."""
        area, span = self._areas()[index], self.ranges[index]
        tall = round(QFontMetricsF(self.font()).height() + 8)
        top = round(area.top()) if end else round(area.bottom()) - tall
        self._typing = (index, end)
        other = span[1 - end]
        self.editor.fits = (lambda v: v < other) if end == 0 else (lambda v: v > other)
        self.editor.setGeometry(QRect(2, top, self.LEFT_PX - 6, tall))
        self.editor.setText(f"{span[end]:.3g}")
        self.editor.show()
        self.editor.setFocus()
        self.editor.selectAll()

    def _typed(self, value: float) -> None:
        index, end = self._typing

        if index < len(self.ranges) and self.ranges[index] is not None:
            span = list(self.ranges[index])
            span[end] = value
            self._set_span(index, (span[0], span[1]))

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if not len(self.times):
            return

        position = event.position()

        if self._moving is not None and event.buttons() & Qt.MouseButton.LeftButton:
            index, start, (low, high) = self._moving
            area = self._areas()[index]
            shift = (position.y() - start) / area.height() * (high - low)
            self._set_span(index, (low + shift, high + shift))
            return

        if event.buttons() & Qt.MouseButton.LeftButton:  # a drag: the time
            frame = self._frame_at(position.x())

            if frame is not None:
                self.moment_picked.emit(frame)

            return

        # On the numbers at the left, a drag moves the range
        if position.x() < self.LEFT_PX and self._row_at(position.y()) is not None:
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        else:
            self.unsetCursor()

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
    `show_image` shows the mean image at a gamma and a brightness;
    `fit_shown` and `fit_all` fit the ranges of the plots. `changed` fires
    as ROIs are selected or let go, and as the map shows another time.
    """

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.traces: None | RoiTraces = None
        self.path: None | Path = None
        self.levels: None | np.ndarray = None  # the mean image (`levels16`)
        self.look = (0.5, 1.0)  # its gamma and brightness
        self.where: None | np.ndarray = None  # 1 + the ROI of each pixel
        self.pixels: list[np.ndarray] = []
        self.middles = np.zeros((0, 2))  # of each ROI, as (row, column)
        self.neuropils: list[np.ndarray] = []
        self.about: dict = {}
        self.conditions: list[tuple[str, np.ndarray]] = []
        self.odors: list[tuple[str, np.ndarray]] = []  # of the condition shown
        self.groups: list[np.ndarray] = []  # every odor in every condition
        self.word = "odor"  # what the stimulus is called (`stimulus_word`)
        self.strips: list[tuple[str, np.ndarray, str, tuple]] = []
        self.selected: list[int] = []  # ROIs (columns of F), in order
        self.slots: dict[int, int] = {}  # the color of each, by ROI
        self.moment: None | int = None  # the frame on the map, if any
        self.shown: dict = {}  # what `refresh` worked out
        self.loader: None | _Loader = None
        self._parts: dict[tuple, np.ndarray] = {}  # by part, measure, and a
        self._limits: dict[tuple, float] = {}  # by measure and a
        self.typed_limit: None | float = None  # the colors as typed, if so
        self._order: None | tuple[tuple, np.ndarray] = None  # by its reference
        self.spans: dict[str, None | tuple[float, float]] = {}  # by plot group
        self._spans_for: None | str = None  # the measure they are in
        self._outlines: dict[int, tuple[QPainterPath, QRectF]] = {}

        self.refreshing = QTimer(self)
        self.refreshing.setSingleShot(True)
        self.refreshing.setInterval(0)  # the latest of a drag, not every one
        self.refreshing.timeout.connect(self.refresh)

        self.canvas = TraceCanvas()
        self.canvas.clicked.connect(self._clicked)
        self.canvas.boxed.connect(self._boxed)
        self.heatmap = TraceHeatmap()
        self.heatmap.picked.connect(self.pick)
        self.heatmap.limit_typed.connect(self._limit_typed)
        self.plots = TracePlots()
        self.plots.moment_picked.connect(self.show_moment)
        self.plots.spans_changed.connect(lambda spans: self.spans.update(spans))
        self.line = QLabel("")
        self.line.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(self.canvas)
        left.addWidget(self.plots)
        left.setChildrenCollapsible(False)
        left.setSizes([320, 480])
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(self.heatmap)
        split.setChildrenCollapsible(False)
        split.setSizes([800, 420])

        # A line between the parts, lit up under the mouse by
        # `style.window_stylesheet` (the macOS style leaves the hover events
        # of splitter handles off)
        for splitter in (left, split):
            splitter.setObjectName("traces")
            splitter.setHandleWidth(5)
            splitter.handle(1).setAttribute(Qt.WidgetAttribute.WA_Hover)

        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self._controls())
        column.addWidget(split, stretch=1)
        column.addWidget(self.line)
        self._enable()

    def _controls(self) -> QWidget:
        """
        Above, the trials shown and how, and at the right (above the
        heatmap) what sorts it.
        """
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 6)
        row.setSpacing(6)  # a Mac has more, and the window would be too wide
        self.condition = QComboBox()
        self.condition.currentIndexChanged.connect(self._condition_changed)
        self.odor = QComboBox()
        self.odor.currentIndexChanged.connect(lambda _: self.refreshing.start())
        self.measure = QComboBox()
        self.measure.addItems(list(MEASURES))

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
        self.sort_condition = QComboBox()
        self.sort_odor = QComboBox()

        for box in (self.sort_condition, self.sort_odor):
            box.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            box.setMinimumContentsLength(12)
            box.currentIndexChanged.connect(lambda _: self.refreshing.start())

        for name, control in (
            ("Condition", self.condition),
            ("Odor", self.odor),
            ("Measure", self.measure),
            ("Neuropil", self.neuropil),
        ):
            label = QLabel(name)
            row.addWidget(label)
            row.addWidget(control)
            row.addSpacing(12)

            if control is self.odor:
                self.odor_name = label

        row.insertWidget(row.count() - 1, self.neuropil_line)
        row.addStretch(1)
        row.addWidget(QLabel("Sort by"))
        row.addWidget(self.sort_condition)
        row.addWidget(self.sort_odor)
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
        self.middles = middles(self.pixels, self.where.shape[1])
        self.levels = result["levels"]
        self.strips = strips(self.traces)
        self.selected, self.slots, self.shown, self.moment = [], {}, {}, None
        self._parts, self._limits, self._outlines = {}, {}, {}
        self._order, self._spans_for, self.typed_limit = None, None, None
        self.canvas.fit()
        self.show_image()
        self.word = self.heatmap.word = stimulus_word(self.traces)
        self.odor_name.setText(self.word.capitalize())
        self.conditions = conditions(self.traces)
        found = [odor_trials(self.traces, among) for _, among in self.conditions]
        self.groups = [trials for odors in found for _, trials in odors]
        every = np.ones(len(self.traces.acq_ids), bool)
        names = [name for name, _ in odor_trials(self.traces, every)]

        with QSignalBlocker(self.condition):
            self.condition.clear()
            self.condition.addItems([name for name, _ in self.conditions])

        # Sorted by the odor shown in the first condition, at first
        with QSignalBlocker(self.sort_condition):
            self.sort_condition.clear()
            self.sort_condition.addItem(CURRENT_CONDITION, None)

            for index, (name, _) in enumerate(self.conditions):
                self.sort_condition.addItem(name, index)

            self.sort_condition.setCurrentIndex(1)

        with QSignalBlocker(self.sort_odor):
            self.sort_odor.clear()

            current = f"Current {self.word}"
            self.sort_odor.addItem(current, CURRENT_ODOR)

            for name in (OVERALL, *names):
                self.sort_odor.addItem(name, name)

        self._condition_changed()
        self._enable()
        self.changed.emit()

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

            for name, _ in self.odors:
                self.odor.addItem(name, name)

            found = self.odor.findData(kept)
            self.odor.setCurrentIndex(max(found, 0))

        self.refresh()

    def _neuropil_moved(self, position: int) -> None:
        self.neuropil_line.setText(f"{position * NEUROPIL_STEP:.2f}")
        self.refreshing.start()

    def _neuropil(self) -> float:
        """a, as the slider has it."""
        return round(self.neuropil.value() * NEUROPIL_STEP, 6)

    def step_odor(self, step: int) -> None:
        """The odor `step` on in the list (back, if negative), round it."""
        count = self.odor.count()

        if self.traces is not None and count:
            self.odor.setCurrentIndex((self.odor.currentIndex() + step) % count)

    def show_moment(self, frame: None | int) -> None:
        """The map at `frame`, or (`None`) the odor window."""
        self.moment = frame
        self._paint_map()
        self.heatmap.set_moment(frame)
        self.plots.set_moment(frame)
        self.changed.emit()

    def show_window(self) -> None:
        """The odor window on the map, not a time."""
        self.show_moment(None)

    def step_moment(self, step: int) -> None:
        """
        The time on the map `step` frames on (back, if negative), from the
        odor onset when the map shows the odor window.
        """
        if self.traces is None:
            return

        times = self.traces.times

        if self.moment is None:
            self.show_moment(int(np.abs(times).argmin()))
        else:
            self.show_moment(min(max(self.moment + step, 0), len(times) - 1))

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

    def _boxed(self, box: QRectF) -> None:
        """
        A rectangle drawn on the map: the ROIs whose middles are in it join
        the selection, in their order.
        """
        rows, columns = self.middles.T
        inside = (
            (box.top() <= rows)
            & (rows <= box.bottom())
            & (box.left() <= columns)
            & (columns <= box.right())
        )
        chosen = set(self.selected)
        added = [int(roi) for roi in np.flatnonzero(inside) if roi not in chosen]

        if added:
            self.selected += added
            self._selection_changed()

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
        self.changed.emit()

    def _enable(self) -> None:
        ready = self.traces is not None

        for control in (
            self.condition,
            self.odor,
            self.measure,
            self.neuropil,
            self.sort_condition,
            self.sort_odor,
        ):
            control.setEnabled(ready)

    # ----------------------------------------------------------------- #
    # Working out
    # ----------------------------------------------------------------- #

    def _part(self, part: str) -> np.ndarray:
        """
        `part_signals` of `part` for the measure (and a) chosen, kept (a
        single a of the corrected at a time).
        """
        measure, neuropil = self.measure.currentText(), self._neuropil()
        key = (part, measure, neuropil if part == CORRECTED else None)

        if key not in self._parts:
            if part == CORRECTED:
                self._parts = {k: v for k, v in self._parts.items() if k[0] != part}

            self._parts[key] = part_signals(self.traces, part, measure, neuropil)

        return self._parts[key]

    def _sorted(self, corrected: np.ndarray) -> np.ndarray:
        """
        The order of the heatmap, by the reference above it. It is worked
        out again only as the reference or the measure changes (or, for
        `CURRENT_ODOR` and `CURRENT_CONDITION`, the trials shown), so the
        slider never shuffles the rows.
        """
        shown = self.shown
        condition = self.sort_condition.currentData()
        condition = shown["condition"] if condition is None else condition
        odor = self.sort_odor.currentData()
        odor = shown["odor"] if odor in (None, CURRENT_ODOR) else odor
        key = (shown["measure"], condition, odor)

        if self._order is None or self._order[0] != key:
            traces = self.traces
            _, among = self.conditions[condition]
            odors = dict(odor_trials(traces, among))

            if odor == OVERALL and odors:
                values = strongest(traces, corrected, list(odors.values()))
            else:
                # An odor the condition did not have: the trials shown
                trials = odors.get(odor, shown["trials"])
                means = corrected[trials].mean(axis=0)
                window = odor_window(traces, trials)
                values = window_means(means, traces.times, window)

            self._order = (key, sorted_rois(values))

        return self._order[1]

    def _fitted(
        self, percent: float, trials: bool = True
    ) -> dict[str, None | tuple[float, float]]:
        """
        The ranges of the plots of z-scores (`z`, together) and of the
        wheel speed that hold the means of every ROI, odor, and condition
        but `percent` of the ROIs furthest out each way, and with `trials`,
        the middle of the trials (`kept_span`); the wheel speed holds
        `WHEEL_LEAST` at the least.
        """
        z = _union(
            *(
                kept_span(self._part(part), self.groups, trials, percent=percent)
                for part in (CELL, NEUROPIL, CORRECTED)
            )
        )
        wheel = self.traces.wheel
        moved = (
            None
            if wheel is None
            else kept_span(wheel, self.groups, trials, least=WHEEL_LEAST)
        )

        return {"z": z, "wheel": moved}

    def fit_shown(self) -> None:
        """
        The ranges of the plots to every line they show, in the trials
        shown: each trial of the selected ROIs (past the colors, the mean of
        each ROI), and of the wheel speed (`held_span`). With none selected,
        the z-scores keep theirs.
        """
        shown, traces = self.shown, self.traces

        if not shown or traces is None:
            return

        trials = shown["trials"]
        fitted = {}

        if self.selected:
            chosen = np.array(self.selected)
            lines = [
                self._part(part)[trials][:, :, chosen]
                for part in (CELL, NEUROPIL, CORRECTED)
            ]

            if self._many():  # the mean of each ROI, not its trials
                lines = [values.mean(axis=0) for values in lines]

            fitted["z"] = held_span(*lines)

        if traces.wheel is not None:
            fitted["wheel"] = held_span(traces.wheel[trials], least=WHEEL_LEAST)

        self.spans.update({k: span for k, span in fitted.items() if span is not None})
        self._plot()

    def fit_all(self) -> None:
        """
        The ranges of the plots to the means of every ROI, odor, and
        condition, and of the wheel speed (`_fitted`, leaving none out); a
        single trial may go past them.
        """
        if self.shown and self.traces is not None:
            self.spans.update(self._fitted(0.0, trials=False))
            self._plot()

    def _limit_typed(self, limit: float) -> None:
        """The colors as far as `limit` each way, until fitted again."""
        self.typed_limit = limit
        self.refresh()

    def fit_colors(self) -> None:
        """The colors as far as the odor window means go (`color_limit`)."""
        if self.typed_limit is not None:
            self.typed_limit = None
            self.refresh()

    def show_mean(self, shown: bool) -> None:
        """The mean image under the ROIs, or black (and their fills opaque)."""
        self.canvas.image_shown = shown
        self._paint_map()
        self.canvas.update()

    # ----------------------------------------------------------------- #
    # Showing
    # ----------------------------------------------------------------- #

    def refresh(self) -> None:
        """Work out what the controls say, and show it everywhere."""
        traces = self.traces

        if traces is None or not self.odors:
            return

        measure, neuropil = self.measure.currentText(), self._neuropil()
        corrected = self._part(CORRECTED)

        if (measure, neuropil) not in self._limits:
            limit = color_limit(traces, corrected, self.groups)
            self._limits[(measure, neuropil)] = limit

        condition = max(0, self.condition.currentIndex())
        odor, trials = self.odors[max(0, self.odor.currentIndex())]
        means = corrected[trials].mean(axis=0)
        window = odor_window(traces, trials)
        in_window = window_means(means, traces.times, window)
        self.shown = {
            "measure": measure,
            "neuropil": neuropil,
            "condition": condition,
            "odor": odor,
            "trials": trials,
            "means": means,
            "window": window,
            "window_means": in_window,
            "limit": self.typed_limit or self._limits[(measure, neuropil)],
        }
        self.shown["order"] = self._sorted(corrected)
        self.heatmap.set_data(
            means,
            self.shown["order"],
            self.shown["limit"],
            traces.times,
            window,
            in_window,
            traces.roi_labels,
            self.strips,
            measure,
        )
        self.heatmap.set_moment(self.moment)
        self._paint_map()
        self._mark()
        self._plot()
        self._say()

    def _paint_map(self) -> None:
        """
        The ROIs in the colors of their means in the odor window (or at the
        time shown), the selected outlined.
        """
        shown = self.shown

        if self.where is None or not shown:
            return

        if self.moment is None:
            values = shown["window_means"]
            start, end = shown["window"]
            window = f"{self.word.capitalize()} window"
            self.canvas.caption = f"{window} ({start:g}–{end:.1f} s)"
        else:
            values = shown["means"][self.moment]
            time = f"{self.traces.times[self.moment]:.2f}".replace("-", "−")
            self.canvas.caption = f"At {time} s"

        count = len(self.pixels)
        table = np.zeros((count + 1, 4), np.uint8)
        table[1:, :3] = diverging(values, shown["limit"])
        alpha = FILL_ALPHA if self.canvas.image_shown else 255
        table[1:, 3] = np.where(np.isfinite(values), alpha, 0)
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
        """
        The selected ROIs, at the left of their rows of the heatmap, on the
        window: in the colors for its theme, or in the text color past them.
        """
        if self._many():
            text = self.palette().color(QPalette.ColorRole.WindowText)
            self.heatmap.set_marks({roi: text for roi in self.selected})
            return

        colors = SLOTS["dark" if style.is_dark() else "light"]
        self.heatmap.set_marks(
            {roi: QColor(colors[self.slots[roi]]) for roi in self.selected}
        )

    def _plot(self) -> None:
        """
        The plots of the selected ROIs (the cell, its neuropil, and the
        corrected), and the wheel speed, in the trials shown; no plot of the
        wheel speed when the file has none.
        """
        shown, traces = self.shown, self.traces

        if not shown or traces is None:
            return

        palette = self.palette()
        text = palette.color(QPalette.ColorRole.WindowText)
        behind = palette.color(QPalette.ColorRole.Window)
        colors = SLOTS["dark" if style.is_dark() else "light"]
        trials = shown["trials"]

        if self._spans_for != shown["measure"]:  # new traces, or a new measure
            self.spans.update(self._fitted(START_PERCENT))
            self._spans_for = shown["measure"]

        rows = [
            PlotRow(part, zero=True, span=self.spans["z"], group="z")
            for part in (CELL, NEUROPIL, CORRECTED)
        ]
        wheel = traces.wheel
        has_wheel = wheel is not None and bool(np.isfinite(wheel).any())

        if has_wheel:
            rows.append(
                PlotRow(
                    "Wheel (cm/s)",
                    zero=True,
                    note="No wheel speed",
                    span=self.spans["wheel"],
                    group="wheel",
                )
            )

        legend: list[tuple[QPen, str]] = []
        parts = [self._part(part) for part in (CELL, NEUROPIL, CORRECTED)]

        if not self.selected:
            rows[0].note = "Select ROIs on map or heatmap"
        elif self._many():
            chosen = np.array(self.selected)
            each = _pen(style.mix(text, behind, 0.75), 1)  # opaque: no pile-up
            name = f"Mean of {len(chosen)} ROIs"

            for row, signals in zip(rows, parts):
                means = signals[trials][:, :, chosen].mean(axis=0)
                row.lines += [Line(means[:, i], each) for i in range(len(chosen))]
                mean = np.nanmean(means, axis=1)
                row.lines.append(Line(mean, _pen(text, 2.5), name))

            legend += [(_pen(text, 2.5), name), (each, "Each ROI")]
        else:
            names = {roi: f"ROI {traces.roi_labels[roi]}" for roi in self.selected}

            for row, signals in zip(rows, parts):
                for roi in self.selected:  # the trials under every mean
                    faint = _pen(colors[self.slots[roi]], 1, TRIAL_ALPHA)
                    row.lines += [
                        Line(trial, faint, spread=True)
                        for trial in signals[trials, :, roi]
                    ]

                for roi in self.selected:
                    mean = signals[trials, :, roi].mean(axis=0)
                    pen = _pen(colors[self.slots[roi]], 2)
                    row.lines.append(Line(mean, pen, names[roi]))

            legend += [(_pen(colors[self.slots[r]], 2), names[r]) for r in names]
            legend.append((_pen(text, 1, TRIAL_ALPHA), "Trials"))

        # In the trials shown, which may have none of it
        if has_wheel and np.isfinite(wheel[trials]).any():
            faint = _pen(text, 1, TRIAL_ALPHA)
            rows[3].lines += [Line(t, faint, spread=True) for t in wheel[trials]]
            rows[3].lines.append(
                Line(np.nanmean(wheel[trials], axis=0), _pen(text, 2), "Wheel")
            )

        self.plots.set_plots(
            traces.times, shown["window"], rows, legend, shown["measure"]
        )
        self.plots.set_moment(self.moment)

    def _say(self) -> None:
        """What is shown, and whose ROIs, under the page."""
        shown, about = self.shown, self.about
        count = len(shown["trials"])
        who = str(about.get("user") or "someone")
        when = str(about.get("submitted_at") or "")[:16].replace("T", " at ")
        self.line.setText(
            f"{count} {'trial' if count == 1 else 'trials'}, {self.word} on for "
            f"{shown['window'][1]:.1f} s; {len(self.pixels)} ROIs submitted by "
            f"{who}" + (f" on {when}" if when else "")
        )
