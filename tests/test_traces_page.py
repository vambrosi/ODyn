"""
`odyn.app.traces_page`, offscreen: the trace page of the curation window,
on a traces file written by hand (ten ROIs, in two conditions and two
programs, two odors each), with its conditions, odors, and parts, the
colors of the means in the odor window, the order of the heatmap and the
ranges of the plots (the same for every odor and condition), the
selection, the time on the map, and the steps and keys of the window.
"""

import json
import os
import time

import h5py
import numpy as np
import pandas as pd
import pytest
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Needs Qt and the system libraries it loads: skipped where either is missing
try:
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import (
        QColor,
        QKeySequence,
        QMouseEvent,
        QPalette,
        QWheelEvent,
    )
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QSplitter

except ImportError as error:  # a missing library, not a missing module
    pytest.skip(f"Qt cannot load here: {error}", allow_module_level=True)

from odyn.app.canvas import CellCanvas  # noqa: E402
from odyn.app.curation_window import TRACES_STEP, CurationWindow  # noqa: E402
from odyn.app.style import window_colors, window_stylesheet  # noqa: E402
from odyn.app.traces_page import (  # noqa: E402
    ABOVE,
    ALL_TRIALS,
    BELOW,
    CELL,
    CORRECTED,
    MIDDLE,
    NEUROPIL,
    NO_CONDITION,
    NO_TRACES,
    OLD_TRACES,
    OVERALL,
    START_PERCENT,
    ZOOM_STEP,
    TracesPage,
    conditions,
    diverging,
    grays,
    held_span,
    kept_span,
    load,
    NO_ODOR,
    odor_trials,
    part_signals,
    rounded_up,
    strips,
    time_ticks,
    TICK_PX,
)
from odyn.groups import RoiTraces  # noqa: E402
from odyn.segmentation import Curated, Edits, write_table  # noqa: E402
from test_curation_window import files  # noqa: E402

HEIGHT, WIDTH = 20, 62
ROIS = 10
TIMES = (np.arange(10) - 4) / 2  # 4 frames before the odor, at 2 Hz

# The z-scores while the odor is on, of the cell and the corrected (a = 0.7)
# of ROI `i` (see `write_traces`), and of the neuropil of every ROI
SPREAD = np.std([0, 1, 0, 1], ddof=1)
CORRECTED_SPREAD = np.std([93, 93.86, 93, 93.86], ddof=1)


def change(i, odor="eugenol", condition=0):
    """How much ROI `i` changes while `odor` is on, in `condition`."""
    sign = 1 if odor == "eugenol" else -1
    scale = 1 if condition == 0 else -0.5

    return sign * scale * 2 * (i - 4.5)


def cell_z(i, odor="eugenol", condition=0):
    return (change(i, odor, condition) - 0.5) / SPREAD


def corrected_z(i, odor="eugenol", condition=0):
    return (change(i, odor, condition) - 0.78) / CORRECTED_SPREAD


NEUROPIL_Z = 0.4 / np.std([10, 10.2, 10, 10.2], ddof=1)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def write_traces(folder, version=3, call_id=5, neuropils=None) -> str:
    """
    A traces file of group 1 in `folder/outputs`, and its mask and mean image
    in `folder`: ten ROIs of 2 x 2 pixels in a row; four trials, the first
    two at baseline in program 7 and the last two under ketamine in program
    5, which ran later (the conditions from version 3), of eugenol (odor 3)
    and Acetophenone (odor 4) in turn. Every ROI is 100 and 101 in turn
    before the odor, and while it is on, 100 plus `change`: in the first
    program, from 9 under to 9 over for eugenol (the first lowest), the
    other way round for Acetophenone, and in the second, half of each the
    other way. The neuropil of each is 10 and 10.2 in turn, then 10.5. With
    `neuropils`, how many pixels the neuropil of each ROI had.
    """
    labels = np.zeros((HEIGHT, WIDTH), np.uint32)

    for roi in range(ROIS):
        labels[2:4, 2 + 6 * roi : 4 + 6 * roi] = roi + 1

    cells = labels > 0
    table = pd.DataFrame(
        {
            "label": np.arange(1, ROIS + 1),
            "kind": ["cellpose"] * ROIS,
            "area_um2": np.arange(1, ROIS + 1) * 4.0,
        }
    )
    Curated(labels, cells, table, Edits(), "fingerprint").write(
        folder / "rois.h5",
        user="alice",
        submitted_at="2026-12-01T09:30:00",
        mean_path="mean.tif",
    )
    tifffile.imwrite(folder / "mean.tif", np.arange(HEIGHT * WIDTH).reshape(HEIGHT, -1))

    F = np.zeros((4, len(TIMES), ROIS), np.float32)
    F[:, :4, :] = 100 + np.array([0, 1, 0, 1])[None, :, None]
    Fneu = np.zeros_like(F)
    Fneu[:, :4, :] = 10 + np.array([0, 0.2, 0, 0.2])[None, :, None]
    Fneu[:, 4:, :] = 10.5

    for trial, (odor, condition) in enumerate(
        [("eugenol", 0), ("Acetophenone", 0), ("eugenol", 1), ("Acetophenone", 1)]
    ):
        F[trial, 4:, :] = 100 + change(np.arange(ROIS), odor, condition)

    outputs = folder / "outputs"
    outputs.mkdir(exist_ok=True)
    path = outputs / f"Group_1_20261201_m1_e1_roi_traces_{call_id}.h5"

    with h5py.File(path, "w") as handle:
        handle.create_dataset("F", data=F)
        handle.create_dataset("Fneu", data=Fneu)
        handle.create_dataset("times", data=TIMES)
        handle.create_dataset("acq_ids", data=np.array([1, 2, 3, 4]))
        handle.create_dataset("roi_labels", data=np.arange(1, ROIS + 1))
        handle.create_dataset("odor_ids", data=np.array([3, 4, 3, 4]))
        handle.create_dataset(
            "odors",
            data=np.array(["eugenol", "Acetophenone"] * 2, dtype=object),
            dtype=h5py.string_dtype(),
        )
        if neuropils is not None:
            table["neuropil_pixels"] = neuropils

        write_table(handle.create_group("rois"), table)
        handle.attrs.update(
            {
                "group_id": 1,
                "frame_rate": 2.0,
                "method_call_id": call_id,
                "mask_path": "rois.h5",
                "photobleach_s": 0.0,
                "neuropil": json.dumps(
                    {"gap_um": 1.0, "area_um2": 6.0, "um_per_px": [1.0, 1.0]}
                ),
            }
        )

        if version >= 2:
            handle.create_dataset("wheel", data=np.tile(TIMES, (4, 1)))
            handle.create_dataset("odor_off", data=np.full(4, 2.0))
            handle.create_dataset("program_ids", data=np.array([7, 7, 5, 5]))
            programs = pd.DataFrame(
                {
                    "program_id": [7, 5],
                    "program_name": ["16 odors", "16 odors"],
                    "program_start": ["2026-12-01 10:00:00", "2026-12-01 11:00:00"],
                }
            )
            text = {"program_name": object, "program_start": object}
            write_table(handle.create_group("programs"), programs.astype(text))
            handle.attrs["version"] = version

        if version >= 3:
            handle.create_dataset(
                "conditions",
                data=np.array(["baseline", "baseline", "ket/xyl", "ket/xyl"], object),
                dtype=h5py.string_dtype(),
            )

    return path


def without_odors(path):
    """
    The traces file at `path` with no odor on any trial, as for a stimulus
    of another kind.
    """
    with h5py.File(path, "r+") as handle:
        handle["odor_ids"][...] = -1
        handle["odors"][...] = np.array([""] * 4, object)

    return path


def loaded(app, page: TracesPage, folder, path=None) -> TracesPage:
    """
    `page` once the traces of `folder` are read and shown (from `path`, or
    as `write_traces` writes them).
    """
    page.load(path or write_traces(folder), folder, folder / "mean.tif")
    page.loader.wait()
    app.processEvents()  # what it read comes back through the event loop
    app.processEvents()

    return page


def test_the_trials_are_split_by_condition_or_else_by_program(tmp_path):
    traces = RoiTraces.read(write_traces(tmp_path))

    # The condition noted for each, in the order they first come
    [(before, first), (after, second)] = conditions(traces)
    assert (before, after) == ("baseline", "ket/xyl")
    assert list(first) == [True, True, False, False]
    assert list(second) == [False, False, True, True]

    # Odors by id, each with its trials
    assert [(name, list(trials)) for name, trials in odor_trials(traces, first)] == [
        ("3 - eugenol", [0]),
        ("4 - Acetophenone", [1]),
    ]

    # One with none noted, apart
    traces.acquisitions.loc[2, "condition"] = None
    assert [name for name, _ in conditions(traces)] == [
        "baseline",
        NO_CONDITION,
        "ket/xyl",
    ]

    # None noted (an older file): the programs, in the order they ran;
    # program 7 first, though its id is larger
    older = RoiTraces.read(write_traces(tmp_path, version=2))
    [(one, first), (two, second)] = conditions(older)
    assert (one, two) == ("Program 1", "Program 2")
    assert list(first) == [True, True, False, False]

    # One program, or none known, is all the trials
    older.acquisitions["program_id"] = 7
    assert [name for name, _ in conditions(older)] == [ALL_TRIALS]
    older.programs = None
    [(name, everything)] = conditions(older)
    assert name == ALL_TRIALS and everything.all()


def test_trials_with_no_odor_are_one_stimulus_after_the_odors(tmp_path):
    traces = RoiTraces.read(write_traces(tmp_path))
    traces.acquisitions.loc[4, ["odor_id", "odor"]] = [np.nan, None]
    every = np.ones(4, bool)
    assert [(name, list(trials)) for name, trials in odor_trials(traces, every)] == [
        ("3 - eugenol", [0, 2]),
        ("4 - Acetophenone", [1]),
        (NO_ODOR, [3]),
    ]

    # With no odor at all, every trial of a condition is the stimulus
    stimulus = RoiTraces.read(without_odors(write_traces(tmp_path)))
    [(_, first), _] = conditions(stimulus)
    assert [(name, list(trials)) for name, trials in odor_trials(stimulus, first)] == [
        (NO_ODOR, [0, 1])
    ]


def test_the_wheel_speed_is_plotted_only_when_the_file_has_it(app, tmp_path):
    path = write_traces(tmp_path)

    with h5py.File(path, "r+") as handle:
        handle["wheel"][...] = np.nan

    page = loaded(app, TracesPage(), tmp_path, path)
    page.pick(4)
    page.refresh()
    assert [row.label for row in page.plots.rows] == [CELL, NEUROPIL, CORRECTED]
    assert len(page.plots.ranges) == 3


def test_the_page_names_the_stimulus_when_no_trial_has_an_odor(app, tmp_path):
    path = without_odors(write_traces(tmp_path))
    page = loaded(app, TracesPage(), tmp_path, path)
    assert page.odor_name.text() == "Stimulus"
    assert [page.odor.itemText(i) for i in range(page.odor.count())] == [NO_ODOR]
    assert page.sort_odor.itemText(0) == "Current stimulus"
    assert page.canvas.caption == "Stimulus window (0–2.0 s)"
    assert page.line.text().startswith("2 trials, stimulus on for 2.0 s;")
    assert page.heatmap.word == "stimulus"

    # A file with odors keeps them
    odors = loaded(app, TracesPage(), tmp_path)
    assert odors.odor_name.text() == "Odor"
    assert odors.sort_odor.itemText(0) == "Current odor"


def test_each_part_is_measured_against_its_frames_before_the_odor(tmp_path):
    traces = RoiTraces.read(write_traces(tmp_path))
    cell, neuropil, corrected = (
        part_signals(traces, part, "z-score", 0.7)
        for part in (CELL, NEUROPIL, CORRECTED)
    )

    # Each trial against its own frames before the odor: the cell, the
    # neuropil, and the cell less 0.7 of the neuropil
    np.testing.assert_allclose(cell[0, :4, 9], np.array([-0.5, 0.5] * 2) / SPREAD)
    np.testing.assert_allclose(cell[0, 4:, 9], cell_z(9), rtol=1e-4)
    np.testing.assert_allclose(neuropil[:, 4:, :], NEUROPIL_Z, rtol=1e-4)
    np.testing.assert_allclose(
        corrected[1, 4:, 0], corrected_z(0, "Acetophenone"), rtol=1e-4
    )
    np.testing.assert_allclose(corrected, traces.z_scores(neuropil=0.7))

    # A range holds the means of every group of trials, and the middle of
    # the trials, with 0 in it, padded; at the least `least`
    groups = [np.array([0]), np.array([1])]
    low, high = kept_span(cell[:, :, [9]], groups)
    assert low < cell_z(9, "Acetophenone") < cell_z(9) < high
    assert kept_span(np.full((2, 3), np.nan), groups) is None
    assert kept_span(np.zeros((2, 3)), groups, least=(-2, 10)) == (-2.6, 10.6)

    # Or every value given, the same way
    span = held_span(np.array([1.0, np.nan, 3.0]), np.array([-1.0]))
    assert span == pytest.approx((-1.2, 3.2))
    assert held_span(np.full(3, np.nan)) is None
    assert held_span(np.zeros(2), least=(-2, 10)) == pytest.approx((-2.6, 10.6))


def test_the_time_axis_marks_as_many_times_as_fit():
    # A trial of 10 s, wide: every half second; narrow: every 5
    assert time_ticks(-2, 7.5, 1000) == [x / 2 for x in range(-4, 16)]
    assert time_ticks(-2, 7.5, 200) == [0, 5]

    # A grab of 7.5 minutes: every 50 s, at most
    assert time_ticks(-59, 390, 800) == list(range(-50, 351, 50))

    # Steps under a second are marked as typed, and nothing fits no room
    assert time_ticks(0, 0.3, 3 * TICK_PX) == [0.0, 0.1, 0.2, 0.3]
    assert time_ticks(0, 0, 100) == [] and time_ticks(0, 10, 0) == []

    # Never closer than TICK_PX, whatever the span and width
    for span in (0.7, 9.5, 23, 449, 3600):
        for width in (150, 400, 1333):
            marks = time_ticks(-span / 5, span, width)
            assert np.diff(marks).min(initial=np.inf) * width / (1.2 * span) >= TICK_PX


def test_the_colors_run_from_gray_at_0_to_each_end_at_the_limit():
    colors = diverging(np.array([0.0, 2.0, -2.0, 5.0, np.nan]), limit=2.0)
    expected = [QColor(c).getRgb()[:3] for c in (MIDDLE, ABOVE[-1], BELOW[-1])]
    assert [tuple(color) for color in colors[:3]] == expected
    assert tuple(colors[3]) == tuple(colors[1])  # past the limit: the end
    assert tuple(colors[4]) == (0, 0, 0)  # no value: black

    # Limits round up to a step, so the color bar reads
    assert [rounded_up(v) for v in (3.7, 0.012, 12.0, 6.0, 0.0)] == [
        4.0,
        0.015,
        15.0,
        6.0,
        1.0,
    ]

    # The strips go from dark to light over a range of their own
    shades = grays(np.array([-1.0, 0.0, 0.5, 1.0, 2.0, np.nan]), 0.0, 1.0)[:, 0]
    assert list(shades) == [0x38, 0x38, 0x8F, 0xE6, 0xE6, 0]


def test_the_page_shows_the_odor_window_of_every_roi(app, tmp_path):
    page = loaded(app, TracesPage(), tmp_path)
    assert [page.condition.itemText(i) for i in range(2)] == ["baseline", "ket/xyl"]
    assert page.odor.currentText() == "3 - eugenol"
    assert [page.measure.itemText(i) for i in range(page.measure.count())] == [
        "z-score"
    ]
    assert page.neuropil_line.text() == "0.70"

    # Sorted by the mean in the odor window of the odor shown, in the first
    # condition: the last ROI goes up most for eugenol. The colors go as far
    # as the largest mean in the odor window of any odor in any condition
    assert list(page.heatmap.order) == list(range(ROIS))[::-1]
    assert page.shown["limit"] == rounded_up(abs(corrected_z(0))) == 20.0
    np.testing.assert_allclose(page.shown["window"], (0.0, 2.0))

    # On the map, the first ROI blue and the last red, over the image
    overlay = page.canvas.overlay
    first, last = overlay.pixelColor(2, 2), overlay.pixelColor(2 + 6 * 9, 2)
    assert first.blue() > first.red() and last.red() > last.blue()
    assert overlay.pixelColor(0, 10).alpha() == 0  # no ROI there
    assert page.canvas.caption == "Odor window (0–2.0 s)"
    assert page.line.text() == (
        "1 trial, odor on for 2.0 s; 10 ROIs submitted by alice on 2026-12-01 "
        "at 09:30"
    )

    # The strips: the area, and the neuropil over the brightness
    [(area, areas, unit, _), (ratio, ratios, _, span)] = strips(page.traces)
    assert (area, unit, ratio, span) == ("Area", "µm²", "Fneu/F", (0.0, 1.0))
    assert areas[2] == 12.0 and 0.09 < ratios[0] < 0.11


def test_the_heatmap_keeps_the_order_of_its_reference(app, tmp_path):
    page = loaded(app, TracesPage(), tmp_path)
    up = list(range(ROIS))  # the first ROI first: Acetophenone

    # The odor shown sorts it, in the first condition whatever is shown
    page.odor.setCurrentIndex(page.odor.findData("3 - eugenol"))
    page.refresh()
    assert list(page.heatmap.order) == up[::-1]
    page.condition.setCurrentIndex(1)  # where eugenol does the opposite
    assert list(page.heatmap.order) == up[::-1]

    # The condition shown, or an odor of its own
    page.sort_condition.setCurrentIndex(page.sort_condition.findData(None))
    page.refresh()
    assert list(page.heatmap.order) == up
    page.sort_condition.setCurrentIndex(1)
    page.sort_odor.setCurrentIndex(page.sort_odor.findData("4 - Acetophenone"))
    page.refresh()
    assert list(page.heatmap.order) == up

    # Each ROI by its largest mean in the odor window to any odor, up or
    # down: the least changing first, as the larger of each pair goes down
    page.sort_odor.setCurrentIndex(page.sort_odor.findData(OVERALL))
    page.refresh()
    assert list(page.heatmap.order) == [4, 5, 3, 6, 2, 7, 1, 8, 0, 9]

    # The slider never shuffles the rows: not worked out again
    kept = page.heatmap.order
    page.neuropil.setValue(0)
    page.refresh()
    assert page.heatmap.order is kept


def test_the_plots_keep_their_ranges_for_every_roi_odor_and_condition(app, tmp_path):
    page = loaded(app, TracesPage(), tmp_path)
    ranges = list(page.plots.ranges)  # set before any ROI is selected
    page.pick(9)
    assert page.plots.ranges == ranges

    # The three of z-scores share one, which holds every ROI here, to every
    # odor; the wheel speed has its own, which holds -2 to 10
    assert ranges[0] == ranges[1] == ranges[2] == page.spans["z"]
    assert ranges[0][0] < corrected_z(9, "Acetophenone") < corrected_z(9) < ranges[0][1]
    assert ranges[0][0] < corrected_z(0) < corrected_z(0, "Acetophenone") < ranges[0][1]
    assert ranges[1][1] > NEUROPIL_Z
    assert ranges[3] == page.spans["wheel"]
    assert ranges[3][0] < -2 and ranges[3][1] > 10

    for condition in (0, 1):
        page.condition.setCurrentIndex(condition)

        for odor in range(page.odor.count()):
            page.odor.setCurrentIndex(odor)
            page.refresh()
            assert page.plots.ranges == ranges

    # Each plot: the trials of the ROI under their mean, lighter
    assert [row.label for row in page.plots.rows] == [
        CELL,
        NEUROPIL,
        CORRECTED,
        "Wheel (cm/s)",
    ]
    assert [line.name for line in page.plots.rows[2].lines] == ["", "ROI 10"]
    assert [name for _, name in page.plots.legend] == ["ROI 10", "Trials"]
    assert page.plots.unit == "z-score"

    # Whatever ROIs are selected
    page.pick(4)
    page.pick(0, add=True)
    assert page.plots.ranges == ranges
    page.select_all()
    assert page.plots.ranges == ranges

    # At first, 10% of the ROIs furthest out each way are left out: the
    # means of ten far out of 110 leave the range within those of the
    # others. Fitted to all, none is
    cell = part_signals(page.traces, CELL, "z-score", 0.7)
    many = np.concatenate([cell] * 10, axis=2)
    far = cell[:, :, :10] * 50
    farther = np.concatenate([many, far], axis=2)
    low, high = kept_span(farther, page.groups, False, percent=START_PERCENT)
    widest = kept_span(many, page.groups, False)
    assert widest[0] <= low and high <= widest[1]
    means = np.stack([far[group].mean(axis=0) for group in page.groups])
    low, high = kept_span(farther, page.groups, False)
    assert low < np.nanmin(means) and np.nanmax(means) < high


def send_wheel(plots, row: int, notches: float, at: float = 0.5) -> None:
    """The mouse wheel over `row` of `plots`, `at` down its height."""
    area = plots._areas()[row]
    point = QPointF(area.center().x(), area.top() + at * area.height())
    event = QWheelEvent(
        point,
        QPointF(plots.mapToGlobal(point.toPoint())),
        QPoint(),
        QPoint(0, round(120 * notches)),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(plots, event)


def send_drag(widget, start: QPointF, end: QPointF) -> None:
    """A drag with the left button, from `start` to `end`."""
    left = Qt.MouseButton.LeftButton

    for kind, at, buttons in (
        (QEvent.Type.MouseButtonPress, start, left),
        (QEvent.Type.MouseMove, end, left),
        (QEvent.Type.MouseButtonRelease, end, Qt.MouseButton.NoButton),
    ):
        event = QMouseEvent(
            kind,
            at,
            QPointF(widget.mapToGlobal(at.toPoint())),
            left,
            buttons,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(widget, event)


def test_the_plot_ranges_change_only_as_asked(app, tmp_path):
    page = loaded(app, TracesPage(), tmp_path)
    page.resize(1000, 700)
    page.show()
    app.processEvents()
    page.pick(4)
    plots = page.plots
    first = plots.ranges[0]
    wheel_speed = plots.ranges[3]

    # The wheel over a plot of z-scores zooms the three, around the pointer
    send_wheel(plots, 0, 1)
    low, high = plots.ranges[0]
    assert plots.ranges[1] == plots.ranges[2] == (low, high) == page.spans["z"]
    assert high - low == pytest.approx((first[1] - first[0]) * ZOOM_STEP)
    assert (low + high) / 2 == pytest.approx((first[0] + first[1]) / 2)
    assert plots.ranges[3] == wheel_speed

    # It stays as ROIs, odors, and conditions change
    page.pick(9)
    page.odor.setCurrentIndex(1)
    page.condition.setCurrentIndex(1)
    page.refresh()
    assert plots.ranges[0] == (low, high)

    # Over the wheel speed, only its own
    send_wheel(plots, 3, -2)
    assert plots.ranges[0] == (low, high)
    assert plots.ranges[3] != wheel_speed and plots.ranges[3] == page.spans["wheel"]

    # A drag on the numbers at the left moves the range, by as much as the
    # drag goes over the plot
    area = plots._areas()[1]
    start = QPointF(10, area.center().y())
    send_drag(plots, start, start + QPointF(0, area.height() / 4))
    moved = plots.ranges[0]
    assert moved[1] - moved[0] == pytest.approx(high - low)
    assert moved[0] == pytest.approx(low + (high - low) / 4)
    assert plots.ranges[2] == moved == page.spans["z"]

    # A double-click on the top number types it: a high under the low is
    # not taken, and Esc leaves it as it was
    top = QPoint(20, round(area.top()) + 4)
    QTest.mouseDClick(plots, Qt.MouseButton.LeftButton, pos=top)
    assert plots.editor.isVisible()
    plots.editor.setText(f"{moved[0] - 1:g}")
    QTest.keyClick(plots.editor, Qt.Key.Key_Return)
    assert plots.editor.isVisible() and plots.ranges[0] == moved
    QTest.keyClick(plots.editor, Qt.Key.Key_Escape)
    assert not plots.editor.isVisible() and plots.ranges[0] == moved
    QTest.mouseDClick(plots, Qt.MouseButton.LeftButton, pos=top)
    plots.editor.setText("30")
    QTest.keyClick(plots.editor, Qt.Key.Key_Return)
    assert not plots.editor.isVisible()
    assert plots.ranges[0] == plots.ranges[2] == (moved[0], 30.0) == page.spans["z"]

    # Fitted to every line the plots show (ROI 10, in the trials shown),
    # with 0 in it and 5% more each way; the wheel speed -2 to 10 at least
    page.fit_shown()
    shown = plots.ranges[0]
    drawn = np.hstack([line.values for row in plots.rows[:3] for line in row.lines])
    low, high = min(np.nanmin(drawn), 0), max(np.nanmax(drawn), 0)
    pad = (high - low) * 0.05
    assert shown == pytest.approx((low - pad, high + pad))
    assert shown[0] < corrected_z(9, "Acetophenone", 1) < shown[1]
    speeds = np.hstack([line.values for line in plots.rows[3].lines])
    low, high = min(np.nanmin(speeds), -2), max(np.nanmax(speeds), 10)
    pad = (high - low) * 0.05
    assert plots.ranges[3] == pytest.approx((low - pad, high + pad))

    # Then to the means of every ROI, odor, and condition
    page.fit_all()
    every = plots.ranges[0]
    means = [
        page._part(part)[group].mean(axis=0)
        for part in (CELL, NEUROPIL, CORRECTED)
        for group in page.groups
    ]
    low, high = min(np.nanmin(means), 0), max(np.nanmax(means), 0)
    pad = (high - low) * 0.05
    assert every == pytest.approx((low - pad, high + pad))
    assert every[0] < corrected_z(0) < corrected_z(9) < every[1]
    assert plots.ranges[1] == plots.ranges[2] == every == page.spans["z"]


def test_the_colors_go_as_far_as_typed_on_the_color_bar(app, tmp_path):
    page = loaded(app, TracesPage(), tmp_path)
    page.resize(1000, 700)
    page.show()
    app.processEvents()
    heatmap = page.heatmap
    fitted = page.shown["limit"]
    bar = heatmap._areas()[3]

    def typed(y: float, text: str) -> None:
        spot = QPoint(round(bar.right()) + 8, round(y))
        QTest.mouseDClick(heatmap, Qt.MouseButton.LeftButton, pos=spot)
        assert heatmap.editor.isVisible()
        heatmap.editor.setText(text)
        QTest.keyClick(heatmap.editor, Qt.Key.Key_Return)

    def fill(roi: int) -> QColor:
        row, column = divmod(int(page.pixels[roi][0]), page.where.shape[1])

        return page.canvas.overlay.pixelColor(column, row)

    # 0 is not taken, and Esc leaves the colors as they were
    typed(bar.top(), "0")
    assert heatmap.editor.isVisible()
    QTest.keyClick(heatmap.editor, Qt.Key.Key_Escape)
    assert not heatmap.editor.isVisible() and page.shown["limit"] == fitted

    # The top number typed: as far each way, on the heatmap and the map
    typed(bar.top(), "0.5")
    assert not heatmap.editor.isVisible()
    assert page.shown["limit"] == heatmap.limit == 0.5
    roi = 9
    value = page.shown["window_means"][roi]
    assert fill(roi).getRgb() == (*diverging(np.array([value]), 0.5)[0], 200)

    # It stays as odors, conditions, and a change; the bottom number too,
    # whatever its sign
    page.odor.setCurrentIndex(1)
    page.condition.setCurrentIndex(1)
    page.neuropil.setValue(page.neuropil.value() - 1)
    page.refresh()
    assert page.shown["limit"] == 0.5
    typed(bar.bottom(), "-2")
    assert page.shown["limit"] == heatmap.limit == 2.0

    # Fitted again: as far as the means in the odor window go
    page.fit_colors()
    assert page.shown["limit"] == heatmap.limit == fitted

    # The mean image left out: black under the fills, opaque now
    page.show_mean(False)
    assert not page.canvas.image_shown and fill(roi).alpha() == 255
    page.show_mean(True)
    assert page.canvas.image_shown and fill(roi).alpha() == 200


def test_the_canvas_leaves_its_image_out_as_asked(app):
    canvas = CellCanvas()
    canvas.resize(100, 100)
    canvas.set_image(np.full((10, 10), 200, np.uint8))
    middle = QPoint(50, 50)
    assert canvas.grab().toImage().pixelColor(middle).red() == 200
    canvas.image_shown = False
    assert canvas.grab().toImage().pixelColor(middle).getRgb()[:3] == (0, 0, 0)


def test_the_divisions_light_up_under_the_mouse(app):
    """
    The divisions between the map, the plots, and the heatmap are a line,
    in the highlight color while the mouse is over it, as macOS can stop
    showing the resize cursor once the window is maximized. The test runs
    under the Windows style, which leaves the hover events of the handles
    off as the macOS style does (Fusion turns them on).
    """
    default = app.style().name()
    app.setStyle("Windows")

    try:
        page = TracesPage()
        page.setStyleSheet(window_stylesheet())  # as the curation window
        page.resize(1200, 800)
        page.show()
        assert QTest.qWaitForWindowExposed(page)
        line = QColor(window_colors()["line"])
        splitters = page.findChildren(QSplitter, "traces")
        assert len(splitters) == 2

        window = page.windowHandle()
        # An earlier test can leave the left button down, and the moves would
        # be taken for a drag
        QTest.mouseRelease(window, Qt.MouseButton.LeftButton)
        away = page.canvas.mapTo(page, page.canvas.rect().center())

        for splitter in splitters:
            handle = splitter.handle(1)
            middle = handle.rect().center()
            lit = splitter.palette().color(QPalette.ColorRole.Highlight)
            assert handle.grab().toImage().pixelColor(middle) == line
            QTest.mouseMove(window, handle.mapTo(page, middle))
            assert handle.grab().toImage().pixelColor(middle) == lit
            QTest.mouseMove(window, away)
            assert handle.grab().toImage().pixelColor(middle) == line

        page.close()

    finally:
        app.setStyle(default)


def test_a_time_picked_on_the_plots_shows_on_the_map(app, tmp_path):
    page = loaded(app, TracesPage(), tmp_path)
    page.resize(1000, 700)
    page.show()
    app.processEvents()

    # A click on the plots, at their left end: the first frame
    area = page.plots._areas()[0]
    QTest.mouseClick(
        page.plots,
        Qt.MouseButton.LeftButton,
        pos=area.center().toPoint() - QPoint(int(area.width() / 2) - 1, 0),
    )
    assert page.moment == 0

    # Before the odor, every ROI is a little over 0, the last too
    page.plots.moment_picked.emit(1)
    assert (page.moment, page.heatmap.moment, page.plots.moment) == (1, 1, 1)
    assert page.canvas.caption == "At −1.50 s"
    last = page.canvas.overlay.pixelColor(2 + 6 * 9, 2)
    assert last.red() > last.blue()

    # A frame on, or back; and back to the odor window
    page.step_moment(1)
    assert page.moment == 2
    page.step_moment(-5)
    assert page.moment == 0
    page.show_window()
    assert page.moment is None and page.canvas.caption == "Odor window (0–2.0 s)"

    # From the odor window, a step goes to the odor onset
    page.step_moment(1)
    assert page.traces.times[page.moment] == 0.0


def test_rois_are_selected_on_the_map_and_the_heatmap(app, tmp_path):
    page = loaded(app, TracesPage(), tmp_path)
    page.resize(1000, 700)
    page.show()
    app.processEvents()

    # A click on a ROI of the map selects it, and again lets it go
    page.canvas.clicked.emit(2, 2 + 6 * 3)
    assert page.selected == [3] and page.slots == {3: 0}
    assert [kind for _, _, kind in page.canvas.shapes] == ["slot-0"]
    page.canvas.clicked.emit(2, 2 + 6 * 3)
    assert page.selected == []
    page.canvas.clicked.emit(10, 10)  # no ROI there
    assert page.selected == []

    # Shift adds, and each keeps its color as others go
    page.pick(3)
    page.heatmap.picked.emit(7, True)
    page.pick(5, add=True)
    assert page.slots == {3: 0, 7: 1, 5: 2}
    page.pick(7, add=True)
    page.pick(1, add=True)
    assert page.selected == [3, 5, 1] and page.slots == {3: 0, 5: 2, 1: 1}
    assert set(page.heatmap.marks) == {3, 5, 1}

    # Their plots: each ROI, with its trials
    legend = [name for _, name in page.plots.legend]
    assert legend == ["ROI 4", "ROI 6", "ROI 2", "Trials"]

    # Past five, each ROI is gray under their mean, and white on the map
    page.select_all()
    assert page.selected[:3] == [3, 5, 1] and len(page.selected) == ROIS
    assert {kind for _, _, kind in page.canvas.shapes} == {"many"}
    assert [name for _, name in page.plots.legend][:2] == [
        "Mean of 10 ROIs",
        "Each ROI",
    ]
    page.clear_selection()
    assert page.selected == [] and page.canvas.shapes == []
    assert page.plots.rows[0].note == "Select ROIs on map or heatmap"


def test_a_drag_with_shift_on_the_map_adds_the_rois_in_its_rectangle(app, tmp_path):
    page = loaded(app, TracesPage(), tmp_path)
    page.resize(1000, 700)
    page.show()
    app.processEvents()
    page.pick(9)
    canvas, shift = page.canvas, Qt.KeyboardModifier.ShiftModifier

    # From above the third ROI to below the fifth: those three join, in
    # their order, and the rectangle shows while the drag goes on
    start = canvas.canvas_point(0.5, 2 + 6 * 2 - 0.5).toPoint()
    end = canvas.canvas_point(5.5, 2 + 6 * 4 + 2.5).toPoint()
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, shift, start)
    QTest.mouseMove(canvas, end)
    assert canvas._band is not None
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, shift, end)
    assert page.selected == [9, 2, 3, 4] and canvas._band is None
    assert page.slots == {9: 0, 2: 1, 3: 2, 4: 3}

    # Without Shift, a drag pans and selects nothing; with Shift and no
    # drag, a click adds as before
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(canvas, end)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    assert page.selected == [9, 2, 3, 4]
    middle = canvas.canvas_point(2.5, 2 + 6 * 7 + 0.5).toPoint()
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, shift, middle)
    assert page.selected == [9, 2, 3, 4, 7]


def test_the_neuropil_is_found_again_as_the_traces_had_it(tmp_path):
    found = load(write_traces(tmp_path), tmp_path, tmp_path / "mean.tif")
    counts = [len(pixels) for pixels in found["neuropils"]]
    assert all(counts) and found["about"]["user"] == "alice"

    # The pixels of each ROI, and which ROI each pixel is in
    assert list(found["pixels"][1]) == [
        2 * WIDTH + 8,
        2 * WIDTH + 9,
        3 * WIDTH + 8,
        3 * WIDTH + 9,
    ]
    assert found["where"][2, 8] == 2 and found["where"][0, 0] == 0

    # Where the traces had another number of pixels, none is shown
    counts[0] += 1
    again = load(write_traces(tmp_path, neuropils=counts), tmp_path, tmp_path)
    assert len(again["neuropils"][0]) == 0
    assert [len(p) for p in again["neuropils"][1:]] == counts[1:]


def test_the_page_says_when_it_has_no_traces_to_show(app, tmp_path):
    page = TracesPage()
    page.missing(7)
    assert page.canvas.message == NO_TRACES.format(group_id=7)

    old = write_traces(tmp_path, version=1)
    page.load(old, tmp_path, tmp_path / "mean.tif")
    page.loader.wait()
    app.processEvents()
    assert page.canvas.message == OLD_TRACES and page.traces is None


def test_the_window_opens_on_traces_waiting_for_a_check(app, tmp_path):
    mean, candidates = files(tmp_path)
    newest = write_traces(tmp_path, call_id=12)
    checked = []

    def opened(check_traces=None) -> CurationWindow:
        window = CurationWindow(
            "20260304/m1/e1",
            1,
            mean,
            candidates,
            tmp_path / "draft.json",
            main_folder=tmp_path,
            project=None,
            check_traces=check_traces,
            first_step=TRACES_STEP,
        )
        window.show()
        window.loader.wait()
        window.traces.loader.wait()
        deadline = time.monotonic() + 5

        while window.traces.traces is None and time.monotonic() < deadline:
            QTest.qWait(20)

        return window

    # On the traces, with a way to mark them checked at the foot of the bar
    window = opened(checked.append)
    assert window.pages.currentIndex() == TRACES_STEP
    assert window.traces.path == newest
    assert window.check_action.isVisible() and window.check_action.isEnabled()
    assert not window.submit_action.isVisible()

    # Ctrl+Return marks the file shown; not from the curation
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window, 2000)
    QTest.keySequence(window, QKeySequence("Ctrl+Return"))
    assert checked == [newest]
    QTest.keySequence(window, QKeySequence("Ctrl+1"))
    assert not window.check_action.isVisible()
    window.close()

    # Checked already: no way to mark them again
    window = opened()
    assert window.pages.currentIndex() == TRACES_STEP
    assert not window.check_action.isVisible()
    window.close()


def test_the_window_has_a_step_for_the_traces(app, tmp_path):
    mean, candidates = files(tmp_path)
    write_traces(tmp_path, call_id=4)
    newest = write_traces(tmp_path, call_id=12)
    window = CurationWindow(
        "20260304/m1/e1",
        1,
        mean,
        candidates,
        tmp_path / "draft.json",
        main_folder=tmp_path,
        project=None,
    )
    window.show()
    window.loader.wait()
    app.processEvents()
    traces = next(a for a in window.steps.actions() if a.text() == "Traces")
    assert traces.isEnabled() and window.undo_action.isVisible()
    assert not window.select_action.isVisible()

    # Ctrl+2 shows the newest traces; the tools of the curation hide
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window, 2000)
    QTest.keySequence(window, QKeySequence("Ctrl+2"))
    window.traces.loader.wait()
    deadline = time.monotonic() + 5

    while window.traces.traces is None and time.monotonic() < deadline:
        QTest.qWait(20)

    assert window.pages.currentIndex() == TRACES_STEP
    assert window.traces.path == newest
    assert window.select_action.isVisible() and window.select_action.isEnabled()
    assert not any(a.isVisible() for a in window.curate_tools)
    assert not any(key.isEnabled() for key in window.curate_keys)

    # Ctrl+A selects every ROI there, and Esc lets them go
    QTest.keySequence(window, QKeySequence("Ctrl+A"))
    assert len(window.traces.selected) == ROIS and window.clear_action.isEnabled()
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert window.traces.selected == []

    # The arrows step the odor (round) and the time, and A goes back to the
    # odor window; the odor even with a box of the page in focus
    page = window.traces
    QTest.keyClick(window, Qt.Key.Key_Down)
    assert page.odor.currentText() == "4 - Acetophenone"
    page.condition.setFocus()
    QTest.keyClick(page.condition, Qt.Key.Key_Down)
    assert page.odor.currentText() == "3 - eugenol"
    assert page.condition.currentIndex() == 0
    assert not window.average_action.isEnabled()
    QTest.keyClick(window, Qt.Key.Key_Right)
    assert page.moment == 4 and window.average_action.isEnabled()
    QTest.keyClick(window, Qt.Key.Key_A)
    assert page.moment is None and not window.average_action.isEnabled()

    # F fits the plot ranges to what they show, and Shift+F to every ROI
    page.pick(4)
    first = page.plots.ranges[0]
    QTest.keyClick(window, Qt.Key.Key_F)
    shown = page.plots.ranges[0]
    assert shown != first and shown[1] < corrected_z(9)
    QTest.keyClick(window, Qt.Key.Key_F, Qt.KeyboardModifier.ShiftModifier)
    assert page.plots.ranges[0][1] > corrected_z(9)

    # H fits the colors of the heatmap again, and M hides the mean image
    page.typed_limit = 0.5
    page.refresh()
    QTest.keyClick(window, Qt.Key.Key_H)
    assert page.typed_limit is None and page.shown["limit"] != 0.5
    QTest.keyClick(window, Qt.Key.Key_M)
    assert not page.canvas.image_shown and not window.mean_action.isChecked()
    QTest.keyClick(window, Qt.Key.Key_M)
    assert page.canvas.image_shown

    # Back to the curation, its tools again, and not the arrows
    QTest.keySequence(window, QKeySequence("Ctrl+1"))
    assert window.pages.currentIndex() == 0
    assert all(a.isVisible() for a in window.curate_tools)
    assert not any(a.isVisible() for a in window.trace_tools)
    assert all(key.isEnabled() for key in window.curate_keys)
    assert not any(key.isEnabled() for key in window.trace_keys)
    window.close()
