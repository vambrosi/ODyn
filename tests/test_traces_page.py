"""
`odyn.app.traces_page`, offscreen: the trace page of the curation window,
on a traces file written by hand (ten ROIs, from the most inhibited to the
most excited, in two programs), with its conditions, odors, and measures,
the colors of the responses, the selection, and the steps of the window.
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
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QKeySequence
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

except ImportError as error:  # a missing library, not a missing module
    pytest.skip(f"Qt cannot load here: {error}", allow_module_level=True)

from odyn.app.curation_window import TRACES_STEP, CurationWindow  # noqa: E402
from odyn.app.traces_page import (  # noqa: E402
    ABOVE,
    ALL_TRIALS,
    BELOW,
    MIDDLE,
    NO_TRACES,
    OLD_TRACES,
    TWO_CONDITIONS,
    TracesPage,
    conditions,
    diverging,
    load,
    odor_trials,
    rounded_up,
    trial_signals,
)
from odyn.groups import RoiTraces  # noqa: E402
from odyn.segmentation import Curated, Edits, write_table  # noqa: E402
from test_curation_window import files  # noqa: E402

HEIGHT, WIDTH = 20, 62
ROIS = 10
TIMES = (np.arange(10) - 4) / 2  # 4 frames before the odor, at 2 Hz


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def write_traces(folder, version=2, call_id=5, neuropils=None) -> str:
    """
    A traces file of group 1 in `folder/outputs`, and its mask and mean image
    in `folder`: ten ROIs of 2 x 2 pixels in a row, each steady while the
    odor is off and from 9 under to 9 over it while on, the first lowest;
    four trials, the first two in program 7 and the last two in program 5,
    which ran later, of eugenol and Acetophenone in turn. With `neuropils`,
    how many pixels the neuropil of each ROI had.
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

    # Before the odor 100 and 101 in turn; while on, 100 - 9 to 100 + 9
    F = np.zeros((4, len(TIMES), ROIS), np.float32)
    F[:, :4, :] = 100 + np.array([0, 1, 0, 1])[None, :, None]
    F[:, 4:, :] = 100 + 2 * (np.arange(ROIS) - 4.5)

    outputs = folder / "outputs"
    outputs.mkdir(exist_ok=True)
    path = outputs / f"Group_1_20261201_m1_e1_roi_traces_{call_id}.h5"

    with h5py.File(path, "w") as handle:
        handle.create_dataset("F", data=F)
        handle.create_dataset("Fneu", data=np.full_like(F, 10.0))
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

    return path


def loaded(app, page: TracesPage, folder) -> TracesPage:
    """`page` once the traces of `folder` are read and shown."""
    page.load(write_traces(folder), folder, folder / "mean.tif")
    page.loader.wait()
    app.processEvents()  # what it read comes back through the event loop
    app.processEvents()

    return page


def test_the_trials_are_split_by_program_in_the_order_they_ran(tmp_path):
    traces = RoiTraces.read(write_traces(tmp_path))

    # Program 7 ran first, though its id is larger
    [(before, first), (after, second)] = conditions(traces)
    assert (before, after) == TWO_CONDITIONS
    assert list(first) == [True, True, False, False]
    assert list(second) == [False, False, True, True]

    # Odors by name, case aside, each with its trials
    assert [(name, list(trials)) for name, trials in odor_trials(traces, first)] == [
        ("Acetophenone", [1]),
        ("eugenol", [0]),
    ]

    # One program, or none known (an older file), is all the trials
    traces.acquisitions["program_id"] = 7
    assert [name for name, _ in conditions(traces)] == [ALL_TRIALS]
    traces.programs = None
    [(name, everything)] = conditions(traces)
    assert name == ALL_TRIALS and everything.all()


def test_each_trial_is_measured_against_its_frames_before_the_odor(tmp_path):
    traces = RoiTraces.read(write_traces(tmp_path))

    # F minus 0.7 of 10, against its mean before the odor (100.5 - 7)
    change = trial_signals(traces, "ΔF", 0.7)
    np.testing.assert_allclose(change[0, :4, 0], [-0.5, 0.5, -0.5, 0.5])
    np.testing.assert_allclose(change[0, 4:, 9], 9 - 0.5)

    # The same in units of how much it varies then
    z = trial_signals(traces, "z-score", 0.7)
    np.testing.assert_allclose(z, traces.z_scores(neuropil=0.7))
    np.testing.assert_allclose(z[0, 4, 9], 8.5 / np.std([0, 1, 0, 1], ddof=1))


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


def test_the_page_shows_the_rois_by_response(app, tmp_path):
    page = loaded(app, TracesPage(), tmp_path)
    assert [page.condition.itemText(i) for i in range(2)] == list(TWO_CONDITIONS)
    assert page.odor.currentText() == "Acetophenone (1)"
    assert page.neuropil_line.text() == "0.70"

    # The most excited at the top of the heatmap, and the colors go as far
    # as the largest responses (of every odor and condition)
    assert list(page.heatmap.order) == list(range(ROIS - 1, -1, -1))
    largest = 9.5 / np.std([0, 1, 0, 1], ddof=1)  # z of the first ROI
    assert page.shown["limit"] == rounded_up(largest) == 20.0
    np.testing.assert_allclose(page.shown["window"], (0.0, 2.0))

    # On the map, the first ROI blue and the last red, over the image
    overlay = page.canvas.overlay
    first, last = overlay.pixelColor(2, 2), overlay.pixelColor(2 + 6 * 9, 2)
    assert first.blue() > first.red() and last.red() > last.blue()
    assert overlay.pixelColor(0, 10).alpha() == 0  # no ROI there
    assert page.line.text() == (
        "1 trial, odor on for 2.0 s; 10 ROIs submitted by alice on 2026-12-01 "
        "at 09:30"
    )

    # ΔF changes the heatmap, not the order; no neuropil out changes neither
    page.measure.setCurrentText("ΔF")
    page.refresh()
    assert page.heatmap.measure == "ΔF" and page.shown["limit"] == 10.0
    page.neuropil.setValue(0)
    page.refresh()
    assert list(page.heatmap.order) == list(range(ROIS - 1, -1, -1))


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

    # Their plots: each ROI, and F, Fneu, and what is left of F
    legend = [name for _, name in page.plots.legend]
    assert legend[:3] == ["ROI 4", "ROI 6", "ROI 2"]
    assert legend[3:] == ["Trials", "F", "Fneu", "F − 0.70·Fneu"]

    # Past eight, each ROI is gray under their mean, and thin on the map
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
    assert traces.isEnabled() and not window.select_action.isEnabled()

    # Ctrl+2 shows the newest traces; the tools of the curation grey
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window, 2000)
    QTest.keySequence(window, QKeySequence("Ctrl+2"))
    window.traces.loader.wait()
    deadline = time.monotonic() + 5

    while window.traces.traces is None and time.monotonic() < deadline:
        QTest.qWait(20)

    assert window.pages.currentIndex() == TRACES_STEP
    assert window.traces.path == newest
    assert window.select_action.isEnabled() and not window.undo_action.isEnabled()
    assert not any(key.isEnabled() for key in window.curate_keys)

    # Ctrl+A selects every ROI there, and Esc lets them go
    QTest.keySequence(window, QKeySequence("Ctrl+A"))
    assert len(window.traces.selected) == ROIS and window.clear_action.isEnabled()
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert window.traces.selected == []

    # Back to the curation, its tools again
    QTest.keySequence(window, QKeySequence("Ctrl+1"))
    assert window.pages.currentIndex() == 0
    assert all(key.isEnabled() for key in window.curate_keys)
    window.close()
