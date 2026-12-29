"""
The window an experiment's motion correction is checked in, opened from the
QC page. As the main window: the steps on a bar at the left (Raw check,
Tests, Final check), a page each, and the tools of the page on a bar at the
right, each with its shortcut (in its tooltip).

The full run (`full/`) has every acquisition raw (from
`Group.prepare_mcor`) and those the raw check kept as corrected and saved
(by `Group.final_motion_correction`), at half size, read from the files as
they play (too long to hold), with the acquisition shown and the plots over
every frame. Two steps show it, on the same page:

**Raw check** shows the raw video alone, which is there before any
correction. E excludes the acquisition shown; Finished raw check, at the
foot of the bar, claims the list (the cluster records it as
`Group.check_raw`).

**Final check** shows raw | corrected, once the picked correction is saved:
the frames of the corrected video alone, so the acquisitions the raw check
excluded are in neither. Its exclusions add to those of the raw check, and
both go with Approve (`Group.approve_mcor_files`).

**Tests** shows the raw video and every finished run's test video side by
side, playing in step (`player`), each with its numbers, and Pick
candidate, which has every acquisition corrected with the selected run
settings, recording the runs hidden, in order (see
`cluster.pick_candidate`). Once the raw check is recorded (or claimed), the
acquisitions it excluded are left out of the videos, the numbers and the
plots (`left_out`).

The steps go in that order: a step opens when the job before it is done and
the check before it is recorded, as the QC page tells the window
(`why_closed`), and a step not open says why in its tooltip. The window
opens on the first open step not done.

What is done on a step is kept as a draft until claimed, so closing the
window loses nothing: the acquisitions excluded on each check, and the runs
hidden, in order, and starred on the tests. The window hands each draft to
the QC page a moment after the last change and on closing (`keep`), and
starts from those it is given (`drafts`).

Every page has the same tools; those of no use on a page are greyed. A
click selects a tile (the grid's focus), Shift adds one, a double click
shows it alone; a right click opens the tools for it. The tools: Fit,
Mirrored pointer (off at first), Show selected (narrower each time),
Show all, Select all, Clear selection, Star, Hide (into a strip under the
grid, in order; the raw video too), Undo (the last hide, or exclusion),
Exclude (the checks), the plots, and the report of the selected run (the
tests). A click on the plots goes to that frame. Space plays, the arrows
step (Shift: 10 frames), `[` and `]` change the speed.

Everything is opened from the experiment's local copy (`cache`): played from
the share, a video is slow.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QDesktopServices,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..groups import (
    FULL_FOLDER,
    RAW_PREVIEW_FOLDER,
    frame_map_path,
    read_frame_map,
)
from ..mcor_sweep import run_numbers
from ..qc import TEST_NUMBERS, test_numbers
from . import style
from .cache import DRAFT_DELAY_MS
from .player import Video, VideoGrid
from .plots import RAW_COLOR, Series, ShiftPlots, read_summary, run_color
from .symbols import icon

# The pages, in the order of the steps on the left bar
# The steps of the work, and the pages they show: the raw check and the final
# check are the same page, the first with the raw video alone, the last with
# raw | corrected
RAW_STEP, TESTS_STEP, FINAL_STEP = 0, 1, 2
FULL_PAGE, TESTS_PAGE = 0, 1

# Each step on the left bar: its symbol, name and shortcut
STEP_ACTIONS = (
    ("full-run", "Raw check", "Ctrl+1"),
    ("tests", "Tests", "Ctrl+2"),
    ("final", "Final check", "Ctrl+3"),
)

# Why a step is not open here though its job is done: no videos downloaded
NOT_HERE = "Not downloaded yet"

# The shape of the drafts of the steps (`McorWindow`, `drafts` and `keep`)
DRAFT_VERSION = 1

# Where the raw video is in experiment folders from before `raw/`: the
# sweep's baseline
LEGACY_RAW_FOLDER = "rigid"

VIDEO_SUFFIXES = (".avi", ".mp4")


@dataclass
class Run:
    """A finished test of the experiment: its name, local folder and numbers."""

    name: str
    folder: Path
    corr_with_ref: None | float = None
    flow_px: None | float = None
    flow_worst_px: None | float = None  # the largest 90th percentile
    flow_worst_acq: None | int = None  # and its acquisition
    jitter_px: None | float = None
    at_limit: None | float = None


def _videos(folder: Path, kind: str) -> list[Path]:
    """The videos of `kind` ("raw", "test") in `folder`, not raw | test ones."""
    if not folder.is_dir():
        return []

    return [
        path
        for path in sorted(folder.glob(f"*_{kind}.*"))
        if path.suffix in VIDEO_SUFFIXES and not path.stem.endswith("_raw_test")
    ]


def raw_video(folder: Path) -> None | Path:
    """The experiment's raw video, in its local `folder`, or `None`."""
    for place in (RAW_PREVIEW_FOLDER, LEGACY_RAW_FOLDER):
        found = _videos(folder / place, "raw")

        if found:
            return found[0]

    return None


def test_video(folder: Path) -> None | Path:
    """
    A run's test video, in its local `folder`, or `None`: the test alone, or
    raw | test in folders from before the raw video was apart.
    """
    found = _videos(folder, "test")

    if found:
        return found[0]

    both = [
        path
        for path in sorted(folder.glob("*_raw_test.*"))
        if path.suffix in VIDEO_SUFFIXES
    ]

    return both[0] if both else None


def _number(value) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def numbers_line(run: Run) -> str:
    """
    A run's numbers for its tile, `corr 0.912  flow 0.52 / 2.10 px  jitter
    0.10 px`: the flow typical (median) and worst (largest 90th percentile).
    """
    parts = []

    if _number(run.corr_with_ref):
        parts.append(f"corr {run.corr_with_ref:.3f}")

    if _number(run.flow_px) and _number(run.flow_worst_px):
        parts.append(f"flow {run.flow_px:.2f} / {run.flow_worst_px:.2f} px")
    elif _number(run.flow_px):
        parts.append(f"flow {run.flow_px:.2f} px")

    if _number(run.jitter_px):
        parts.append(f"jitter {run.jitter_px:.2f} px")

    if _number(run.at_limit) and run.at_limit > 0:
        parts.append(f"at limit {run.at_limit:.1%}")

    return "  ".join(parts)


def details_line(run: Run) -> str:
    """A run's numbers in words, for the line under the grid."""
    parts = []

    if _number(run.corr_with_ref):
        parts.append(f"correlation with the reference {run.corr_with_ref:.3f}")

    if _number(run.flow_px):
        parts.append(f"residual flow {run.flow_px:.2f} px typical")

    if _number(run.flow_worst_px):
        where = (
            f" (acquisition {int(run.flow_worst_acq)})"
            if _number(run.flow_worst_acq)
            else ""
        )
        parts.append(f"{run.flow_worst_px:.2f} px worst{where}")

    if _number(run.jitter_px):
        parts.append(f"patch jitter {run.jitter_px:.2f} px")

    if _number(run.at_limit) and run.at_limit > 0:
        parts.append(f"{run.at_limit:.1%} of frames at the shift limit")

    return f"{run.name}: {', '.join(parts)}" if parts else run.name


def _frames_of(
    frames: None | pd.DataFrame, others: None | pd.DataFrame
) -> None | np.ndarray:
    """
    Which of the frames of a video (`frames`, its frame map) another video
    has too (`others`, its frame map), in order, or `None` for all of them
    (or when either map is missing).
    """
    if frames is None or others is None:
        return None

    keys = ["acq_id", "frame_in_acq"]
    found = frames[keys].merge(
        others[keys].drop_duplicates(), how="left", indicator=True
    )
    shown = np.flatnonzero(found["_merge"].to_numpy() == "both")

    return None if len(shown) == len(frames) else shown


def _kept(frames: None | pd.DataFrame, left_out: Collection[int]) -> None | np.ndarray:
    """
    Which frames of a video (`frames`, its frame map) are not of the
    acquisitions `left_out`, in order, or `None` for all of them (or when
    the map is missing).
    """
    if frames is None or not left_out:
        return None

    kept = np.flatnonzero(~frames["acq_id"].isin(list(left_out)).to_numpy())

    return None if len(kept) == len(frames) else kept


def summary_without(
    data: dict[str, np.ndarray], left_out: Collection[int]
) -> dict[str, np.ndarray]:
    """
    `data` (a `shifts_summary.npz`) without the frames of the acquisitions
    `left_out`.
    """
    if not left_out or "acq_ids" not in data:
        return data

    parts = ~np.isin(data["acq_ids"], list(left_out))

    if parts.all():
        return data

    counts = data["frame_counts"]
    frames = np.repeat(parts, counts)
    each = ("acq_ids", "frame_counts", "first_frames")

    return {
        key: (
            values[parts]
            if key in each
            else values[frames] if len(values) == len(frames) else values
        )
        for key, values in data.items()
    }


def frame_positions(
    frames: None | pd.DataFrame, data: dict[str, np.ndarray]
) -> None | np.ndarray:
    """
    Where each video frame (`frames`, its frame map) falls on the plots of
    `data` (a `shifts_summary.npz`), or `None` when they do not match. A
    test on segments of long acquisitions has `first_frames` too, where each
    part starts in its acquisition.
    """
    if frames is None:
        return None

    edges = np.concatenate([[0], np.cumsum(data["frame_counts"])[:-1]])

    if "first_frames" in data:
        parts = list(
            zip(
                data["acq_ids"].tolist(),
                data["first_frames"].tolist(),
                data["frame_counts"].tolist(),
                edges.tolist(),
            )
        )
        found = []

        for acq_id, within in zip(frames["acq_id"], frames["frame_in_acq"]):
            where = [
                start + within - first
                for part, first, count, start in parts
                if part == acq_id and first <= within < first + count
            ]

            if not where:
                return None

            found.append(where[0])

        return np.array(found, float)

    starts = dict(zip(data["acq_ids"].tolist(), edges))

    if not set(frames["acq_id"]) <= set(starts):
        return None

    return np.array(
        [
            starts[acq_id] + within
            for acq_id, within in zip(frames["acq_id"], frames["frame_in_acq"])
        ],
        float,
    )


class McorWindow(QWidget):
    """
    The motion correction of one experiment, from its local `folder`, and
    its finished `runs` (see the module description). `status` gets the
    window messages; `pick` gets the name of the picked run and those set
    aside, first to last (none: no picking); `why_closed` says why each
    step is not open (`None` for those open, see `pane_qc._progress`), `at`
    the step to open on; `closed` fires as the window closes.

    `left_out` are the acquisitions the recorded raw check excluded, which
    the tests leave out (none without one).

    `drafts` has, by step, what a draft of it kept: `excluded` (the raw
    check: every acquisition excluded, in order; the final check: those
    excluded there), or `hidden` (in order) and `starred` (the tests, by
    run name). A raw check draft replaces the exclusions `excluded`, and a
    final check draft adds to them. `keep(step, draft)` gets the draft of a
    step once its changes pause, and on closing.
    """

    closed = Signal()

    def __init__(
        self,
        title: str,
        folder: Path,
        runs: list[Run],
        status: Callable[[str], None],
        pick: None | Callable[[str, list[str]], None] = None,
        check_raw: None | Callable[[list[int]], None] = None,
        excluded: Sequence[int] = (),
        approve: None | Callable[[list[int]], None] = None,
        why_closed: Sequence[None | str] = (None, None, None),
        at: int = RAW_STEP,
        saved_folder: None | Path = None,
        drafts: None | Mapping[int, dict] = None,
        keep: None | Callable[[int, dict], None] = None,
        left_out: Collection[int] = (),
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"Motion correction: {title}")
        self.setStyleSheet(style.window_stylesheet())  # as the main window
        self.folder = folder
        self.status = status
        self.pick = pick
        self.check_raw = check_raw
        self.approve = approve
        self.why_closed = list(why_closed)
        self.at = at
        # Where the experiment's corrected files and reference are, on the share
        self.saved_folder = saved_folder
        self.step = TESTS_STEP
        # Raw for the raw check, then raw and corrected for the final check
        self.full_videos: list[Video] = []
        self.full_shown: None | int = None  # the step the full grid is set for
        drafts = drafts or {}
        self.keep = keep
        excluded = drafts.get(RAW_STEP, {}).get("excluded", excluded)
        excluded = [*excluded, *drafts.get(FINAL_STEP, {}).get("excluded", [])]
        self.excluded = list(dict.fromkeys(int(acq_id) for acq_id in excluded))
        self.runs: dict[str, Run] = {}  # each tile's run, by the tile's name
        self.all_runs: list[Run] = []  # as given, before `left_out`
        self.left_out = sorted({int(acq_id) for acq_id in left_out})
        # What Cmd+Z undoes, last last: ("hide", grid, tiles), or
        # ("exclude" or "keep", acquisition id) on the raw or final check
        self.history: list[tuple] = []

        self.state = QLabel("")
        self.pages = QStackedWidget()
        middle = QHBoxLayout()
        middle.setContentsMargins(0, 0, 0, 0)
        middle.setSpacing(0)
        self.left = self._bar("Steps", middle)
        middle.addWidget(self.pages, stretch=1)
        self.right = self._bar("Tools", middle)

        layout = QVBoxLayout(self)
        layout.addWidget(self.state)
        layout.addLayout(middle, stretch=1)

        # The steps, in the order of the work
        self.steps = QActionGroup(self)
        self.step_actions = [
            self._action(self.left, symbol, title, key, checkable=True)
            for symbol, title, key in STEP_ACTIONS
        ]
        self.raw_action, self.tests_action, self.final_action = self.step_actions

        for step, action in enumerate(self.step_actions):
            self.steps.addAction(action)
            action.triggered.connect(lambda _=False, step=step: self.show_step(step))

        self.tests_action.setChecked(True)
        self._build_full_page()

        tests = QWidget()
        tests_layout = QVBoxLayout(tests)
        tests_layout.setContentsMargins(8, 0, 8, 0)
        self.grid = VideoGrid()
        self.plots = ShiftPlots()
        self.split = QSplitter(Qt.Orientation.Vertical)
        self.split.addWidget(self.grid)
        self.split.addWidget(self.plots)
        self.split.setStretchFactor(0, 3)
        self.split.setStretchFactor(1, 1)
        self.split.setChildrenCollapsible(False)
        self.split.setSizes([600, 220])
        tests_layout.addWidget(self.split, stretch=1)
        self.grid.frame_changed.connect(self._mark_frame)
        self.grid.hovered.connect(self._show_details)
        self.plots.frame_clicked.connect(
            lambda frame: self._go_to(self.grid, self.frame_x, frame)
        )

        # Both grids have the same tools
        for grid in (self.grid, self.full_grid):
            grid.focus_changed.connect(self._enable)
            grid.menu_requested.connect(self._menu)

        self.hovered: None | Video = None
        self.frame_x: None | np.ndarray = None  # each video frame on the plots
        # The numbers of the run under the pointer, or else the focused one:
        # one line, so the grid keeps its room
        self.details = QLabel("")
        self.details.setFixedHeight(self.details.fontMetrics().height() + 4)
        self.details.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        tests_layout.addWidget(self.details)
        self.missing = QLabel("")
        tests_layout.addWidget(self.missing)
        self.pages.addWidget(tests)
        self.pages.setCurrentIndex(TESTS_PAGE)

        # The tools
        self.fit_action = self._action(self.right, "fit", "Fit (zoom out)", "0")
        self.fit_action.triggered.connect(lambda: self.current_grid().fit())
        self.pointer_action = self._action(
            self.right, "pointer", "Mirrored pointer", "H", checkable=True
        )
        self.pointer_action.setChecked(self.grid.view.mirror)
        self.pointer_action.toggled.connect(self.grid.set_mirror)
        self.pointer_action.toggled.connect(self.full_grid.set_mirror)
        # The selection (the grids' focus): none of these stays pressed
        self.only_action = self._action(
            self.right, "focused-only", "Show selected", "F"
        )
        self.only_action.triggered.connect(
            lambda: self.current_grid().show_focused_only()
        )
        self.all_action = self._action(self.right, "show-all", "Show all", "Shift+F")
        self.all_action.triggered.connect(lambda: self.current_grid().show_all())
        self.select_action = self._action(
            self.right, "select-all", "Select all", "Ctrl+A"
        )
        self.select_action.triggered.connect(lambda: self.current_grid().focus_all())
        self.clear_action = self._action(
            self.right, "clear-focus", "Clear selection", "Esc"
        )
        self.clear_action.triggered.connect(lambda: self.current_grid().clear_focus())
        self.right.addSeparator()
        self.star_action = self._action(self.right, "star", "Star", "S")
        self.star_action.triggered.connect(lambda: self.current_grid().star_focused())
        self.aside_action = self._action(self.right, "set-aside", "Hide", "X")
        self.aside_action.triggered.connect(self._hide)
        self.back_action = self._action(self.right, "undo", "Undo", "Ctrl+Z")
        self.back_action.triggered.connect(self._undo)
        self.exclude_action = self._action(
            self.right, "exclude", "Exclude the acquisition shown (again: keep it)", "E"
        )
        self.exclude_action.triggered.connect(self._toggle_exclusion)
        self.right.addSeparator()
        self.plots_action = self._action(
            self.right, "plots", "Plots of the selected runs", "P", checkable=True
        )
        self.plots_action.setChecked(True)
        self.plots_action.toggled.connect(self.plots.setVisible)
        self.plots_action.toggled.connect(self.full_plots.setVisible)
        self.report_action = self._action(
            self.right, "report", "Open the report of the selected run", "R"
        )
        self.report_action.triggered.connect(self._show_report)
        self.saved_action = self._action(
            self.right, "saved-files", "Show the saved files (reference too)", "O"
        )
        self.saved_action.triggered.connect(self._show_saved)
        self.saved_action.setEnabled(
            saved_folder is not None and Path(saved_folder).is_dir()
        )
        self._foot(self.right)
        self.pick_action = self._action(
            self.right,
            "pick",
            "Pick candidate",
            "Ctrl+Return",
        )
        self.pick_action.triggered.connect(self._pick)
        self.pick_action.setVisible(pick is not None)
        self.check_action = self._action(
            self.right,
            "check-raw",
            "Finished raw check: record the acquisitions excluded",
            "Ctrl+Return",
        )
        self.check_action.triggered.connect(self._check_raw)
        self.approve_action = self._action(
            self.right,
            "approve",
            "Approve: the corrected files are used from now on, the excluded "
            "acquisitions left out",
            "Ctrl+Return",
        )
        self.approve_action.triggered.connect(self._approve)

        # The transport, from the keyboard
        for key, do in (
            ("Space", lambda: self.current_grid().toggle()),
            ("Right", lambda: self.current_grid().step_by(1)),
            ("Left", lambda: self.current_grid().step_by(-1)),
            ("Shift+Right", lambda: self.current_grid().step_by(10)),
            ("Shift+Left", lambda: self.current_grid().step_by(-10)),
            ("]", lambda: self.current_grid().change_speed(1)),
            ("[", lambda: self.current_grid().change_speed(-1)),
        ):
            QShortcut(QKeySequence(key), self).activated.connect(do)

        full = QShortcut(QKeySequence(QKeySequence.StandardKey.FullScreen), self)
        full.activated.connect(self._toggle_full_screen)

        self.set_runs(runs)
        tests = drafts.get(TESTS_STEP, {})
        self.grid.mark(tests.get("starred", ()), tests.get("hidden", ()))
        self.set_full()
        self.resize(1200, 800)

        # The drafts as kept last, and the steps changed since: each is kept
        # once the changes pause
        self.kept = {step: self._draft(step) for step in range(len(STEP_ACTIONS))}
        self.unsaved: set[int] = set()
        self.saving = QTimer(self)
        self.saving.setSingleShot(True)
        self.saving.setInterval(DRAFT_DELAY_MS)
        self.saving.timeout.connect(self.save_drafts)
        self.grid.focus_changed.connect(self._draft_changed)

        if drafts:
            status(f"Picked up your draft of {title}")

    def _approve(self) -> None:
        if self.approve is not None:
            self.approve(sorted(self.excluded))

    # ----------------------------------------------------------------------- #
    # The full run
    # ----------------------------------------------------------------------- #

    def _build_full_page(self) -> None:
        """Raw and corrected, every acquisition, with their plots."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 0, 8, 0)
        self.full_info = QLabel("")
        layout.addWidget(self.full_info)
        self.full_grid = VideoGrid()
        self.full_grid.frame_changed.connect(self._full_frame)
        self.full_plots = ShiftPlots()
        self.full_plots.frame_clicked.connect(
            lambda frame: self._go_to(self.full_grid, self.full_x, frame)
        )
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.full_grid)
        split.addWidget(self.full_plots)
        split.setChildrenCollapsible(False)
        split.setSizes([600, 220])
        layout.addWidget(split, stretch=1)
        self.excluded_label = QLabel("")
        layout.addWidget(self.excluded_label)
        self.full_missing = QLabel("")
        layout.addWidget(self.full_missing)
        self.pages.insertWidget(FULL_PAGE, page)
        self.full_frames: None | pd.DataFrame = None  # the frame map
        self.frame_maps: dict[int, pd.DataFrame] = {}  # of each check
        self.full_x: None | np.ndarray = None
        self.full_data: None | dict[str, np.ndarray] = None

    def set_full(self) -> None:
        """
        Read the full run from `full/` in the local folder, when there (the
        raw video, and the corrected one for the final check), and open on
        the step the work is at (`at`).
        """
        folder = self.folder / FULL_FOLDER
        raw = next(iter(_videos(folder, "raw")), None)
        corrected = next(iter(_videos(folder, "mcor")), None)

        if raw is None:
            self._show_steps()
            self.show_step(self.at)
            return

        self.full_videos = [
            Video("raw", raw, candidate=False, color=RAW_COLOR, stream=True)
        ]
        frames = read_frame_map(frame_map_path(raw))
        self.frame_maps = {RAW_STEP: frames}

        # The final check: the raw frames the corrected video has too
        if corrected is not None:
            shown = _frames_of(frames, read_frame_map(frame_map_path(corrected)))
            self.full_videos += [
                Video(
                    "raw",
                    raw,
                    candidate=False,
                    color=RAW_COLOR,
                    stream=True,
                    shown=shown,
                ),
                Video("corrected", corrected, color=run_color(0), stream=True),
            ]
            self.frame_maps[FINAL_STEP] = (
                frames if shown is None else frames.iloc[shown].reset_index(drop=True)
            )

        self.full_shown = None
        self.full_frames = frames
        data = read_summary(folder)
        self.full_data = data
        self.full_x = None

        if data is None:
            self.full_plots.set_series([])
            self.full_missing.setText(
                "No per-frame numbers to plot (written while correcting)"
            )
        else:
            self.full_plots.set_series([Series("corrected", run_color(0), data)])
            self.full_plots.show_runs(["corrected"])
            self.full_missing.setText("")

        self._show_steps()
        self.show_step(self.at)
        self._show_exclusions()

    def _shown_acquisition(self) -> None | int:
        """The acquisition of the full run frame shown."""
        frames, index = self.full_frames, self.full_grid.index

        if frames is None or index >= len(frames):
            return None

        return int(frames["acq_id"].iloc[index])

    def _full_frame(self, index: int) -> None:
        """Where the full run is: its acquisition, and the marker."""
        frames = self.full_frames
        where = ""
        acq_id = self._shown_acquisition()

        if acq_id is not None:
            order = list(dict.fromkeys(frames["acq_id"].tolist()))
            where = f"Acquisition {acq_id} ({order.index(acq_id) + 1} of {len(order)})"

            if acq_id in self.excluded:
                where += ", excluded"

        self.full_info.setText(
            "   ".join(part for part in (where, "Videos at half resolution") if part)
        )
        x = self.full_x
        self.full_plots.set_marker(
            float(x[index]) if x is not None and index < len(x) else None
        )

    def _toggle_exclusion(self) -> None:
        """Exclude the acquisition shown, or keep it again."""
        acq_id = self._shown_acquisition()

        if acq_id is None:
            return

        if acq_id in self.excluded:
            self.excluded.remove(acq_id)
            self.history.append(("keep", acq_id))
        else:
            self.excluded.append(acq_id)
            self.history.append(("exclude", acq_id))

        self._show_exclusions()
        self._draft_changed()

    def _hide(self) -> None:
        """Hide the selected tiles of the page shown (X), for Cmd+Z."""
        grid = self.current_grid()
        tiles = [tile for tile in grid.tiles if tile.focused and tile not in grid.aside]

        if tiles:
            grid.set_aside_focused()
            self.history.append(("hide", grid, tiles))
            self._enable()

    def _last_undo(self) -> None | tuple:
        """
        The last change Cmd+Z can undo on the page shown, dropping those
        undone another way (a hidden tile clicked back, say).
        """
        grid = self.current_grid()
        full = grid is self.full_grid

        for k in range(len(self.history) - 1, -1, -1):
            entry = self.history[k]

            if entry[0] == "hide":
                if entry[1] is not grid:
                    continue

                if any(tile in grid.aside for tile in entry[2]):
                    return entry

                del self.history[k]  # brought back already
            elif full:
                kept = entry[1] not in self.excluded

                if (entry[0] == "exclude") != kept:
                    return entry

                del self.history[k]

        return None

    def _undo(self) -> None:
        """Cmd+Z: undo the last hide, or the last exclusion (or keep)."""
        entry = self._last_undo()

        if entry is None:
            return

        self.history.remove(entry)

        if entry[0] == "hide":
            grid, tiles = entry[1], entry[2]

            for tile in reversed(tiles):
                if tile in grid.aside:
                    grid.bring_back(tile)
        else:
            if entry[0] == "exclude":
                self.excluded.remove(entry[1])
            else:
                self.excluded.append(entry[1])

            self._show_exclusions()
            self._draft_changed()

        self._enable()

    def _go_to(self, grid: VideoGrid, x: None | np.ndarray, frame: float) -> None:
        """
        Show the video frame nearest to the plotted `frame` (a click on the
        plots); `x` is where each video frame falls on them.
        """
        if x is None or not len(x):
            return

        grid.seek(int(np.abs(np.asarray(x, float) - frame).argmin()))

    def _show_exclusions(self) -> None:
        """The acquisitions excluded: in words, and shaded on the plots."""
        listed = ", ".join(str(acq_id) for acq_id in sorted(self.excluded))
        self.excluded_label.setText(f"Excluded: {listed}" if listed else "")
        data = self.full_data
        spans = []

        if data is not None:
            starts = np.concatenate([[0], np.cumsum(data["frame_counts"])])

            for k, acq_id in enumerate(data["acq_ids"].tolist()):
                if acq_id in self.excluded:
                    spans.append((float(starts[k]), float(starts[k + 1] - 1)))

        self.full_plots.set_excluded(spans)
        self._full_frame(self.full_grid.index)

        self._enable()

    def _check_raw(self) -> None:
        if self.check_raw is not None:
            self.check_raw(sorted(self.excluded))

    def current_grid(self) -> VideoGrid:
        """The grid of the page shown."""
        return self.full_grid if self.pages.currentIndex() == FULL_PAGE else self.grid

    def _reasons(self) -> list[None | str]:
        """
        Why each step is not open (`None` for those open): the reason the QC
        page gave (`why_closed`), or its videos not here.
        """
        here = (bool(self.full_videos), True, self._corrected_there())

        return [
            reason or (None if there else NOT_HERE)
            for reason, there in zip(self.why_closed, here)
        ]

    def _open(self, step: int) -> int:
        """
        `step` if open, else the last open one before it, else the first
        open one (the tests when none is).
        """
        opened = [s for s, reason in enumerate(self._reasons()) if reason is None]

        if not opened:
            return TESTS_STEP

        return max((s for s in opened if s <= step), default=opened[0])

    def _show_steps(self) -> None:
        """The steps open enabled, the others greyed with why in their tip."""
        for action, (_, title, key), reason in zip(
            self.step_actions, STEP_ACTIONS, self._reasons()
        ):
            action.setEnabled(reason is None)
            action.setToolTip(self._tip(title, key) + (f"\n{reason}" if reason else ""))

    def show_step(self, step: int) -> None:
        """
        Show `step`, or the open step nearest before it (see `_open`): the
        raw check (the raw video alone), the tests, or the final check
        (raw | corrected), the first and the last on the same page.
        """
        for grid in (self.grid, self.full_grid):
            grid.pause()

        step = self._open(step)

        if step != TESTS_STEP and step != self.full_shown:
            self.full_shown = step
            videos = self.full_videos[:1] if step == RAW_STEP else self.full_videos[1:]
            self.full_frames = self.frame_maps[step]
            data = self.full_data
            self.full_x = (
                None if data is None else frame_positions(self.full_frames, data)
            )
            self.full_grid.set_videos(videos, columns=len(videos))
            self.history = [
                e for e in self.history if e[0] != "hide" or e[1] is not self.full_grid
            ]

        self.step = step
        self.pages.setCurrentIndex(TESTS_PAGE if step == TESTS_STEP else FULL_PAGE)
        {
            RAW_STEP: self.raw_action,
            TESTS_STEP: self.tests_action,
            FINAL_STEP: self.final_action,
        }[step].setChecked(True)
        self._enable()

    # ----------------------------------------------------------------------- #
    # The bars
    # ----------------------------------------------------------------------- #

    def _bar(self, name: str, row: QHBoxLayout) -> QToolBar:
        """A vertical bar of icons, as the main window has them."""
        bar = QToolBar(name)
        bar.setOrientation(Qt.Orientation.Vertical)
        bar.setMovable(False)
        bar.setIconSize(QSize(style.BAR_ICON_PX, style.BAR_ICON_PX))
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        holder = QWidget()
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(*style.BAR_MARGINS)
        holder_layout.addWidget(bar)
        row.addWidget(holder)

        return bar

    def _foot(self, bar: QToolBar) -> None:
        """Push what follows to the bottom of the bar."""
        filler = QWidget()
        filler.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        bar.addWidget(filler)

    def _action(
        self, bar: QToolBar, symbol: str, title: str, key: str, checkable=False
    ) -> QAction:
        """A bar button with its shortcut, named in its tooltip."""
        action = QAction(icon(symbol), "", self)
        sequence = QKeySequence(key)
        action.setShortcut(sequence)
        action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        action.setToolTip(self._tip(title, key))
        action.setCheckable(checkable)
        bar.addAction(action)
        button = bar.widgetForAction(action)

        if isinstance(button, QToolButton):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        return action

    @staticmethod
    def _tip(title: str, key: str) -> str:
        """A tooltip naming its shortcut, as this system writes it."""
        native = QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText)

        return f"{title} ({native})"

    # ----------------------------------------------------------------------- #
    # Videos
    # ----------------------------------------------------------------------- #

    def set_runs(self, runs: list[Run]) -> None:
        """
        Show the raw video and `runs`' test videos, those downloaded, without
        the acquisitions `left_out`.
        """
        videos = []
        self.all_runs, self.runs = list(runs), {}
        raw = raw_video(self.folder)

        def shown(path: Path) -> None | np.ndarray:
            return _kept(read_frame_map(frame_map_path(path)), self.left_out)

        if raw is not None:
            # Gray, as its correlation on the plots
            videos.append(
                Video("raw", raw, candidate=False, color=RAW_COLOR, shown=shown(raw))
            )

        absent = []

        for run in runs:
            path = test_video(run.folder)

            if path is None:
                absent.append(run.name)
                continue

            run = self._without(run)
            color = run_color(len(self.runs))
            videos.append(
                Video(run.name, path, numbers_line(run), color=color, shown=shown(path))
            )
            self.runs[run.name] = run

        self.grid.set_videos(videos)
        problems = ([] if raw is not None else ["raw"]) + absent
        notes = [f"Not downloaded yet: {', '.join(problems)}"] if problems else []

        if not runs:
            notes.append("No test run finished yet")

        if raw is not None and self.left_out:
            kept = shown(raw)

            if kept is not None and not len(kept):
                notes.append("The raw check excluded every test acquisition")

        notes += self._load_plots(videos, raw)
        self.missing.setText("\n".join(notes))
        self._enable()

    def _without(self, run: Run) -> Run:
        """
        `run` with its numbers without the acquisitions `left_out`, from its
        local files (none when they cannot be read).
        """
        if not self.left_out:
            return run

        try:
            numbers = test_numbers(run_numbers(run.folder, self.left_out))
        except (OSError, ValueError, KeyError):
            numbers = dict.fromkeys(TEST_NUMBERS)

        return replace(run, **numbers)

    def _load_plots(self, videos: list[Video], raw: None | Path) -> list[str]:
        """
        Read the runs' per-frame numbers for the plots, and where each video
        frame falls on them (from the raw video's frame map). Returns what
        could not be plotted, in words.
        """
        series, missing = [], []

        for video in videos:
            if video.name not in self.runs:
                continue

            data = read_summary(self.runs[video.name].folder)

            if data is None:
                missing.append(video.name)
            else:
                data = summary_without(data, self.left_out)
                series.append(Series(video.name, video.color, data))

        self.plots.set_series(series)
        self.frame_x = None

        if series and raw is not None:
            frames = read_frame_map(frame_map_path(raw))
            kept = _kept(frames, self.left_out)

            if kept is not None:
                frames = frames.iloc[kept].reset_index(drop=True)

            self.frame_x = frame_positions(frames, series[0].data)

        self._mark_frame(self.grid.index)

        if missing:
            return [f"No per-frame numbers to plot (older tests): {', '.join(missing)}"]

        return []

    def _mark_frame(self, index: int) -> None:
        """Mark the frame the videos show on the plots."""
        x = self.frame_x
        self.plots.set_marker(
            float(x[index]) if x is not None and index < len(x) else None
        )

    def _picked_run(self) -> None | Run:
        """The focused run, when one alone is."""
        picked = self.grid.focused

        if len(picked) != 1:
            return None

        return self.runs.get(picked[0].name)

    def set_status(
        self,
        text: str,
        why_closed: None | Sequence[None | str] = None,
        at: None | int = None,
        left_out: None | Collection[int] = None,
    ) -> None:
        """
        Show the experiment status (see `pane_qc.my_experiments`), and when
        given (both), why each step is not open (`why_closed`) and the step
        the work is at (`at`), shown when it moved on, or when the step shown
        closed. Given `left_out` (other than before), the tests are shown
        again without those acquisitions, keeping the runs starred and
        hidden.
        """
        self.state.setText(f"Status: {text}")

        if left_out is not None:
            self.leave_out(left_out)

        if why_closed is None or at is None:
            return

        moved = at != self.at
        self.why_closed, self.at = list(why_closed), at
        self._show_steps()
        step = self._open(self.at if moved else self.step)

        if step != self.step:
            self.show_step(step)

    def leave_out(self, acq_ids: Collection[int]) -> None:
        """
        Leave the acquisitions `acq_ids` out of the tests (see `left_out`),
        when other than now.
        """
        acq_ids = sorted({int(acq_id) for acq_id in acq_ids})

        if acq_ids == self.left_out:
            return

        self.left_out = acq_ids
        marks = self._draft(TESTS_STEP)
        self.set_runs(self.all_runs)
        self.grid.mark(marks["starred"], marks["hidden"])

    def _corrected_there(self) -> bool:
        """Whether the full run has its corrected video, for the final check."""
        return len(self.full_videos) > 1

    def _show_details(self, video: None | Video = None) -> None:
        """The numbers of the run under the pointer, else the one focused."""
        self.hovered = video
        focused = self.grid.focused
        shown = video or (focused[0] if len(focused) == 1 else None)
        run = None if shown is None else self.runs.get(shown.name)
        self.details.setText("" if run is None else details_line(run))

    def _enable(self, *_) -> None:
        tests = self.step == TESTS_STEP
        full = not tests  # the raw or the final check
        grid = self.current_grid()
        focused = grid.focused

        # The selection, the same on every page
        self.only_action.setEnabled(bool(focused))
        self.all_action.setEnabled(not grid.showing_all)
        self.select_action.setEnabled(bool(grid.visible()))
        self.clear_action.setEnabled(bool(focused))
        self.star_action.setEnabled(bool(focused))
        self.aside_action.setEnabled(bool(focused))
        last = self._last_undo()
        self.back_action.setEnabled(last is not None)
        self.back_action.setToolTip(
            self._tip(
                {
                    None: "Undo",
                    "hide": "Undo last hide",
                    "exclude": "Undo last exclusion",
                    "keep": "Undo last keep",
                }[None if last is None else last[0]],
                "Ctrl+Z",
            )
        )

        # Each page's own: the report and Pick candidate for the tests;
        # Exclude for the checks, which end with the raw check or Approve
        # (with the same exclusions)
        self.pick_action.setVisible(tests and self.pick is not None)
        checking = self.step == RAW_STEP and self.check_raw is not None
        approving = self.step == FINAL_STEP and self.approve is not None
        self.check_action.setVisible(checking)
        self.check_action.setEnabled(checking)
        self.approve_action.setVisible(approving)
        self.approve_action.setEnabled(approving)
        self.exclude_action.setEnabled(full and self.full_frames is not None)
        run = self._picked_run() if tests else None
        self.report_action.setEnabled(
            run is not None and (run.folder / "shifts.png").is_file()
        )
        self.pick_action.setEnabled(run is not None)

        if tests:
            self.plots.show_runs([video.name for video in focused])
            self._show_details(self.hovered)

    def _menu(self, tile, where) -> None:
        """The tools for a tile, at `where` (a right click)."""
        menu = QMenu(self)
        grid = self.current_grid()

        if tile in grid.aside:
            menu.addAction("Show again", lambda: grid.bring_back(tile))
        else:
            for action, text in (
                (self.only_action, "Show selected"),
                (self.star_action, "Unstar" if tile.starred else "Star"),
                (self.aside_action, "Hide"),
                (self.report_action, "Open the report"),
                (self.pick_action, "Pick candidate"),
            ):
                if action.isVisible() and (
                    action.isEnabled() or self.step == TESTS_STEP
                ):
                    item = menu.addAction(text, action.trigger)
                    item.setEnabled(action.isEnabled())
                    item.setShortcut(action.shortcut())

        menu.popup(where)

    def _pick(self) -> None:
        run = self._picked_run()

        if run is not None and self.pick is not None:
            # The runs hidden, as a ranking; the raw video is no candidate
            hidden = [video.name for video in self.grid.set_aside if video.candidate]
            self.pick(run.name, hidden)

    def _show_report(self) -> None:
        run = self._picked_run()

        if run is None:
            return

        path = run.folder / "shifts.png"

        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.status(f"Could not open {path}")

    def _show_saved(self) -> None:
        """The experiment's corrected files and its reference, on the share."""
        folder = self.saved_folder

        if folder is None or not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(folder))
        ):
            self.status(f"Could not open {folder}")

    def _toggle_full_screen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    # ----------------------------------------------------------------------- #
    # Drafts
    # ----------------------------------------------------------------------- #

    def _draft(self, step: int) -> dict:
        """What a draft of `step` keeps now (see the class description)."""
        if step == TESTS_STEP:
            return {
                "hidden": [video.name for video in self.grid.set_aside],
                "starred": [video.name for video in self.grid.starred],
            }

        if step == FINAL_STEP:
            frames = self.frame_maps.get(FINAL_STEP)
            shown = set() if frames is None else set(frames["acq_id"].astype(int))

            return {"excluded": [acq_id for acq_id in self.excluded if acq_id in shown]}

        return {"excluded": list(self.excluded)}

    def _draft_changed(self, *_) -> None:
        """Keep a draft of the step shown, once the changes pause."""
        if self.keep is not None:
            self.unsaved.add(self.step)
            self.saving.start()

    def save_drafts(self) -> None:
        """Hand `keep` the draft of each step changed since it was kept."""
        self.saving.stop()

        for step in sorted(self.unsaved):
            draft = self._draft(step)

            if self.keep is not None and draft != self.kept[step]:
                self.kept[step] = draft
                self.keep(step, draft)

        self.unsaved.clear()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.save_drafts()

        for grid in (self.grid, self.full_grid):
            grid.pause()
            grid.stop_reading()
            grid.close_streams()

        self.closed.emit()
        super().closeEvent(event)
