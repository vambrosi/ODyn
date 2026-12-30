"""
The window the ROIs of a group are curated in, opened from the QC page for
an approved experiment: the Cellpose candidates of the group
(`odyn.segmentation`) over its mean image, as cells to keep, resize, add and
reject (`Curation`). As the motion correction window, it has its steps on a
bar at the left, a page each: Curate ROIs, described here, and Traces, what
the ROIs submitted do (`traces_page`), once the cluster has their traces
(where the QC page opens it then).

The cells start as Cellpose keeps them at its defaults. The cells kept have
solid outlines; those not kept are dashed and hidden unless shown, in three
sets: rejected, excluded by area (outside the area range), and excluded by
Cellpose (dropped at its defaults: the flow check, or too small, at
threshold 0). A cell leaves a dashed set only by an edit that keeps it.

A click on a cell selects it, and it stays selected, however small,
rejected or outside the area range, until a click on it again, Esc, or an
undo that takes it away. A click on a cell excluded by Cellpose, shown or
not, adds it instead, as a click anywhere else adds the candidate there, or
grows the cell of that basin until it takes the point clicked
(`Curation.add`); where Cellpose has no basin, it grows a cell from the mean
image (`Curation.grow`), over the pixels of no kept cell and of no other cell
grown from the image. Such a cell keeps its pixels until it is edited, and
Cellpose cells go around it. The card of a cell switches it between its
basin and the image.

- **Above the image**, the legend of the outlines (`LEGEND`): the selected
  one white; Cellpose cyan, resized pink, added from a basin green, and
  added from the image amber; rejected red, excluded by area gray, and
  excluded by Cellpose violet, dashed.
- **The bar at the right**, as in the other windows: undo and redo; the
  outlines and each dashed set, shown or hidden; fit, and the brightness and
  gamma of the image; the mean image shown or not, Select all, Clear
  selection, Back to average, the two fits of the plot ranges, and the fit
  of the heatmap colors, of the trace page; the shortcuts (`KEYS`, on
  a card in the middle of the image); and at its foot Submit, or on the
  trace page, while its traces wait for a check, Mark traces as checked.
  The tools of the other page are hidden.
- **Under the image**, for all cells: the threshold of every cell without a
  size of its own (to the right, lower: every cell larger), the area range
  (um2: cells outside it are excluded), and the counts.
- **The card of the selected cell**, over the image, in the corner that
  leaves the cell in view: its number and threshold, what sets it apart
  (`cell_state`), its size in pixels and um2 on a logarithmic slider, Using
  Cellpose basin (off: grown from the image), Follow threshold and Reject
  (Restore once rejected, Delete for a cell grown where no basin is).

The wheel zooms at the pointer and a drag pans. The outlines run along the
edges of the pixels.

The edits go to the QC page as they are made (`keep`), which keeps them on
this computer as a draft (see `cache`), and the window starts from that
draft (`draft`) when it is on the same candidates. Without one, the window
starts from the ROIs submitted last for the same candidates, if any, and
else from the cells Cellpose keeps. Submit, at the foot of the bar, hands
the ROIs as they stand (`Curated`) to the QC page, which writes them beside
the candidates and claims them for the cluster, and Mark traces as checked
hands it the traces file shown, whose check it claims; the window writes
no file. The candidates, the mean image and the ROIs submitted before are
read from the share, off the main thread.
"""

from __future__ import annotations

import math

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile

from PySide6.QtCore import (
    QEvent,
    QObject,
    QRectF,
    QSize,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QKeySequence,
    QPainter,
    QPainterPath,
    QShortcut,
)
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from ..groups import newest_roi_traces
from ..segmentation import FLOOR, THRESHOLD, Candidates, Curation, Edits
from ..segmentation import curated_edits, curated_sets, fingerprint, read_candidates
from . import cache, style
from .canvas import CellCanvas, gray8, levels16, outline
from .symbols import icon
from .traces_page import TracesPage

# The steps on the bar at the left, a page each
CURATE_STEP, TRACES_STEP = 0, 1

# The threshold slider: from this down to the lowest threshold kept, in these
# steps, so that to the right every cell is larger
TOP_THRESHOLD = 3.0
THRESHOLD_STEP = 0.05

# The size slider, logarithmic from one pixel to the whole basin
SIZE_STEPS = 1000

# The brightness and gamma of the mean image (`gray8`), each from its slider
# (low, high, at first; in steps of `LEVEL_STEP`)
BRIGHTNESS = (0.5, 4.0, 1.0)
GAMMA = (0.2, 1.5, 0.5)
LEVEL_STEP = 0.05

# The legend above the image: each kind of outline and what it means
LEGEND = {
    "selected": "Selected",
    "cellpose": "Cellpose",
    "resized": "Resized",
    "added": "Added from basin",
    "image": "Added from image",
    "rejected-dashed": "Rejected",
    "excluded-dashed": "Excluded by area",
    "dropped-dashed": "Excluded by Cellpose",
}

# The dashed set of each reason not to keep a cell (`Cell.excluded_by`)
DASHED = {"rejected": "rejected", "area": "excluded", "cellpose": "dropped"}

# The shortcuts, as the tooltips and the shortcuts card name them (on the
# card in this order, then what the mouse does)
KEYS = {
    "smaller": ("[", "Decrease cell area by 1 px"),
    "larger": ("]", "Increase cell area by 1 px"),
    "follow": ("T", "Follow the global threshold"),
    "basin": ("B", "Switch between basin and image"),
    "reject": ("Backspace, Delete", "Reject, restore, or delete the cell"),
    "deselect": ("Esc", "Deselect the cell"),
    "undo": ("Ctrl+Z", "Undo"),
    "redo": ("Ctrl+Shift+Z", "Redo"),
    "outlines": ("O", "Show outlines"),
    "show-rejected": ("R", "Show rejected cells"),
    "show-excluded": ("E", "Show cells excluded by area"),
    "show-dropped": ("C", "Show cells excluded by Cellpose"),
    "fit": ("0", "Show whole image"),
    "image": ("I", "Brightness and gamma"),
    "help": ("?", "Shortcuts"),
    "submit": ("Ctrl+Return", "Submit the ROIs"),
}
MOUSE = (
    ("Click", "Select a cell, or add the one there"),
    ("Drag", "Pan"),
    ("Wheel", "Zoom"),
)

# The steps, and the tools of the trace page: its card lists these, the
# tools it has of `KEYS` (`SHARED`), and what the mouse does there
STEPS = {
    "curate": ("Ctrl+1", "Curate ROIs"),
    "traces": ("Ctrl+2", "Traces"),
}
TRACE_KEYS = {
    "select-all": ("Ctrl+A", "Select all ROIs"),
    "clear-focus": ("Esc", "Clear selection"),
    "odors": ("Up, Down", "Previous or next odor"),
    "frames": ("Left, Right", "Previous or next frame"),
    "average": ("A", "Back to average"),
    "fit-shown": ("F", "Fit plot ranges to what they show"),
    "fit-all": ("Shift+F", "Fit plot ranges to all ROI means"),
    "fit-colors": ("H", "Fit heatmap colors"),
    "mean-image": ("M", "Show mean image"),
    "check-traces": ("Ctrl+Return", "Mark traces as checked"),
}
SHARED = ("outlines", "fit", "image", "help")
TRACE_MOUSE = (
    ("Click", "Select a ROI, on map or heatmap"),
    ("Shift+click", "Add or remove a ROI"),
    ("Shift+drag", "Add ROIs in a rectangle"),
    ("Click on plots", "Show that time on map"),
    ("Wheel on plots", "Zoom their range"),
    ("Drag their numbers", "Move their range"),
    ("Double-click a number", "Type it (plots and color bar)"),
    ("Drag", "Pan the map"),
    ("Wheel", "Zoom the map"),
)
ALL_KEYS = {**KEYS, **STEPS, **TRACE_KEYS}

# The area range applies once its typing or its arrows pause this long
AREA_DELAY_MS = 300

# The card of the selected cell, at least this wide (or as its buttons
# need), kept this far from the edges of the image and from the cell
CARD_WIDTH_PX = 340
CARD_MARGIN_PX = 12

DRAFT_VERSION = 3


def draft_name(group_id: int, user: str) -> str:
    """
    The name of a draft of `user` for group `group_id` beside the local copy
    of its candidates, which the QC page moves to `cache.draft_path`.
    """
    return f"rois_group_{int(group_id)}_{user}.draft.json"


def draft_edits(draft: None | dict, found: Candidates) -> None | Edits:
    """The edits of `draft` (see `CurationWindow`), if made on `found`."""
    try:
        if draft is None or draft.get("candidates") != fingerprint(found):
            return None

        return Edits.from_json(draft["edits"])

    except (ValueError, KeyError, TypeError):
        return None


def _log_value(value: float, low: float, high: float, steps: int) -> int:
    """Where `value` sits on a logarithmic slider from `low` to `high`."""
    share = math.log(value / low) / math.log(high / low)

    return round(min(max(share, 0.0), 1.0) * steps)


def _log_number(position: int, low: float, high: float, steps: int) -> float:
    """The value at `position` of a logarithmic slider from `low` to `high`."""
    return low * (high / low) ** (position / steps)


def size_position(size: int, total: int) -> int:
    """Where `size` px sits on the size slider of a basin of `total` px."""
    if total <= 1 or size <= 1:
        return 0

    return _log_value(min(size, total), 1, total, SIZE_STEPS)


def size_at(position: int, total: int) -> int:
    """The size at `position` of the size slider of a basin of `total` px."""
    if total <= 1:
        return 1

    return min(total, max(1, round(_log_number(position, 1, total, SIZE_STEPS))))


def threshold_position(threshold: float) -> int:
    """Where `threshold` sits on the threshold slider."""
    return round((TOP_THRESHOLD - threshold) / THRESHOLD_STEP)


def threshold_at(position: int) -> float:
    """The threshold at `position` of the threshold slider (never `-0.0`)."""
    return round(TOP_THRESHOLD - position * THRESHOLD_STEP, 6) + 0.0


def load(mean: Path, candidates: Path, group_id: None | int = None) -> dict:
    """
    The mean image of a group and its candidates, ready to curate, and the
    ROIs submitted last on these candidates for group `group_id`
    (`submitted`, see `submitted_last`; `None` without a group). Raises
    `FileNotFoundError` naming the one missing.
    """
    for path in (candidates, mean):
        if not Path(path).is_file():
            raise FileNotFoundError(str(path))

    image = np.asarray(tifffile.imread(mean), np.float32)
    found = read_candidates(candidates)

    if image.shape != found.basins.shape:
        raise ValueError(
            f"The mean image is {image.shape} but the candidates are "
            f"{found.basins.shape}: made from another image."
        )

    curation = Curation(found, image=image)
    submitted = (
        None if group_id is None else submitted_last(candidates, found, group_id)
    )

    return {
        "levels": levels16(image),
        "found": found,
        "curation": curation,
        "submitted": submitted,
    }


def submitted_last(
    candidates: Path, found: Candidates, group_id: int
) -> None | tuple[Edits, dict]:
    """
    The edits of the ROIs submitted last for group `group_id` on the
    candidates `found` (the file `candidates`, beside which they are), with
    what was said of them; `None` when there are none. ROIs submitted on
    other candidates, or with edits of another version (`DRAFT_VERSION`),
    are passed over.
    """
    mine = fingerprint(found)

    for path in curated_sets(Path(candidates).parent, group_id):
        try:
            made_on, edits, about = curated_edits(path)
        except (OSError, ValueError, KeyError, TypeError):
            continue  # not readable: the one before, then

        if made_on == mine and about.get("edits_version") == DRAFT_VERSION:
            return edits, about

    return None


def _native(key: str) -> str:
    """A key as this system writes it (on a Mac, Ctrl+Z is ⌘Z)."""
    return QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText)


@contextmanager
def _quiet(widget: QObject):
    """`widget` set without its signals firing."""
    blocked = widget.blockSignals(True)

    try:
        yield widget
    finally:
        widget.blockSignals(blocked)


class _Loader(QThread):
    """Runs `load` on its own thread; `loaded` gets a dict or a problem."""

    loaded = Signal(object)

    def __init__(self, mean: Path, candidates: Path, group_id: int, parent=None):
        super().__init__(parent)
        self.mean, self.candidates, self.group_id = mean, candidates, group_id

    def run(self) -> None:  # noqa: D102 (Qt's)
        try:
            self.loaded.emit(load(self.mean, self.candidates, self.group_id))
        except FileNotFoundError as error:
            self.loaded.emit(("missing", str(error)))
        except Exception as error:
            self.loaded.emit(("failed", f"{type(error).__name__}: {error}"))


class _NoWheel(QObject):
    """Swallows the wheel events of what it is installed on."""

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt's name)
        return event.type() == QEvent.Type.Wheel


class _Swatch(QWidget):
    """An outline of the legend, on a chip as dark as the image."""

    def __init__(self, kind: str, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.setFixedSize(22, 14)

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0))
        painter.drawRoundedRect(QRectF(self.rect()), 3, 3)
        painter.setPen(CellCanvas._pen(self.kind, 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(5, 3.5, -5, -3.5), 3, 3)
        painter.end()


class _Help(QFrame):
    """The shortcuts card: a click on it puts it away."""

    dismissed = Signal()

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.dismissed.emit()


def count_lines(cells) -> list[str]:
    """
    The counts of the cells kept, and of those excluded (each in one set), a
    line each, with their parts in brackets; a part with no cell is left
    out, and so are the brackets with none, and the excluded if none.
    """
    kept = [cell for cell in cells if cell.kept]
    reasons = [cell.excluded_by for cell in cells if not cell.kept]
    noun = "cell" if len(kept) == 1 else "cells"
    kinds = [cell.kind for cell in kept]
    lines = [
        f"{len(kept)} {noun} kept"
        + _parts(
            (kinds.count("resized"), "resized"),
            (kinds.count("added"), "added from basin"),
            (kinds.count("image"), "added from image"),
        )
    ]

    if reasons:
        lines.append(
            f"{len(reasons)} excluded"
            + _parts(
                (reasons.count("rejected"), "rejected"),
                (reasons.count("area"), "excluded by area"),
                (reasons.count("cellpose"), "excluded by Cellpose"),
            )
        )

    return lines


def counts_text(cells) -> str:
    """The line of counts under the image: the `count_lines` joined."""
    return " and ".join(count_lines(cells))


def _parts(*counts: tuple[int, str]) -> str:
    """The counts above 0, as " (n name, ...)", or nothing."""
    shown = [f"{count} {name}" for count, name in counts if count]

    return f" ({', '.join(shown)})" if shown else ""


def _submitted_by(about: dict) -> str:
    """Who submitted ROIs, and when: "alice on 2026-11-17 at 14:02"."""
    who = str(about.get("user") or "someone")

    try:
        when = datetime.fromisoformat(str(about["submitted_at"]))
    except (KeyError, ValueError):
        return who

    return f"{who} on {when:%Y-%m-%d at %H:%M}"


def cell_state(cell) -> str:
    """
    What sets `cell` apart, for the second line of its card: added or
    resized, rejected, excluded by area (empty for a cell of Cellpose that
    follows the global threshold and is kept, and the first line says when a
    cell is grown from the image).
    """
    parts = [cell.kind] if cell.kind in ("added", "resized") else []
    parts += ["rejected"] if cell.rejected else []
    parts += ["excluded by area"] if cell.outside else []

    if len(parts) > 1:
        return f"{', '.join(parts[:-1])} and {parts[-1]}"

    return "".join(parts)


class CurationWindow(QWidget):
    """
    The ROIs of group `group_id` (see the module description): the
    candidates in the file `candidates`, over the mean image in the file
    `mean`, starting from the edits of `draft` (as `cache.read_draft` reads
    it) when made on them. A moment after the last change, and on closing,
    `keep(draft)` gets the edits as they stand (`{"candidates", "edits"}`,
    of shape `DRAFT_VERSION`); without `keep` they are not kept. Submit
    calls `submit(curated, counts)` with the ROIs as they stand (`Curated`)
    and their counts (`count_lines`); without `submit` there is no Submit.
    The trace page reads the newest traces of the group in the
    main folder `main_folder` (of `project`, if any); without it there is
    none. Mark traces as checked calls `check_traces(path)` with the file
    shown there; without `check_traces` there is none. The window opens on
    `first_step`. `closed` fires as the window closes.
    """

    closed = Signal()

    def __init__(
        self,
        title: str,
        group_id: int,
        mean: Path,
        candidates: Path,
        parent=None,
        submit=None,
        main_folder: None | Path = None,
        project: None | str = None,
        check_traces=None,
        first_step: int = CURATE_STEP,
        draft: None | dict = None,
        keep=None,
    ):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"ROIs: {title}")
        self.setStyleSheet(style.window_stylesheet())  # as the main window
        self.group_id = int(group_id)
        self.mean, self.candidates = Path(mean), Path(candidates)
        self.draft = draft
        self.keep = keep
        self.kept: None | dict = None  # what `keep` got last
        self.submit = submit
        self.check_traces = check_traces
        self.main_folder = None if main_folder is None else Path(main_folder)
        self.project = project
        self.found: None | Candidates = None
        self.curation: None | Curation = None
        self.levels: None | np.ndarray = None  # the mean image (`levels16`)
        self.selected: None | int = None  # a cell, by its number
        self.undo_stack: list[Edits] = []
        self.redo_stack: list[Edits] = []
        self._outlines: dict[int, tuple[tuple, QPainterPath, QRectF]] = {}
        self._pending_threshold: None | float = None
        self._card_sized = False  # as wide as its buttons need (`_size_card`)

        # The draft is kept once the edits pause
        self.saving = self._timer(cache.DRAFT_DELAY_MS, self.save_draft)
        # A threshold drag applies the latest position, not every one passed
        self.thresholding = self._timer(0, self._apply_threshold)
        # The area range applies once the typing or the arrows pause
        self.ranging = self._timer(AREA_DELAY_MS, self._area_changed)

        self.no_wheel = _NoWheel(self)
        self.canvas = CellCanvas()
        self.canvas.message = "Reading the Cellpose candidates and the mean image..."
        self.canvas.clicked.connect(self.click)
        self.canvas.viewed.connect(self._place_card)
        self.card = self._card(self.canvas)  # floats over the image
        self.help = self._help_card(self.canvas)  # over the card too
        self.canvas.viewed.connect(self._place_help)
        self.line = QLabel("")  # what the last click did, or what went wrong
        self.line.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.traces = TracesPage()
        self.traces.changed.connect(self._enable)
        self.trace_help = self._help_card(self.traces, trace_page=True)
        self.traces.canvas.viewed.connect(self._place_help)

        self.pages = QStackedWidget()
        self.pages.addWidget(self._curate_page())
        self.pages.addWidget(self.traces)
        middle = QHBoxLayout()
        middle.setContentsMargins(0, 0, 0, 0)
        middle.setSpacing(0)
        middle.addWidget(self._steps())
        middle.addWidget(self.pages, stretch=1)
        middle.addWidget(self._toolbar())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 6)
        layout.addLayout(middle, stretch=1)

        self._shortcuts()
        self._show_image()  # the trace page takes the look of the image
        self.show_step(first_step)
        self.resize(1300, 850)

        self.loader = _Loader(self.mean, self.candidates, self.group_id, self)
        self.loader.loaded.connect(self._loaded)
        self.loader.start()

    # ----------------------------------------------------------------- #
    # Building
    # ----------------------------------------------------------------- #

    def _timer(self, delay_ms: int, then) -> QTimer:
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(delay_ms)
        timer.timeout.connect(then)

        return timer

    def _curate_page(self) -> QWidget:
        """The image and its legend, its controls under it, and the status."""
        view = QVBoxLayout()
        view.setContentsMargins(0, 0, 0, 0)
        view.setSpacing(0)
        view.addWidget(self._legend())
        view.addWidget(self.canvas, stretch=1)
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(view, stretch=1)
        column.addWidget(self._controls())
        column.addLayout(self._status())

        return page

    @staticmethod
    def _bar(name: str) -> tuple[QToolBar, QWidget]:
        """A vertical bar of icons, as the other windows have them."""
        bar = QToolBar(name)
        bar.setOrientation(Qt.Orientation.Vertical)
        bar.setMovable(False)
        bar.setIconSize(QSize(style.BAR_ICON_PX, style.BAR_ICON_PX))
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        holder = QWidget()
        column = QVBoxLayout(holder)
        column.setContentsMargins(*style.BAR_MARGINS)
        column.addWidget(bar)

        return bar, holder

    def _steps(self) -> QWidget:
        """The steps, on a bar at the left (Traces only with a main folder)."""
        bar, holder = self._bar("Steps")
        self.steps = QActionGroup(self)

        for step, name in ((CURATE_STEP, "curate"), (TRACES_STEP, "traces")):
            action = self._action(bar, name, lambda step=step: self.show_step(step))
            action.setCheckable(True)
            self.steps.addAction(action)

        self.steps.actions()[CURATE_STEP].setChecked(True)
        self.steps.actions()[TRACES_STEP].setEnabled(self.main_folder is not None)

        return holder

    def _toolbar(self) -> QWidget:
        """The tools, on a bar at the right, as the other windows have them."""
        bar, holder = self._bar("ROIs")
        self.undo_action = self._action(bar, "undo", self.undo)
        self.redo_action = self._action(bar, "redo", self.redo)
        undo_gap = bar.addSeparator()
        self.outlines = self._action(
            bar, "outlines", self._outlines_toggled, checked=True
        )
        self.show_rejected = self._action(
            bar, "show-rejected", lambda _: self.redraw(), checked=False
        )
        self.show_excluded = self._action(
            bar, "show-excluded", lambda _: self.redraw(), checked=False
        )
        self.show_dropped = self._action(
            bar, "show-dropped", lambda _: self.redraw(), checked=False
        )
        bar.addSeparator()
        self._action(bar, "fit", self.fit)
        # A menu, which I opens too (`_shortcuts`)
        self.image_action = self._action(bar, "image", None)
        self.image_action.setMenu(self._image_menu())
        self.image_button = bar.widgetForAction(self.image_action)
        self.image_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.image_button.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        self.mean_action = self._action(
            bar, "mean-image", self.traces.show_mean, checked=True
        )
        trace_gap = bar.addSeparator()
        self.select_action = self._action(bar, "select-all", self.traces.select_all)
        # Esc has a shortcut of its own (`_escape`), so none here
        self.clear_action = self._action(bar, "clear-focus", None)
        self.clear_action.triggered.connect(
            lambda _=False: self.traces.clear_selection()
        )
        self.average_action = self._action(bar, "average", self.traces.show_window)
        self.fit_shown_action = self._action(bar, "fit-shown", self.traces.fit_shown)
        self.fit_all_action = self._action(bar, "fit-all", self.traces.fit_all)
        self.fit_colors_action = self._action(bar, "fit-colors", self.traces.fit_colors)
        bar.addSeparator()
        self.help_action = self._action(bar, "help", self._show_help, checked=False)

        # The decision at the foot, as in the other windows, one per page
        filler = QWidget()
        filler.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        bar.addWidget(filler)
        self.submit_action = self._action(bar, "submit", self._submit)
        self.check_action = self._action(bar, "check-traces", self._check_traces)

        # The tools of one page, hidden on the other (`_enable`)
        self.curate_tools = [
            self.undo_action,
            self.redo_action,
            undo_gap,
            self.show_rejected,
            self.show_excluded,
            self.show_dropped,
        ]
        self.trace_tools = [
            self.mean_action,
            trace_gap,
            self.select_action,
            self.clear_action,
            self.average_action,
            self.fit_shown_action,
            self.fit_all_action,
            self.fit_colors_action,
        ]

        return holder

    def _action(
        self,
        bar: QToolBar,
        name: str,
        then,
        checked: None | bool = None,
        title: str = "",
    ) -> QAction:
        """
        A bar button doing `then`, with the icon `name` and its shortcut and
        title in `ALL_KEYS` (or `title`, with no shortcut), both in its
        tooltip; a toggle when `checked` says how it starts.
        """
        key, title = ALL_KEYS.get(name, ("", title))
        action = QAction(icon(name), title, self)
        action.setToolTip(self._tip(name) if key else title)

        if key and then is not None:
            action.setShortcut(QKeySequence(key))
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)

        if checked is not None:
            action.setCheckable(True)
            action.setChecked(checked)
            action.toggled.connect(then)
        elif then is not None:
            action.triggered.connect(lambda _=False: then())

        bar.addAction(action)
        button = bar.widgetForAction(action)

        if isinstance(button, QToolButton):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        return action

    def _image_menu(self) -> QMenu:
        """Brightness and gamma of the mean image, under the image tool."""
        self.brightness = self._level_slider(BRIGHTNESS, "Brightness")
        self.gamma = self._level_slider(GAMMA, "Gamma (lower: dim parts brighter)")
        panel = QWidget()
        rows = QFormLayout(panel)
        rows.setContentsMargins(12, 8, 12, 8)
        rows.addRow("Brightness", self.brightness)
        rows.addRow("Gamma", self.gamma)
        panel.setMinimumWidth(280)
        menu = QMenu(self)
        holder = QWidgetAction(menu)
        holder.setDefaultWidget(panel)
        menu.addAction(holder)

        return menu

    def _controls(self) -> QWidget:
        """Under the image, for all cells: the threshold and the area range."""
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 6, 8, 0)

        row.addWidget(QLabel("Threshold"))
        row.addWidget(self._small("smaller cells"))
        self.threshold = QSlider(Qt.Orientation.Horizontal)
        self.threshold.setRange(0, threshold_position(FLOOR))
        self.threshold.setValue(threshold_position(THRESHOLD))
        self.threshold.sliderPressed.connect(self.remember)
        self.threshold.valueChanged.connect(self._threshold_moved)
        row.addWidget(self.threshold, stretch=3)
        row.addWidget(self._small("larger cells"))
        self.threshold_line = QLabel("")
        self.threshold_line.setMinimumWidth(
            self.threshold_line.fontMetrics().horizontalAdvance("-0.00 (default)")
        )
        row.addWidget(self.threshold_line)

        row.addSpacing(18)
        row.addWidget(QLabel("Area"))
        self.min_area = self._area_box("")
        self.max_area = self._area_box("no max")
        row.addWidget(self.min_area)
        row.addWidget(QLabel("to"))
        row.addWidget(self.max_area)

        return bar

    def _legend(self) -> QWidget:
        """What the colors of the outlines mean, above the image."""
        row = QWidget()
        items = QHBoxLayout(row)
        items.setContentsMargins(0, 0, 0, 6)
        items.setSpacing(5)

        for kind, text in LEGEND.items():
            items.addWidget(_Swatch(kind))
            items.addWidget(self._small(text))
            items.addSpacing(10)

        items.addStretch(1)

        return row

    def _help_card(self, parent: QWidget, trace_page: bool = False) -> QFrame:
        """
        The shortcuts and what the mouse does, in the middle of `parent`:
        of the curation (over its image), or with `trace_page`, of the
        traces (over the whole page, as its list is longer).
        """
        card = _Help(parent)
        card.setObjectName("help")
        card.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)
        card.installEventFilter(self.no_wheel)
        card.setStyleSheet(
            "QFrame#help { background: palette(window); border: 1px solid "
            f"palette(mid); border-radius: {style.RADIUS}px; }}"
            "QLabel#key { background: palette(base); border: 1px solid "
            "palette(mid); border-radius: 4px; padding: 0px 5px; }"
        )
        column = QVBoxLayout(card)
        column.setContentsMargins(18, 12, 18, 14)
        column.setSpacing(10)
        title = QLabel("Shortcuts")
        title.setStyleSheet("font-weight: bold;")
        column.addWidget(title)
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(5)
        if trace_page:
            shown = [*TRACE_KEYS.values(), *(KEYS[name] for name in SHARED)]
            shown += STEPS.values()
        else:
            shown = [*KEYS.values(), *STEPS.values()]

        keys = [(_native(key), text, "key") for key, text in shown]
        mouse = [
            (word, text, "") for word, text in (TRACE_MOUSE if trace_page else MOUSE)
        ]

        for row, entry in enumerate([*keys, None, *mouse]):
            if entry is None:  # a gap between the keys and the mouse
                grid.setRowMinimumHeight(row, 4)
                continue

            key, text, kind = entry
            name = QLabel(key)
            name.setObjectName(kind)
            grid.addWidget(name, row, 0, alignment=Qt.AlignmentFlag.AlignLeft)
            grid.addWidget(QLabel(text), row, 1)

        column.addLayout(grid)
        card.dismissed.connect(lambda: self.help_action.setChecked(False))
        card.hide()

        return card

    def _status(self) -> QHBoxLayout:
        """What the last click did, or what went wrong; the counts."""
        row = QHBoxLayout()
        row.setContentsMargins(0, 2, 8, 0)
        row.addWidget(self.line, stretch=1)
        self.counts = QLabel("")
        self.counts.setStyleSheet(style.text_style("computed"))
        row.addWidget(self.counts)

        return row

    def _card(self, parent: QWidget) -> QFrame:
        """
        The selected cell, floating over the image where it leaves the cell
        in view (`_place_card`): what it is, its size, its two buttons.
        """
        card = QFrame(parent)
        card.setObjectName("card")
        # Clicks and the wheel on it stay off the image (and off its slider:
        # the wheel is for zooming, not for resizing a cell by accident)
        card.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)
        card.installEventFilter(self.no_wheel)
        card.setStyleSheet(
            "QFrame#card { background: palette(window); border: 1px solid "
            f"palette(mid); border-radius: {style.RADIUS}px; }}"
        )
        card.setFixedWidth(CARD_WIDTH_PX)  # until it is shown (`_size_card`)
        column = QVBoxLayout(card)
        column.setContentsMargins(12, 8, 12, 4)
        column.setSpacing(4)

        # Two lines, the second often empty, so the card keeps its height
        self.cell_line = QLabel("")
        self.cell_line.setStyleSheet("font-weight: bold;")
        self.cell_state = self._small("")
        self.cell_state.setMinimumHeight(self.cell_state.fontMetrics().height())
        title = QVBoxLayout()
        title.setSpacing(0)
        title.addWidget(self.cell_line)
        title.addWidget(self.cell_state)
        column.addLayout(title)

        size = QHBoxLayout()
        self.size = QSlider(Qt.Orientation.Horizontal)
        self.size.setRange(0, SIZE_STEPS)
        self.size.installEventFilter(self.no_wheel)
        self.size.sliderPressed.connect(self.remember)
        self.size.sliderReleased.connect(self._place_card)
        self.size.valueChanged.connect(self._size_moved)
        size.addWidget(self.size, stretch=1)
        self.size_line = QLabel("")
        self.size_line.setStyleSheet(style.text_style("computed"))
        self.size_line.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        widest = self.size_line.fontMetrics().horizontalAdvance("9999 px, 9999.9 µm²")
        self.size_line.setMinimumWidth(widest)  # the slider keeps its length
        size.addWidget(self.size_line)
        column.addLayout(size)

        tools = QToolBar()
        tools.setIconSize(QSize(18, 18))
        tools.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.use_basin = QAction(icon("use-basin"), "Using Cellpose basin", self)
        self.use_basin.setCheckable(True)
        self.use_basin.setToolTip(self._tip("basin"))
        self.use_basin.triggered.connect(self._use_basin)
        self.follow = QAction(icon("follow-threshold"), "Follow threshold", self)
        self.follow.setToolTip(self._tip("follow"))
        self.follow.triggered.connect(lambda _=False: self.follow_threshold())
        self.reject = QAction(icon("reject"), "Reject", self)
        self.reject.setToolTip(self._tip("reject"))
        self.reject.triggered.connect(lambda _=False: self.toggle_rejection())
        tools.addAction(self.use_basin)
        tools.addAction(self.follow)
        tools.addAction(self.reject)
        column.addWidget(tools)
        self.card_tools = tools
        card.hide()

        return card

    @staticmethod
    def _small(text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet(style.text_style("computed"))

        return label

    @staticmethod
    def _tip(name: str) -> str:
        """The tooltip of `ALL_KEYS[name]`: what it does, and its key."""
        key, title = ALL_KEYS[name]

        return f"{title} ({_native(key)})"

    def _area_box(self, empty: str) -> QDoubleSpinBox:
        """A bound of the area range, in um2; `empty` is how 0 shows."""
        box = QDoubleSpinBox()
        box.setRange(0.0, 100_000.0)
        box.setDecimals(0)
        box.setSingleStep(5.0)
        box.setSuffix(" µm²")

        if empty:
            box.setSpecialValueText(empty)

        # Applied as it changes, by the arrows or by typing, once that pauses
        box.valueChanged.connect(lambda _: self.ranging.start())

        return box

    def _level_slider(self, bounds: tuple[float, float, float], tip: str) -> QSlider:
        """A slider from `bounds[0]` to `bounds[1]`, at `bounds[2]` first."""
        low, high, start = bounds
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(round(low / LEVEL_STEP), round(high / LEVEL_STEP))
        slider.setValue(round(start / LEVEL_STEP))
        slider.setToolTip(tip)
        slider.valueChanged.connect(lambda _: self._show_image())

        return slider

    def _shortcuts(self) -> None:
        """
        The keys of no button: all but Esc and I only curate, and the arrows
        only step the odor and the time of the trace page (`_enable`).
        """
        self.curate_keys = []
        self.trace_keys = []

        for key, do in (
            ("Up", lambda: self.traces.step_odor(-1)),
            ("Down", lambda: self.traces.step_odor(1)),
            ("Left", lambda: self.traces.step_moment(-1)),
            ("Right", lambda: self.traces.step_moment(1)),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(do)
            self.trace_keys.append(shortcut)

        for key, do in (
            ("Esc", self._escape),
            ("I", self.image_button.showMenu),
            ("Delete", self.toggle_rejection),
            ("Backspace", self.toggle_rejection),
            ("[", lambda: self.nudge(-1)),
            ("]", lambda: self.nudge(1)),
            ("T", self.follow_threshold),
            ("B", self.use_basin.trigger),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(do)

            if key not in ("Esc", "I"):
                self.curate_keys.append(shortcut)

    # ----------------------------------------------------------------- #
    # Loading
    # ----------------------------------------------------------------- #

    def _loaded(self, result) -> None:
        if isinstance(result, tuple):
            kind, text = result
            self.canvas.message = self._problem(kind, text)
            self.canvas.update()
            return

        self.levels = result["levels"]
        self.found, self.curation = result["found"], result["curation"]
        self._show_image()

        edits = draft_edits(self.draft, self.found)
        submitted = result.get("submitted")

        if edits is not None:
            self.curation.edits = edits
            self._show_edits()
            self.say(
                "Picked up your draft from where you left it."
                + self._newer(edits, submitted)
            )
        elif submitted is not None:
            self.curation.edits = submitted[0]
            self._show_edits()
            self.say(
                f"Started from the ROIs submitted by {_submitted_by(submitted[1])}."
            )
        elif self.draft is not None:
            self.say(
                "Your draft was for other candidates, or an older version of "
                "this window: starting from the cells Cellpose keeps."
            )

        self.redraw()

    def _newer(self, edits: Edits, submitted: None | tuple[Edits, dict]) -> str:
        """
        A note when other ROIs were `submitted` on these candidates after the
        draft with `edits` was last kept (by someone else, say), else nothing.
        """
        if submitted is None or submitted[0] == edits:
            return ""

        try:
            kept = datetime.fromisoformat(str((self.draft or {})["saved_at"]))
            when = datetime.fromisoformat(str(submitted[1]["submitted_at"]))
        except (KeyError, ValueError):
            return ""

        if when <= kept:
            return ""

        return " Other ROIs were submitted since, by " f"{_submitted_by(submitted[1])}."

    def _problem(self, kind: str, text: str) -> str:
        if kind == "missing" and Path(text) == self.candidates:
            return (
                "No Cellpose candidates for this group yet. The cluster makes "
                "them after an approval; by hand: python -m odyn.cluster "
                f"<main folder> cellpose --group {self.group_id}"
            )

        if kind == "missing":
            return (
                "No mean image for this group yet. The cluster makes it after "
                "an approval; by hand: python -m odyn.cluster <main folder> "
                f"mean-images --group {self.group_id}"
            )

        return f"Could not read the candidates: {text}"

    def fit(self) -> None:
        """Show the whole image of the page shown."""
        tracing = self.pages.currentIndex() == TRACES_STEP
        (self.traces.canvas if tracing else self.canvas).fit()

    def _show_image(self) -> None:
        """The mean image, on both pages, at the gamma and brightness set."""
        look = (self.gamma.value() * LEVEL_STEP, self.brightness.value() * LEVEL_STEP)

        if self.levels is not None:
            self.canvas.set_image(gray8(self.levels, *look))

        self.traces.show_image(look)

    # ----------------------------------------------------------------- #
    # Changing
    # ----------------------------------------------------------------- #

    def remember(self) -> None:
        """Keep the edits as they are, for Undo (before each change)."""
        if self.curation is not None:
            self.undo_stack.append(self.curation.edits)
            self.redo_stack.clear()

    def changed(self) -> None:
        """
        After every change: let the selected cell go if the change took it
        away (an undo), redraw, and keep the draft soon.
        """
        if self.selected is not None and not self.curation.candidate(self.selected):
            self.selected = None

        self.redraw()
        self.saving.start()

    def click(self, row: int, column: int) -> None:
        """
        A click on a cell selects it, or lets it go if it was selected; a
        click on a cell excluded by Cellpose adds it, and a click elsewhere
        adds the candidate there or grows the cell of that basin to it, and
        where no basin is, grows a cell from the image.
        """
        curation = self.curation

        if curation is None:
            return

        basin = curation.cell_at(row, column)

        if basin is not None and not curation.cells[basin].dropped:
            self.select(None if basin == self.selected else basin)
            return

        basin = int(self.found.basins[row, column])
        cell = curation.cells.get(basin)
        grows = curation.from_image(basin) or (cell is not None and not cell.dropped)
        self.remember()
        made = curation.add(row, column)

        if made is None:
            self.undo_stack.pop()
            self.say("That point is in the basin of a cell, but not connected to it.")
            return

        cell = curation.cells.get(made)

        if not basin:
            self.say(
                "No Cellpose basin here: grew a cell from the image. Its size "
                "slider grows or shrinks it."
            )
        elif grows:
            self.say("Grew that cell until it reaches the point clicked.")
        elif cell is not None:
            self.say(
                "Added the candidate under the point clicked, at threshold "
                f"{cell.threshold:.2f}. Its size slider grows or shrinks it."
            )

        self.selected = made
        self.changed()

    def _escape(self) -> None:
        """
        Esc: put the shortcuts away, or else let the selected cell go (on
        the trace page, every ROI selected).
        """
        if self.help_action.isChecked():
            self.help_action.setChecked(False)
        elif self.pages.currentIndex() == TRACES_STEP:
            self.traces.clear_selection()
        else:
            self.select(None)

    def select(self, basin: None | int) -> None:
        self.selected = basin
        self.say("")
        self.redraw()

    def _threshold_moved(self, position: int) -> None:
        if not self.threshold.isSliderDown():
            self.remember()  # by the keyboard: a step each

        self._pending_threshold = threshold_at(position)
        self._show_threshold()
        self.thresholding.start()

    def _apply_threshold(self) -> None:
        if self.curation is None or self._pending_threshold is None:
            return

        self.curation.set_threshold(self._pending_threshold)
        self._pending_threshold = None
        self.changed()

    def _area_changed(self) -> None:
        if self.curation is None:
            return

        low, high = self.min_area.value(), self.max_area.value() or None
        edits = self.curation.edits

        if (low, high) != (edits.min_um2, edits.max_um2):
            self.remember()
            self.curation.set_area_range(low, high)
            self.changed()

    def _size_moved(self, position: int) -> None:
        if self.curation is None or self.selected is None:
            return

        if not self.size.isSliderDown():
            self.remember()

        total = len(self.curation.flood(self.selected)[0])
        self.curation.resize(self.selected, size_at(position, total))
        self.changed()

    def nudge(self, step: int) -> None:
        """One pixel more (or fewer) for the selected cell."""
        if self.curation is None or self.selected is None:
            return

        cell = self.curation.cells.get(self.selected)
        size = 0 if cell is None else len(cell.pixels)
        total = len(self.curation.flood(self.selected)[0])

        if not 1 <= size + step <= total:
            return

        self.remember()
        self.curation.resize(self.selected, size + step)
        self.changed()

    def _use_basin(self, on: bool) -> None:
        """The selected cell, from its Cellpose basin (on) or the image."""
        if self.curation is None or self.selected is None:
            return

        self.remember()

        if not self.curation.use_basin(self.selected, on):
            self.undo_stack.pop()
            self.say("Its seed is in another cell: nothing to grow from there.")
            self.redraw()  # the toggle back as it was
            return

        self.changed()

    def follow_threshold(self) -> None:
        if self.curation is None or self.selected is None:
            return

        if self.selected in self.curation.edits.sizes:
            self.remember()
            self.curation.follow_threshold(self.selected)
            self.changed()

    def toggle_rejection(self) -> None:
        if self.curation is None or self.selected not in self.curation.cells:
            return

        self.remember()

        if self.curation.cells[self.selected].rejected:
            self.curation.restore(self.selected)
        else:
            self.curation.reject(self.selected)

        self.changed()

    def undo(self) -> None:
        self._step_back(self.undo_stack, self.redo_stack)

    def redo(self) -> None:
        self._step_back(self.redo_stack, self.undo_stack)

    def _step_back(self, source: list[Edits], target: list[Edits]) -> None:
        if self.curation is None or not source:
            return

        target.append(self.curation.edits)
        self.curation.edits = source.pop()
        self._show_edits()
        self.changed()

    def _show_edits(self) -> None:
        """Put the controls of all cells where the edits have them."""
        edits = self.curation.edits

        with _quiet(self.threshold):
            self.threshold.setValue(threshold_position(edits.threshold))

        with _quiet(self.min_area), _quiet(self.max_area):
            self.min_area.setValue(edits.min_um2)
            self.max_area.setValue(edits.max_um2 or 0.0)

    def _outlines_toggled(self, on: bool) -> None:
        """The outlines on both pages (and the fills of the trace page)."""
        for canvas in (self.canvas, self.traces.canvas):
            canvas.outlines = on
            canvas.update()

    def say(self, text: str) -> None:
        self.line.setText(text)

    # ----------------------------------------------------------------- #
    # Showing
    # ----------------------------------------------------------------- #

    def redraw(self) -> None:
        """The outlines, the counts and the selected cell, as the edits are."""
        self._enable()

        if self.curation is None:
            return

        shapes, cross = [], None
        shown = {
            "rejected": self.show_rejected.isChecked(),
            "area": self.show_excluded.isChecked(),
            "cellpose": self.show_dropped.isChecked(),
        }

        for basin, cell in sorted(self.curation.cells.items()):
            reason = cell.excluded_by

            if basin == self.selected or (reason and not shown[reason]):
                continue

            kind = f"{DASHED[reason]}-dashed" if reason else cell.kind
            shapes.append((*self._outline(cell), kind))

        if self.selected is not None:
            cell = self.curation.cells.get(self.selected)

            if cell is None:
                cross = divmod(self.curation.seed(self.selected), self.curation.width)
            else:
                kind = "selected" if cell.kept else "selected-dashed"
                shapes.append((*self._outline(cell), kind))

        self.canvas.shapes, self.canvas.cross = shapes, cross
        self.canvas.update()
        self._show_threshold()
        self._show_counts()
        self._show_selected()
        self._place_card()

    def _outline(self, cell) -> tuple[QPainterPath, QRectF]:
        """
        The outline of `cell`, made again only when its pixels changed (they
        can change at the same size: a Cellpose cell going around a drawn
        one, or a cell drawn again in place of its Cellpose cell).
        """
        key = (len(cell.pixels), hash(cell.pixels.tobytes()))
        kept = self._outlines.get(cell.basin)

        if kept is None or kept[0] != key:
            kept = (key, *outline(cell.pixels, self.curation.width))
            self._outlines[cell.basin] = kept

        return kept[1], kept[2]

    def _show_threshold(self) -> None:
        threshold = threshold_at(self.threshold.value())
        default = " (default)" if threshold == THRESHOLD else ""
        self.threshold_line.setText(f"{threshold:.2f}{default}")

    def _show_counts(self) -> None:
        self.counts.setText(counts_text(self.curation.cells.values()))

    def _show_selected(self) -> None:
        basin = self.selected

        if basin is None:
            return

        cell = self.curation.cells.get(basin)
        size = 0 if cell is None else len(cell.pixels)
        total = len(self.curation.flood(basin)[0])

        if not self.size.isSliderDown():  # it would fight the pointer
            with _quiet(self.size):
                self.size.setValue(size_position(size, total))

        area = size * self.curation.um2_per_px
        self.size_line.setText(f"{size} px, {area:.1f} µm²")
        if cell is not None and cell.rejected:
            self.reject.setText("Restore")
        elif basin > self.curation.basin_count:  # drawn: gone once taken out
            self.reject.setText("Delete")
        else:
            self.reject.setText("Reject")

        grown = self.curation.from_image(basin)

        with _quiet(self.use_basin):
            self.use_basin.setChecked(not grown)

        if grown:
            self.cell_line.setText(f"Cell {basin}, from the image")
        elif cell is None:
            threshold = self.curation.edits.threshold
            self.cell_line.setText(f"Cell {basin}, threshold {threshold:.2f}")
        else:
            self.cell_line.setText(f"Cell {basin}, threshold {cell.threshold:.2f}")

        if cell is None:  # the cross shows where it grows from
            left = "left" if grown else "at this threshold"
            self.cell_state.setText(f"no pixels {left}")
        else:
            self.cell_state.setText(cell_state(cell))

    def _selected_box(self) -> None | QRectF:
        """Where the selected cell is on the canvas: its box, or its seed."""
        if self.curation is None or self.selected is None:
            return None

        cell = self.curation.cells.get(self.selected)

        if cell is not None:
            box = self._outline(cell)[1]
            corner = self.canvas.canvas_point(box.top(), box.left())
            far = self.canvas.canvas_point(box.bottom(), box.right())

            return QRectF(corner, far)

        row, column = divmod(self.curation.seed(self.selected), self.curation.width)
        at = self.canvas.canvas_point(row + 0.5, column + 0.5)

        return QRectF(at, at)

    def _place_card(self) -> None:
        """
        Show the card of the selected cell in the bottom right corner of the
        view, or else in the first other corner that leaves the cell in view
        (bottom left, top right, top left), or else in the corner farthest
        from it.
        """
        cell = self._selected_box()

        if cell is None:
            self.card.hide()
            return

        if self.size.isSliderDown():
            return  # not from under the pointer: once the slider is let go

        if not self._card_sized:
            self._size_card()

        self.card.adjustSize()
        width, height = self.card.width(), self.card.height()
        right = self.canvas.width() - width - CARD_MARGIN_PX
        bottom = self.canvas.height() - height - CARD_MARGIN_PX
        corners = [
            QRectF(x, y, width, height)
            for x, y in (
                (right, bottom),
                (CARD_MARGIN_PX, bottom),
                (right, CARD_MARGIN_PX),
                (CARD_MARGIN_PX, CARD_MARGIN_PX),
            )
        ]
        room = CARD_MARGIN_PX
        around = cell.adjusted(-room, -room, room, room)
        clear = [corner for corner in corners if not corner.intersects(around)]

        if clear:
            place = clear[0]
        else:
            place = max(
                corners,
                key=lambda corner: (corner.center() - cell.center()).manhattanLength(),
            )

        self.card.move(place.topLeft().toPoint())
        self.card.show()

    def _size_card(self) -> None:
        """
        Make the card as wide as its buttons need, in the font and style of
        this system, once shown (Restore being the widest of Reject,
        Restore, and Delete): one row of them, never cut, and the card never
        changes width.
        """
        text = self.reject.text()
        self.reject.setText("Restore")
        self.card.ensurePolished()
        margins = self.card.layout().contentsMargins()
        width = self.card_tools.sizeHint().width() + margins.left() + margins.right()
        self.reject.setText(text)
        self.card.setFixedWidth(max(CARD_WIDTH_PX, width + 2))  # and its border
        self._card_sized = True

    def _show_help(self, on: bool) -> None:
        """The shortcuts card of the page shown (`trace_help` or `help`)."""
        tracing = self.pages.currentIndex() == TRACES_STEP
        self.help.setVisible(on and not tracing)
        self.trace_help.setVisible(on and tracing)
        self._place_help()

    def _place_help(self) -> None:
        """The shortcuts card, in the middle of its image or page."""
        for card in (self.help, self.trace_help):
            if card.isVisible():
                canvas = card.parentWidget()
                card.adjustSize()
                x = (canvas.width() - card.width()) // 2
                y = (canvas.height() - card.height()) // 2
                card.move(max(x, 0), max(y, 0))
                card.raise_()

    def show_step(self, step: int) -> None:
        """
        Show `step`: the curation, or the traces, read from the newest file
        of the group (again when there is a newer one).
        """
        if step == TRACES_STEP and self.main_folder is None:
            step = CURATE_STEP

        self.help_action.setChecked(False)
        self.pages.setCurrentIndex(step)
        self.steps.actions()[step].setChecked(True)

        if step == TRACES_STEP:
            path = newest_roi_traces(self.main_folder, self.project, self.group_id)

            if path is None:
                self.traces.missing(self.group_id)
            else:
                self.traces.load(path, self.main_folder, self.mean)

        self._enable()

    def _enable(self) -> None:
        """
        The tools of the page shown, each as what it shows allows; those of
        the other page hidden.
        """
        curating = self.pages.currentIndex() == CURATE_STEP
        tracing = not curating and self.traces.traces is not None

        for action in self.curate_tools:
            action.setVisible(curating)

        for action in self.trace_tools:
            action.setVisible(not curating)

        self.submit_action.setVisible(curating and self.submit is not None)
        checking = self.check_traces is not None
        self.check_action.setVisible(not curating and checking)
        self.check_action.setEnabled(tracing and checking)
        self.select_action.setEnabled(tracing)
        self.clear_action.setEnabled(tracing and bool(self.traces.selected))
        self.average_action.setEnabled(tracing and self.traces.moment is not None)
        self.fit_shown_action.setEnabled(tracing)
        self.fit_all_action.setEnabled(tracing)
        self.fit_colors_action.setEnabled(tracing)
        self.mean_action.setEnabled(tracing)

        for shortcut in self.curate_keys:
            shortcut.setEnabled(curating)

        for shortcut in self.trace_keys:
            shortcut.setEnabled(tracing)

        ready = curating and self.curation is not None
        picked = ready and self.selected is not None
        has_cell = picked and self.selected in self.curation.cells

        for control in (self.threshold, self.min_area, self.max_area):
            control.setEnabled(ready)

        for control in (self.brightness, self.gamma):
            control.setEnabled(ready or tracing)

        own = picked and self.selected in self.curation.edits.sizes
        grown = picked and self.curation.from_image(self.selected)
        self.size.setEnabled(picked)
        self.reject.setEnabled(has_cell)
        self.follow.setEnabled(own and not grown)
        self.use_basin.setEnabled(picked and self.selected <= self.curation.basin_count)
        self.undo_action.setEnabled(bool(self.undo_stack))
        self.redo_action.setEnabled(bool(self.redo_stack))
        kept = ready and any(cell.kept for cell in self.curation.cells.values())
        self.submit_action.setEnabled(self.submit is not None and kept)

    # ----------------------------------------------------------------- #
    # The draft, and submitting
    # ----------------------------------------------------------------- #

    def _settle(self) -> None:
        """Apply a threshold drag or an area range still waiting to apply."""
        if self.thresholding.isActive():
            self.thresholding.stop()
            self._apply_threshold()

        if self.ranging.isActive():
            self.ranging.stop()
            self._area_changed()

    def _submit(self) -> None:
        """
        Hand the ROIs as they stand, and their counts, to `submit` (the draft
        kept first).
        """
        if self.submit is None or self.curation is None:
            return

        self._settle()
        self.save_draft()
        self.submit(self.curation.curated(), count_lines(self.curation.cells.values()))

    def _check_traces(self) -> None:
        """Hand the traces file shown, once read, to `check_traces`."""
        if self.check_traces is not None and self.traces.traces is not None:
            self.check_traces(self.traces.path)

    def save_draft(self) -> None:
        """Hand `keep` the edits, if changed since it got them last."""
        self.saving.stop()

        if self.keep is None or self.curation is None:
            return

        if not (self.undo_stack or self.draft is not None):
            return  # nothing done: no draft

        content = {
            "candidates": fingerprint(self.found),
            "edits": self.curation.edits.as_json(),
        }

        if content != self.kept:
            self.kept = content
            self.keep(content)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self._settle()
        self.save_draft()
        self.loader.wait()
        self.traces.wait()
        self.closed.emit()
        super().closeEvent(event)
