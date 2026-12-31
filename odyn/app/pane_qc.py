"""
The QC page: what is waiting on the person using the app.

Five lists, a tab each, with how many rows each has in its name. The drafts
this user submitted that the cluster has not added yet
(`submissions.queued`), with how far their copy got or why they failed, and
what can be done about each: add it now, submit it again, or take it back to
edit. The recordings (experiments, z-stacks) the cluster added for
this user, with what processing their sync file found, and a way to process an
experiment's again. The required annotations still empty on them. Their
experiments' motion corrections, one row per experiment: its status (the
step it is at, from its jobs and checks: see `qc_rows.my_experiments`), a way to
download its test files to this computer and to open its folder and its window
from there. And the segmentation of each experiment approved
(`qc_rows.segmentation_rows`): its Cellpose candidates, its ROIs and their
traces, with Curate ROIs to open the window its ROIs are curated in.

The rows, and what the buttons do, are those of the `qc_board`.

Hide done, on by default, keeps the approved experiments out of the motion
correction tab, and those with their traces checked out of the segmentation
one. The page opens on the first tab with rows; once a tab is picked,
reloads keep it until the user changes.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..groups import FULL_FOLDER
from ..qc import COLUMNS
from ..steps import MCOR, OVER, SEGMENTATION
from . import cache
from .context import Context
from .models import FrameModel, frame_table, keep_selection
from .qc_board import QcBoard
from .qc_rows import (
    EXPERIMENT_COLUMNS,
    QUEUE_COLUMNS,
    SEGMENTATION_COLUMNS,
    TO_DOWNLOAD,
)
from .style import text_style

# The recordings added, with the groups of each experiment (`group_column`),
# to find them from a notebook or the cluster
ADDED_COLUMNS = [*COLUMNS[: COLUMNS.index("path") + 1], "group"]
ADDED_COLUMNS += [name for name in COLUMNS if name not in ADDED_COLUMNS]

# How often the page looks for a newer view while on screen
POLL_MS = 30_000


def group_column(added: pd.DataFrame, experiments: pd.DataFrame) -> list:
    """
    The groups of each recording of `added` (from `my_recordings`), by the
    paths of each group of `experiments` (from `my_experiments`, which has
    the groups with a job): the id, the ids of several ("3, 12"), or
    blank (a z-stack, or an experiment with no job yet).
    """
    groups: dict[str, list[int]] = {}

    for path, group_id in zip(experiments["path"], experiments["group_id"]):
        for one in str(path).split(", "):
            groups.setdefault(one, []).append(int(group_id))

    found = []

    for kind, path in zip(added["kind"], added["path"]):
        ids = sorted(set(groups.get(str(path), []))) if kind == "experiment" else []
        found.append(ids[0] if len(ids) == 1 else ", ".join(map(str, ids)))

    return found


class QcPane(QWidget):
    """
    What is waiting on the current user, or on every user with "Show all
    users" (to take over someone's QC; what is done is recorded as done by
    the current user).
    """

    def __init__(self, context: Context, board: QcBoard, parent=None):
        super().__init__(parent)
        self.context, self.board = context, board
        # The rows of the board that are of the user, or of everyone
        self.queue, self.mine = board.queue, board.recordings
        self.mine_ids: list[int] = []  # each row's experiment or z-stack id
        self.experiments, self.segmentation = board.experiments, board.segmentation
        # The rows in the tables: those not hidden (Hide done), in the order
        # each table has them before it sorts
        self.experiments_shown = self.experiments
        self.segmentation_shown = self.segmentation
        self.everyone_shown = False  # whose each row is, a column
        self.tab_names: list[str] = []
        self.tab_picked = False  # by the user, since the user last changed

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.who = QLabel("")
        reload = QPushButton("Reload")
        reload.clicked.connect(lambda: self.reload())
        # Every tab, every user's: to take over someone's QC
        self.everyone = QCheckBox("Show all users")
        self.everyone.setStatusTip(
            "Show every user's recordings, annotations and experiments in each tab"
        )
        self.everyone.toggled.connect(lambda _: self._fill())
        top.addWidget(self.who, stretch=1)
        top.addWidget(self.everyone)
        top.addWidget(reload)
        layout.addLayout(top)
        self.cluster = QLabel("")
        layout.addWidget(self.cluster)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBarClicked.connect(self._tab_clicked)
        layout.addWidget(self.tabs)

        self.add_now = QPushButton("Add now")
        self.add_now.setStatusTip(
            "Add it at the cluster's next run, without waiting for its TIFFs"
        )
        self.add_now.clicked.connect(self._add_now)
        self.submit_again = QPushButton("Submit again")
        self.submit_again.setStatusTip(
            "Look at it again, once what stopped it is fixed"
        )
        self.submit_again.clicked.connect(self._submit_again)
        self.edit_draft = QPushButton("Edit draft")
        self.edit_draft.setStatusTip("Take it back from the cluster to edit it here")
        self.edit_draft.clicked.connect(self._edit_draft)
        self.queue_view = self._table(
            "Waiting",
            "Submitted, waiting for the cluster to add them",
            [self.add_now, self.submit_again, self.edit_draft],
        )

        self.rerun_sync = QPushButton("Rerun sync")
        self.rerun_sync.setStatusTip(
            "Process the experiment's sync file again at the cluster's next run"
        )
        self.rerun_sync.clicked.connect(self._rerun_sync)
        self.recordings_view = self._table(
            "Added", "Added to the database by the cluster", [self.rerun_sync]
        )
        self.missing_view = self._table(
            "Annotations", "Required annotations that were not filled"
        )

        self.download = QPushButton("Download")
        self.download.setStatusTip(
            "Copy the selected experiments' test files to this computer"
        )
        self.download.clicked.connect(lambda: self._download(self._picked()))
        self.download_all = QPushButton("Download all")
        self.download_all.setStatusTip(
            "Copy the test files of every experiment listed not on this computer"
        )
        self.download_all.clicked.connect(lambda: self._download(self._not_here()))
        self.delete_local = QPushButton("Delete local copy")
        self.delete_local.setStatusTip(
            "Delete the selected experiments' files from this computer "
            "(not the server's)"
        )
        self.delete_local.clicked.connect(self._delete_local)
        self.show_folder = QPushButton("Show folder")
        self.show_folder.clicked.connect(self._show_folder)
        self.check = QPushButton("Check")
        self.check.clicked.connect(self._check)
        self.run_again = QPushButton("Run again")
        self.run_again.clicked.connect(self._run_again)
        self.hide_approved = self._hide_box("Hide approved (ROIs in the next tab)")
        self.tests_view = self._table(
            "Motion correction",
            "Motion correction progress",
            [
                self.download,
                self.download_all,
                self.delete_local,
                self.show_folder,
                self.run_again,
                self.check,
            ],
            left=self.hide_approved,
        )
        self.tests_view.setSelectionMode(QTableView.SelectionMode.ExtendedSelection)

        self.curate = QPushButton("Curate ROIs")
        self.curate.setStatusTip("Curate ROIs from Cellpose candidates")
        self.curate.clicked.connect(self._curate)
        self.hide_traced = self._hide_box("Hide the experiments with traces checked")
        self.segmentation_view = self._table(
            "Segmentation",
            "ROI curation progress",
            [self.curate],
            left=self.hide_traced,
        )
        self.segmentation_view.doubleClicked.connect(self._curate)

        # How far a download is, under the table, while there is one
        self.download_bar = QProgressBar()
        self.download_bar.setRange(0, 1000)
        self.download_bar.setTextVisible(False)
        self.download_text = QLabel("")
        self.cancel_download = QPushButton("Cancel")
        self.cancel_download.setStatusTip("Stop the download (what was copied stays)")
        self.cancel_download.clicked.connect(self._cancel_download)
        board.downloading.connect(self._downloading)
        board.downloaded.connect(lambda: self._show_download(False))
        progress = QHBoxLayout()
        progress.addWidget(self.download_text, stretch=1)
        progress.addWidget(self.download_bar, stretch=1)
        progress.addWidget(self.cancel_download)
        self.tests_view.parentWidget().layout().insertLayout(1, progress)
        self._show_download(False)
        self.tests_view.doubleClicked.connect(self._check)

        for view in (
            self.queue_view,
            self.recordings_view,
            self.tests_view,
            self.segmentation_view,
        ):
            view.selectionModel().selectionChanged.connect(self._enable)

        board.loaded.connect(self._fill)
        board.building.connect(self.cluster.setText)
        context.follow_changes(self, self.reload)
        context.user_changed.connect(self._user_changed)
        self._enable()

        # Looks for a newer view while on screen (one round trip each time)
        self.poll = QTimer(self)
        self.poll.setInterval(POLL_MS)
        self.poll.timeout.connect(lambda: self.isVisible() and self.reload())
        self.poll.start()
        self.reload()

    def _hide_box(self, tip: str) -> QCheckBox:
        """A Hide done box, on, that shows the rows again as it is toggled."""
        box = QCheckBox("Hide done")
        box.setChecked(True)
        box.setStatusTip(tip)
        box.toggled.connect(lambda _: self._show_rows())

        return box

    def _table(
        self,
        name: str,
        tip: str,
        buttons: list[QPushButton] = (),
        left: None | QWidget = None,
    ) -> QTableView:
        """
        A tab named `name` with a table and `buttons` under it (and `left`,
        at their left).
        """
        box = QWidget()
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(0, 0, 0, 0)
        view = frame_table(framed=True)
        keep_selection(view)
        box_layout.addWidget(view)

        if buttons:
            row = QHBoxLayout()

            if left is not None:
                row.addWidget(left)

            row.addStretch(1)

            for button in buttons:
                row.addWidget(button)

            box_layout.addLayout(row)

        index = self.tabs.addTab(box, name)
        self.tabs.setTabToolTip(index, tip)
        self.tab_names.append(name)

        return view

    def reload(self) -> None:
        """Show the QC view again, as it is now."""
        if not self.context.user:
            self.who.setText("Pick a user to start")

        self.board.reload()

    def _fill(self) -> None:
        """Put the rows of the board in the tables."""
        board, user = self.board, self.context.user
        everyone = self.everyone.isChecked()

        def whose(frame: pd.DataFrame) -> pd.DataFrame:
            return frame if everyone else frame[frame["user"] == user]

        def shown(frame, columns):
            """`columns`, and whose each row is when showing all users."""
            columns = list(columns)

            if everyone:
                columns.insert(1, "user")

            return frame[columns]

        if everyone:
            self.who.setText("To-do list of all users")
        elif user:
            names = (board.summary or {}).get("users", {})
            self.who.setText(f"To-do list for {names.get(user) or user}")

        text, kind = board.cluster
        self.cluster.setText(text)
        self.cluster.setStyleSheet(text_style(kind))

        added, missing = whose(board.recordings), whose(board.missing)
        self.queue = whose(board.queue).reset_index(drop=True)
        self.experiments = whose(board.experiments).reset_index(drop=True)
        self.segmentation = whose(board.segmentation).reset_index(drop=True)
        self.mine = added.reset_index(drop=True)
        self.mine["group"] = group_column(self.mine, self.experiments)
        self.mine_ids = [int(row_id) for _, row_id in added.index]
        self._model(self.queue_view).set_frame(
            shown(self.queue, QUEUE_COLUMNS), self.queue["path"]
        )
        self._model(self.recordings_view).set_frame(
            shown(self.mine, ADDED_COLUMNS), added.index
        )
        self._model(self.missing_view).set_frame(
            shown(missing, [c for c in missing.columns if c != "user"]),
            zip(missing["target_type"], missing["target_id"], missing["key"]),
        )
        self.everyone_shown = everyone
        self._show_rows()

    def _show_rows(self) -> None:
        """
        The experiments and their segmentation in their tables, the done ones
        left out if Hide done says so; then the tab counts.
        """
        experiments, segmentation = self.experiments, self.segmentation

        if self.hide_approved.isChecked():
            experiments = experiments[experiments["status"] != OVER[MCOR]]

        if self.hide_traced.isChecked():
            segmentation = segmentation[segmentation["status"] != OVER[SEGMENTATION]]

        self.experiments_shown = experiments.reset_index(drop=True)
        self.segmentation_shown = segmentation.reset_index(drop=True)

        for view, frame, columns in (
            (self.tests_view, self.experiments_shown, EXPERIMENT_COLUMNS),
            (self.segmentation_view, self.segmentation_shown, SEGMENTATION_COLUMNS),
        ):
            columns = list(columns)

            if self.everyone_shown:  # whose each is
                columns.insert(columns.index("path") + 1, "user")

            self._model(view).set_frame(frame[columns], frame["group_id"])

        self._count_tabs()
        self._enable()

    def _count_tabs(self) -> None:
        """Each tab's name with its row count; the first with rows shown."""
        views = (
            self.queue_view,
            self.recordings_view,
            self.missing_view,
            self.tests_view,
            self.segmentation_view,
        )
        counts = [self._model(view).rowCount() for view in views]

        for index, (name, count) in enumerate(zip(self.tab_names, counts)):
            self.tabs.setTabText(index, f"{name} ({count})" if count else name)

        if not self.tab_picked:
            self.tabs.setCurrentIndex(
                next((i for i, count in enumerate(counts) if count), 0)
            )

    def _tab_clicked(self, index: int) -> None:
        if index >= 0:
            self.tab_picked = True

    def _user_changed(self, *_) -> None:
        """
        Another user: the tables empty at once and fill with theirs, so
        nothing of the user before can be acted on in between.
        """
        self.tab_picked = False
        self._clear()
        self.reload()

    def _clear(self) -> None:
        """Every table empty, until a reload fills them."""
        self.queue = self.queue.iloc[0:0]
        self.mine = self.mine.iloc[0:0]
        self.mine_ids = []
        self.experiments = self.experiments.iloc[0:0]
        self.segmentation = self.segmentation.iloc[0:0]
        self.experiments_shown = self.experiments
        self.segmentation_shown = self.segmentation

        for view in (
            self.queue_view,
            self.recordings_view,
            self.missing_view,
            self.tests_view,
            self.segmentation_view,
        ):
            self._model(view).set_frame(pd.DataFrame())

        if self.context.user:
            self.who.setText(f"Loading the to-do list of {self.context.user}")

        self._count_tabs()
        self._enable()

    # ----------------------------------------------------------------------- #
    # Actions
    # ----------------------------------------------------------------------- #

    def _selected(self, view: QTableView, frame: pd.DataFrame) -> None | pd.Series:
        rows = view.selectionModel().selectedRows()

        if not rows or rows[0].row() >= len(frame):
            return None

        # The view may be sorted: its row is not the frame's
        return frame.iloc[self._model(view).source_row(rows[0].row())]

    def _enable(self, *_) -> None:
        queued_row = self._selected(self.queue_view, self.queue)
        state = None if queued_row is None else queued_row["state"]
        self.add_now.setEnabled(state is not None)
        self.submit_again.setEnabled(state == "failed")
        self.edit_draft.setEnabled(state is not None)

        added = self._selected(self.recordings_view, self.mine)
        self.rerun_sync.setEnabled(added is not None and added["kind"] == "experiment")

        picked = self._picked()
        busy = self.board.downloads is not None
        here = [row["local copy"] not in (cache.NOT_HERE, "") for _, row in picked]
        self.download.setEnabled(
            not busy and any(row["local copy"] in TO_DOWNLOAD for _, row in picked)
        )
        self.delete_local.setEnabled(not busy and any(here))

        waiting = self._not_here()
        size = sum(int(row["bytes"]) for _, row in waiting)
        plural = "experiment" if len(waiting) == 1 else "experiments"
        self.download_all.setEnabled(not busy and bool(waiting))
        self.download_all.setText(
            f"Download all ({len(waiting)} {plural}, {cache.human_size(size)})"
            if waiting
            else "Download all"
        )

        # Opened from this computer only, so a slow share is never played from
        one = len(picked) == 1 and here[0]
        tip = "" if one else " (download it first)"
        self.show_folder.setEnabled(one)
        self.show_folder.setStatusTip("Open the experiment's test folder" + tip)
        # Something to check: a finished test run, or the raw video of `full/`
        ready = one and (
            bool(len(picked[0][1]["finished"]))
            or str(Path(picked[0][1]["folder"]) / FULL_FOLDER)
            in picked[0][1]["folders"]
        )
        stopped = len(picked) == 1 and bool(picked[0][1]["stopped"])
        self.run_again.setEnabled(stopped)
        self.run_again.setStatusTip(
            "Run the stopped jobs again at the cluster's next run"
            if stopped
            else "Run stopped jobs again (none stopped)"
        )
        self.check.setEnabled(ready)
        self.check.setStatusTip(
            "Open the raw check, tests and final check"
            + (tip or ("" if ready else " (once Prepare finished)"))
        )
        row = self._selected(self.segmentation_view, self.segmentation_shown)
        self.curate.setEnabled(row is not None and bool(row["curatable"]))

    def _show_folder(self) -> None:
        [(_, row)] = self._picked()
        self.board.show_folder(int(row["group_id"]))

    def _check(self, *_) -> None:
        """Open the window of the selected experiment, from its local copy."""
        if self.check.isEnabled():
            [(_, row)] = self._picked()
            self.board.open_checks(int(row["group_id"]))

    def _curate(self, *_) -> None:
        """Open the ROI curation window of the experiment selected."""
        if self.curate.isEnabled():
            row = self._selected(self.segmentation_view, self.segmentation_shown)
            self.board.curate(int(row["group_id"]))

    def _run_again(self) -> None:
        [(_, row)] = self._picked()
        self.board.run_again(int(row["group_id"]))

    def _picked(self) -> list[tuple[str, pd.Series]]:
        """The experiments selected (what to call each, and its row), in order."""
        model = self._model(self.tests_view)
        rows = sorted(i.row() for i in self.tests_view.selectionModel().selectedRows())
        shown = self.experiments_shown

        return [
            (str(row["path"]), row)
            for row in (shown.iloc[model.source_row(r)] for r in rows if r < len(shown))
        ]

    def _not_here(self) -> list[tuple[str, pd.Series]]:
        """
        The experiments shown with files not downloaded (or changed since).
        """
        return [
            (str(row["path"]), row)
            for _, row in self.experiments_shown.iterrows()
            if row["local copy"] in TO_DOWNLOAD
        ]

    def _download(self, picked: list[tuple[str, pd.Series]]) -> None:
        self.board.download([int(row["group_id"]) for _, row in picked])

    def _downloading(self, done: int, text: str) -> None:
        """How far a download is, of 1000 and in words."""
        self.download_bar.setValue(done)
        self.download_text.setText(text)
        self._show_download(True)

    def _show_download(self, shown: bool) -> None:
        for widget in (self.download_bar, self.download_text, self.cancel_download):
            widget.setVisible(shown)

        self._enable()

    def _cancel_download(self) -> None:
        self.board.cancel_download()
        self.download_text.setText("Stopping the download...")

    def _delete_local(self) -> None:
        self.board.delete_local([int(row["group_id"]) for _, row in self._picked()])

    def _add_now(self) -> None:
        self.board.add_now(self._selected(self.queue_view, self.queue))

    def _submit_again(self) -> None:
        self.board.submit_again(self._selected(self.queue_view, self.queue))

    def _edit_draft(self) -> None:
        self.board.edit_draft(self._selected(self.queue_view, self.queue))

    def _rerun_sync(self) -> None:
        row = self._selected(self.recordings_view, self.mine)
        self.board.rerun_sync(self.mine_ids[int(row.name)], row["path"])

    @staticmethod
    def _model(view: QTableView) -> FrameModel:
        model = view.model()
        assert isinstance(model, FrameModel)

        return model
