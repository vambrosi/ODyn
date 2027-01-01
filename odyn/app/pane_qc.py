"""
The QC page: what is waiting on each experiment, by the step of the pipeline it
is at. Then what the cluster is at, and what is done.

It is the Experiments page with other rows, those of `qc_rows.to_do`: an
experiment has one for each step it is at, and a session submitted has one until
the cluster adds it. Each has the card of its experiment, with the progress
first, and what can be done now at each step (`QcBoard.offers`).

The page starts with what the user added, if anything, through a filter. Without
it, there is what everyone did, to take over the QC of someone else: what is
done is recorded as done by the user.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QLabel

from ..browse import Pipeline, annotation
from ..steps import STEPS
from .context import Context
from .grouped import Heading, Row
from .models import blank
from .pane_experiments import (
    ADDED_BY,
    FIRST_COLUMNS,
    OVERVIEWS,
    Cells,
    ExperimentsPane,
)
from .qc_board import QcBoard
from .qc_rows import DRAFT_STEPS, FILL_IN, FINISHED, HEADINGS, ON_CLUSTER
from .style import text_style

BY_STEP, TO_DO = "Step", "To do"

# The columns only this page has, by what each shows of a `ToDo`
SAID = {"What is waiting": "what", "Since": "since", "Files here": "files"}

# How often the page looks for a newer view while on screen
POLL_MS = 30_000


class QcPane(ExperimentsPane):
    """
    The list of the `board`, with a row for each path and step.
    `recording_wanted` fires with a recording to show on the Experiments page,
    by kind and id, and whether among those of its day.
    """

    recording_wanted = Signal(tuple, bool)

    groupings = (BY_STEP, *ExperimentsPane.groupings)
    overviews = {TO_DO: (BY_STEP, *SAID, ADDED_BY), **OVERVIEWS}
    progress_first = True

    def __init__(self, context: Context, board: QcBoard, parent=None):
        super().__init__(context, board, parent)
        self.whose: None | str = None  # the user the filter was set for
        self.own_cells = {BY_STEP: lambda row: HEADINGS[row["to do"].under]}
        self.own_cells |= {
            title: lambda row, name=name: getattr(row["to do"], name)
            for title, name in SAID.items()
        }
        self.warning = QLabel()  # about the cluster, or a view built here
        self.warning.setWordWrap(True)
        self.warning.hide()
        self.under.addWidget(self.warning)
        self.table.folded.add(HEADINGS[FINISHED])
        self.table.opened.connect(self._open)
        board.building.connect(lambda text: self._warn(text, "computed"))

        # Looks for a newer view while on screen (one round trip each time)
        self.poll = QTimer(self)
        self.poll.setInterval(POLL_MS)
        self.poll.timeout.connect(lambda: self.isVisible() and board.reload())
        self.poll.start()
        board.reload()

    def _warn(self, text: str, kind: str = "warning") -> None:
        self.warning.setText(text)
        self.warning.setStyleSheet(text_style(kind))
        self.warning.setVisible(bool(text))

    def show_view(self, progress: dict[str, Pipeline], summary: dict) -> None:
        """Show the list again, and with another user, theirs first."""
        text, kind = self.board.cluster
        self._warn(text if kind == "warning" else "")
        super().show_view(progress, summary)
        user = self.context.user

        if user != self.whose:
            self.whose = user
            name = summary.get("users", {}).get(user, user)
            own = any(one["by"] == name for one in self.added.values())
            self.filters.pick(ADDED_BY, [name] if own else [])

    def refresh(self) -> None:
        """With no view from the cluster, it is worked out here."""
        self.reload()
        self.board.reload()

    def _loaded(self, loaded) -> None:
        if not self.rows:  # wide enough for more than what was known
            self.table.widths.clear()

        super()._loaded(loaded)

    def _list(self) -> None:
        """
        Set the rows: for each thing on the list, that of its recording, or what
        is known without the database. The row on the card may be at another
        step by now.
        """
        recorded = {row["path"]: row for row in self.rows.values()}
        self.listed = {}

        for one in self.board.to_do:
            first, *others = one.path.split(", ")
            row = recorded.get(first, one.known)

            if one.step == FILL_IN and first in recorded:  # some are by now
                one = one._replace(what=", ".join(self._empty(row)))

            if row and (one.what or one.step == FINISHED):
                names = [row["name"], *(path.rsplit("/", 1)[-1] for path in others)]
                own = {"path": one.path, "name": ", ".join(names), "to do": one}
                self.listed[one.path, one.step] = self._of_group(row, one.path) | own

        if self.at is not None and self.at not in self.listed:
            left = (key for key in self.listed if key[0] == self.at[0])
            self.at = self.table.selected = next(left, None)

            if self.at is None and not self.card.typing():
                self.card.show_only("Pick a row in the table")

    def _empty(self, row: dict) -> list[str]:
        """The required fields with nothing in them."""
        kind = row["kind"]

        return [
            field.label
            for field in self.fields[kind]
            if field.required and blank(annotation(row, kind, field.key))
        ]

    def _columns(self) -> dict:
        """Blank for what only the database says of a row, until it is read."""
        known = {*FIRST_COLUMNS, *self.own_cells, ADDED_BY, "QC", "Sync file"}

        def read(cell):
            return lambda row: (
                cell(row) if (row["kind"], row["id"]) in self.rows else None
            )

        return {
            name: (title, cell if name in known else read(cell))
            for name, (title, cell) in super()._columns().items()
        }

    def _cells(self) -> Cells:
        """Who added each only if it may not be the same for all."""
        cells = super()._cells()

        if len(self.filters.picked.get(ADDED_BY, ())) == 1:
            cells.pop(ADDED_BY, None)

        return cells

    def _words(self, row: dict) -> str:
        """With what the list says of it."""
        one = row["to do"]

        return f"{super()._words(row)} {HEADINGS[one.under]} {one.what}".lower()

    def _searched(self) -> dict[Any, dict]:
        """By step as they are on the list, else the newest first."""
        found = super()._searched()

        if self.grouping.currentText() == BY_STEP:
            return found

        days = sorted(found, key=lambda key: str(found[key]["day"]), reverse=True)

        return {key: found[key] for key in days}

    def _heading(self, row: dict) -> Any:
        by_step = self.grouping.currentText() == BY_STEP

        return row["to do"].under if by_step else super()._heading(row)

    def _titled(self, name: Any, rows: list[Row]) -> None | Heading:
        """
        A step has its part, and a way to download all that is under it. What
        the cluster is at has when it last ran.
        """
        count = str(len(rows))

        if self.grouping.currentText() != BY_STEP:
            heading = super()._titled(name, rows)

            return heading and heading._replace(count=count)

        about = {step.name: step.part for step in STEPS}
        text, kind = self.board.cluster

        if kind != "warning":  # else it is above the list
            about[ON_CLUSTER] = text.removeprefix("The cluster ")

        paths = [row.key[0] for row in rows if name in DRAFT_STEPS]
        offer = self.board.download_of(paths)

        return Heading(HEADINGS[name], about.get(name, ""), count, offer)

    def _summed(self, found: dict[Any, dict], some: bool) -> str:
        """What is left to do, in words."""
        under = Counter(row["to do"].under for row in found.values())
        running, done = under[ON_CLUSTER], under[FINISHED]

        return f"{len(found) - running - done} to do, {running} on the cluster"

    def _open(self, key: tuple[str, str]) -> None:
        """Open the window that a step is done in, or else the last there is."""
        path, step = key
        offers = self.board.offers(path)
        found = [one for some in offers.values() for one in some] + offers[step]
        windows = [one for one in found if one.icon == "window"]

        if windows:
            windows[-1].do()
        elif any(one.icon == "download" for one in found):
            self.context.status.emit("Download it first")
        else:
            self.context.status.emit("Nothing to open yet")

    def _follow(self, target: str) -> None:
        """Another recording is on the page with all of them."""
        kind, _, row_id = target.partition(":")

        if row_id:
            self.recording_wanted.emit((kind, int(row_id)), False)
        elif target == "day":
            self.recording_wanted.emit(self.card.key, True)
        else:
            super()._follow(target)
