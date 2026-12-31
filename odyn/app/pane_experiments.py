"""
The Experiments page: every experiment and z-stack, under its mouse or its day,
with a search, and the one selected on a card at the side (`card`), where its
notes and fields are filled in.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import date
from functools import partial
from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
    QVBoxLayout,
    QWidget,
)

from ..browse import (
    ENTERED,
    EXPERIMENT,
    FLAG,
    GROUP,
    LINKS,
    METADATA,
    MOUSE,
    NOTE,
    SESSION,
    ZSTACK,
    Pipeline,
    annotation,
    flagged,
    linked,
    notes,
    objective,
    recordings,
    where,
)
from ..drafts.fields import TEXT, Field, registry_fields
from ..utils import show_day
from .bars import line
from .card import TITLES, Card, link
from .context import Context
from .filters import Filters
from .grouped import GroupedTable, Heading, Mark, Row
from .models import blank, show
from .offers import Offers
from .pane_registry import TableAndForm
from .qc_board import QcBoard
from .style import COMBO_EXTRA_PX, SECTIONS_PX, SIDE_MARGINS, heading, text_color
from .symbols import colored_icon

BY_MOUSE, BY_DAY, NOT_GROUPED = "Mouse", "Day", "None"
ALL_FIELDS = "All fields"
ADDED_BY = "Added by"

# The columns every view starts with, but for the one the rows are grouped by.
# They stay when the others scroll
FIRST_COLUMNS = ("Day", "Mouse", "Exp", "Group")

# The columns of each overview, after those and before the notes. A field goes
# by its column in `recordings`, and what is not a field by its name
OVERVIEWS = {
    "QC overview": ("Goal", "Obj", "depth_goal", "QC"),
    "Acq overview": (
        "Goal",
        "Obj",
        "depth_goal",
        "fov_description",
        "z_landmark",
        "Size (px)",
        "Frame rate (Hz)",
        "pmt_gain",
        "laser_power_920",
        "laser_power_1040",
        "power_start_pct",
        "power_end_pct",
        "camera_exposure_ms",
        "session_mouse_weight_g",
        "session_headplate",
        "session_pitch_angle",
        "session_left_right_correction",
    ),
}

# What is in the columns "Goal" and "Notes" already
SAID_ALREADY = {"goal"} | {
    around + key for around in ("", "session_", "mouse_") for key in (NOTE, FLAG)
}

CARD_PX = 450

Cell = Callable[[dict], Any]  # what a column says of a row
Cells = dict[str, Cell]


class Choice(QComboBox):
    """A dropdown with what it picks before the pick ("Group by: Mouse")."""

    def __init__(self, title: str, options: tuple[str, ...], parent=None):
        super().__init__(parent)
        self.title = f"{title}: "
        self.setObjectName("choice")
        self.addItems(options)

    def _bold(self) -> QFont:
        font = QFont(self.font())
        font.setWeight(QFont.Weight.DemiBold)

        return font

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt's name)
        title = self.fontMetrics().horizontalAdvance(self.title)
        bold = QFontMetrics(self._bold())
        picks = [bold.horizontalAdvance(self.itemText(n)) for n in range(self.count())]
        wide = title + max(picks, default=0) + COMBO_EXTRA_PX

        return QSize(wide, super().sizeHint().height())

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt's name)
        painter, option = QStylePainter(self), QStyleOptionComboBox()
        self.initStyleOption(option)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option)
        room = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            option,
            QStyle.SubControl.SC_ComboBoxEditField,
            self,
        )

        for text, font in (
            (self.title, self.font()),
            (self.currentText(), self._bold()),
        ):
            painter.setFont(font)
            painter.drawText(room, Qt.AlignmentFlag.AlignVCenter, text)
            room.setLeft(room.left() + painter.fontMetrics().horizontalAdvance(text))


class ListAndCard(TableAndForm):
    """The card narrower than the forms, for the notes to fit in the list."""

    form_px = least_px = CARD_PX


class ExperimentsPane(QWidget):
    """
    The table of `browse.recordings`, and the card of the row selected, or what
    can be done with several.

    The table is read again each time the page is shown, and when something is
    written here. What was typed on the card and not saved stays through both,
    and is only let go of when asked (`let_go`).
    """

    mouse_wanted = Signal(int)
    panel_wanted = Signal(str)
    counted = Signal(str)  # how many recordings the table has, in words

    def __init__(self, context: Context, board: QcBoard, parent=None):
        super().__init__(parent)
        self.context, self.board = context, board
        self.rows: dict[tuple[str, int], dict] = {}  # by kind and id
        self.fields: dict[str, list[Field]] = {}
        self.progress: dict[str, Pipeline] = {}  # by path
        self.links: dict[str, dict] = {}  # by experiment
        self.added_by: dict[tuple[str, int], str] = {}  # by kind and id

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search mice, goals, words in notes")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _: self._show())
        self.grouping = Choice("Group by", (BY_MOUSE, BY_DAY, NOT_GROUPED))
        self.columns = Choice("Columns", (*OVERVIEWS, ALL_FIELDS))

        for box in (self.grouping, self.columns):
            box.currentTextChanged.connect(lambda _: self._show())

        # In the search, as both choose rows. What was picked is under them
        self.filters = Filters()
        self.filters.changed.connect(self._show)
        self.filter = self.search.addAction(
            colored_icon("focused-only", "computed"),
            QLineEdit.ActionPosition.TrailingPosition,
        )
        self.filter.setToolTip("Filter")
        self.filter.triggered.connect(self._offer_filters)

        again = QPushButton("Reload")
        again.clicked.connect(self.refresh)
        top = QHBoxLayout()
        top.setContentsMargins(8, 8, 8, 8)
        top.setSpacing(8)
        top.addWidget(self.search, stretch=1)
        top.addWidget(self.grouping)
        top.addWidget(self.columns)
        top.addWidget(again)
        under = QHBoxLayout()  # takes no room without filters
        under.setContentsMargins(8, 0, 8, 8)
        under.addWidget(self.filters)

        self.table = GroupedTable()
        self.table.picked.connect(self._pick)
        self.table.several.connect(lambda _: self._pick_several())
        self.table.named.connect(lambda name: self.mouse_wanted.emit(int(name[1:])))
        left = QWidget()
        side = QVBoxLayout(left)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(0)
        side.addLayout(top)
        side.addLayout(under)
        side.addWidget(line())
        side.addWidget(self.table)

        self.card = Card(context)
        self.card.followed.connect(self._follow)
        self.count, self.offers = heading(name="path"), Offers()
        self.several = QWidget()  # in place of the card
        column = QVBoxLayout(self.several)
        column.setContentsMargins(*SIDE_MARGINS)
        column.setSpacing(SECTIONS_PX)
        column.addWidget(self.count)
        column.addWidget(self.offers, 0, Qt.AlignmentFlag.AlignLeft)
        column.addStretch(1)
        self.several.hide()
        side = QWidget()
        both = QVBoxLayout(side)
        both.setContentsMargins(0, 0, 0, 0)
        both.addWidget(self.several)
        both.addWidget(self.card)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(ListAndCard(left, side, self.card.buttons))
        context.changed.connect(lambda: self.isVisible() and self.reload())
        board.loaded.connect(lambda: self.show_view(board.pipelines, board.summary))

    def showEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.refresh()
        super().showEvent(event)

    def refresh(self) -> None:
        """
        What others wrote since, and what the cluster did. With nothing new,
        this is one look at the database file, and one at the QC view.
        """
        self.reload()
        self.board.reload(build=False)

    def reload(self) -> None:
        def load(db):
            fields = {kind: registry_fields(db, kind) for kind in (*TITLES, GROUP)}

            return recordings(db).reset_index().to_dict("records"), fields

        self.context.run(load, self._loaded, "experiments", one_lock=True)

    def _loaded(self, loaded) -> None:
        rows, self.fields = loaded
        self.rows = {(row["kind"], row["id"]): row for row in rows}
        self._show()

        if self.card.typing():
            return

        self.card.set_fields(self.fields, self._answers())

        if self.table.selected in self.rows:
            self._show_card(self.table.selected)

    def show_view(self, progress: dict[str, Pipeline], summary: dict) -> None:
        """
        Show how far each experiment is, by path (`browse.pipelines`), and from
        the QC view (`qc.read_qc_summary`), what goes with it and who added it.
        """
        self.progress, self.links = progress, summary.get("links", {})
        names = summary.get("users", {})
        self.added_by = {
            (one["kind"], one["id"]): names.get(one["user"], one["user"])
            for one in summary.get("recordings", ())
        }

        if self.isVisible():
            self._show()

            if self.card.key in self.rows:
                self._show_known(self.card.key)

            if not self.several.isHidden():
                self._show_several()

    def _pipeline(self, key: None | tuple[str, int]) -> None | Pipeline:
        """How far the experiment `key` is (`None` for a z-stack, or before any job)."""
        if key not in self.rows or key[0] != EXPERIMENT:
            return None

        return self.progress.get(self.rows[key]["path"])

    def _show_card(self, key: tuple[str, int]) -> None:
        self.several.hide()
        self.card.show()
        self.card.show_row(key, self.rows[key])
        self._show_known(key)

    def _show_several(self) -> None:
        """What can be done with the rows selected, in place of the card."""
        paths = {self.rows[key]["path"] for key in self.table.chosen()}
        self.count.setText(f"{len(paths)} selected")
        offers = self.board.download_of(paths), self.board.delete_of(paths)
        self.offers.show_offers([one for one in offers if one is not None])
        self.card.show_only("")
        self.card.hide()
        self.several.show()

    def _show_known(self, key: tuple[str, int]) -> None:
        """What is known of the recording `key`, on the card, and its progress."""
        row = self.rows[key]
        said = linked(self._links(row), row["day"])

        for name, target in (("Odor panel", "panel"), ("Pupil videos", "videos")):
            said[name] = link(target, said[name]) if said[name] else ""

        self.card.show_known(said | self._around(key))
        offers, files = self.board.offers(row["path"]), self.board.files(row["path"])
        self.card.show_progress(self._pipeline(key), offers, files)

    def _around(self, key: tuple[str, int]) -> dict[str, str]:
        """
        Links to the other recordings of the mouse of `key`, and to the
        experiment a z-stack was taken for.
        """
        row = self.rows[key]
        around = {"Experiment": [], "Same day": [], "Other days": []}

        for (kind, row_id), one in self.rows.items():
            if one["mouse_id"] != row["mouse_id"] or (kind, row_id) == key:
                continue

            today = one["day"] == row["day"]
            text = _name(one) if today else f"{show_day(one['day'])} {_name(one)}"
            text = text.replace(" ", "\N{NO-BREAK SPACE}")
            text = link(f"{kind}:{row_id}", text)
            around["Same day" if today else "Other days"].append(text)

            if key[0] == ZSTACK and (kind, row_id) == (EXPERIMENT, row["exp_id"]):
                around["Experiment"].append(text)

        return {name: ", ".join(links) for name, links in around.items()}

    def _answers(self) -> dict[str, dict[str, list[str]]]:
        """The texts given before for each field, the most used first."""
        answers: dict[str, dict[str, list[str]]] = {}

        for target, fields in self.fields.items():
            answers[target] = {}

            for key in (field.key for field in fields if field.value_type == TEXT):
                texts = [annotation(row, target, key) for row in self.rows.values()]
                used = Counter(text for text in texts if isinstance(text, str))
                answers[target][key] = [text for text, _ in used.most_common()]

        return answers

    def _cells(self) -> Cells:
        """The columns picked, but for the one the rows are grouped by."""
        columns = self._columns()
        picked = OVERVIEWS.get(self.columns.currentText())

        if picked is not None:
            wanted = (*FIRST_COLUMNS, *picked, "Notes")
            columns = {one: columns[one] for one in wanted if one in columns}

        columns.pop(self.grouping.currentText(), None)

        return dict(columns.values())

    def _columns(self) -> dict[str, tuple[str, Cell]]:
        """Every column, as in `OVERVIEWS`, with its title and its cell."""
        cells: Cells = {
            "Day": lambda row: date.fromisoformat(row["day"]),
            "Mouse": lambda row: f"m{int(row['mouse_id'])}",
            "Exp": _name,
            "Group": lambda row: row["group_id"],
            "Goal": _goal,
            "Obj": objective,
            "QC": self._qc,
            ADDED_BY: lambda row: self.added_by.get((row["kind"], row["id"])),
        }
        columns = {name: (name, cell) for name, cell in cells.items()}

        for target in TITLES:
            around = target in (SESSION, MOUSE)
            taken = {title for title, _ in columns.values()}

            for field in self.fields.get(target, ()):
                known = around and field.prompt in taken  # of the recording too
                title = f"{TITLES[target]}: {field.prompt}" if known else field.prompt
                cell = partial(annotation, target=target, key=field.key)
                columns[f"{target}_{field.key}" if around else field.key] = title, cell

        links = {name: partial(self._linked, of=of) for name, of in LINKS.items()}
        mouse = {f"Mouse {one.lower()}": cell for one, cell in ENTERED[MOUSE].items()}
        read = METADATA | links | mouse
        columns |= {name: (name, cell) for name, cell in read.items()}
        columns["Notes"] = "Notes", lambda row: notes(row["kind"], row)

        return {one: columns[one] for one in columns if one not in SAID_ALREADY}

    def _searched(self) -> dict[tuple[str, int], dict]:
        """The rows that have every word of the search."""
        wanted = self.search.text().lower().split()

        return {
            key: row
            for key, row in self.rows.items()
            if all(word in self._words(row) for word in wanted)
        }

    def _offer_filters(self) -> None:
        """What someone may look for first: who did it, and what is in view."""
        columns = dict(self._columns().values())
        first = dict.fromkeys((ADDED_BY, *FIRST_COLUMNS, *self._cells()))
        found = [*self._searched().values()]
        self.filters.offer(columns, first, found, self.search)

    def _show_all(self) -> None:
        self.search.clear()
        self.filters.take_off()

    def _show(self) -> None:
        """Fill the table with the rows the search and the filters let in."""
        columns = dict(self._columns().values())
        some = bool(self.search.text().strip() or self.filters.picked)
        found = {
            key: row
            for key, row in self._searched().items()
            if self.filters.let(row, columns)
        }
        cells, groups = self._cells(), {}
        marked = {"Notes": Mark(colored_icon("flag", "error"), text_color("error"))}

        for key, row in found.items():
            values = {title: cell(row) for title, cell in cells.items()}
            shown = Row(key, values, marked if flagged(row) else {})
            groups.setdefault(self._heading(row), []).append(shown)

        self.table.links = self.grouping.currentText() == BY_MOUSE
        self.table.searching = some
        self.table.frozen = sum(name in FIRST_COLUMNS for name in cells)
        self.table.fill(
            list(cells),
            [(self._titled(name, rows), rows) for name, rows in groups.items()],
        )
        total, mice = _count(len(self.rows)), {r["mouse_id"] for r in found.values()}
        of = "1 mouse" if len(mice) == 1 else f"{len(mice)} mice"

        if self.isVisible():  # else it would be said of another page
            said = f"{len(found)} of {total}" if some else f"{total} of {of}"
            self.counted.emit(said)

    def _qc(self, row: dict) -> str:
        """Where the pipeline is on an experiment, in the words of the QC page."""
        pipeline = self._pipeline((row["kind"], row["id"]))

        return "" if pipeline is None else pipeline.status

    def _links(self, row: dict) -> dict:
        """What goes with an experiment (`qc.recording_links`)."""
        return self.links.get(str(row["id"]), {}) if row["kind"] == EXPERIMENT else {}

    def _linked(self, row: dict, of: str) -> Any:
        """One of `LINKS` for a row of the table: only the names of several."""
        found = self._links(row).get(of)

        return ", ".join(found) if isinstance(found, dict) else found

    def _words(self, row: dict) -> str:
        """The texts of a row, for the search, its mouse as people write it."""
        words = [f"m{int(row['mouse_id'])}", f"{int(row['objective'])}x"]
        words.append(show_day(row["day"], year=True))
        words += [value for value in row.values() if isinstance(value, str)]
        words += [show(self._linked(row, "conditions")), self._qc(row)]
        words += [self.added_by.get((row["kind"], row["id"]), "")]
        words += ["flagged"] * flagged(row)

        return " ".join(words).lower()

    def _heading(self, row: dict) -> Any:
        grouping = self.grouping.currentText()

        return {BY_MOUSE: row["mouse_id"], BY_DAY: row["day"]}.get(grouping)

    def _titled(self, name: Any, rows: list[Row]) -> None | Heading:
        """A heading in words: the mouse and its lines, or the day."""
        if name is None:
            return None

        if self.grouping.currentText() == BY_DAY:
            return Heading(show_day(name, year=True), count=_count(len(rows)))

        first = self.rows[rows[0].key]
        about = [first[key] for key in ("lines", "viruses", "mouse_sex")]
        known = ", ".join(str(value) for value in about if _said(value))

        return Heading(f"m{name}", known, _count(len(rows)))

    def _follow(self, target: str) -> None:
        """Go where a link of the card points."""
        kind, _, row_id = target.partition(":")

        if target == "mouse":
            self.mouse_wanted.emit(self.card.targets[MOUSE])
        elif target == "day":
            self._show_all()
            self.grouping.setCurrentText(BY_DAY)
        elif target == "panel":
            self.panel_wanted.emit(self._links(self.card.row)["panel"])
        elif target == "videos":
            self.card.open_folder("camera")
        elif self.let_go():
            self._show_all()  # else the row may be hidden
            self.table.select((kind, int(row_id)))
            self._show_card((kind, int(row_id)))

    def _pick(self, key: tuple[str, int]) -> None:
        if self.let_go():
            self._show_card(key)
        else:
            self.table.select(self.card.key)

    def _pick_several(self) -> None:
        if self.let_go():
            self._show_several()
        else:
            self.table.select(self.card.key)

    def let_go(self) -> bool:
        """Whether the card can show something else: asks if it was typed on."""
        if self.card.typing() and not self.context.confirm(
            "Unsaved changes",
            f"Discard the changes to {where(self.card.key[0], self.card.row)}?",
            "Discard",
        ):
            return False

        return True


def _count(rows: int) -> str:
    return "1 recording" if rows == 1 else f"{rows} recordings"


def _name(row: dict) -> str:
    return row["name"] + (" grab" if row["exp_type"] == "grab" else "")


def _said(value: Any) -> bool:
    return not blank(value)


def _goal(row: dict) -> Any:
    """What a recording was for, or its day when it does not say."""
    goals = (annotation(row, target, "goal") for target in (EXPERIMENT, SESSION))

    return next(filter(_said, goals), None)
