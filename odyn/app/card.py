"""
The card of one experiment or z-stack, to read and fill in: the notes on it, on
its session, on its mouse and on its QC, what was entered about the first three,
divided as in the forms to add them, what its files say, and how far it is in
the pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape
from types import MappingProxyType
from typing import Any

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCompleter,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..browse import (
    ENTERED,
    EXPERIMENT,
    FLAG,
    GROUP,
    METADATA,
    MOUSE,
    NAMES,
    NOTE,
    SESSION,
    ZSTACK,
    Pipeline,
    Written,
    acquisition_count,
    annotation,
    facts,
    note_places,
    step_note,
    where,
    written,
)
from ..drafts.fields import TEXT, Field
from ..steps import CLOSED, DONE, MCOR, OPEN, RUNNING, STEPS, STOPPED
from ..steps import TITLES as STEP_TITLES
from ..utils import show_day
from . import style
from .bars import line
from .context import Context
from .forms import Form
from .models import blank, show
from .notes import SMALL_ICON_PX, NoteRow, dim
from .offers import FILES, Offer, Offers
from .pane_session import TIMING_KEYS
from .style import heading, text_style
from .symbols import colored_icon

# The title of each section, by what it is about
TITLES = {target: name.capitalize() for target, name in NAMES.items()}

# The timing of the trials of an experiment, apart from its other fields and
# with its title in the form
TIMING, TIMING_TITLE = "timing", "Quick maths"

# The fields always shown; the empty ones after them wait behind a button
FIRST_FIELDS = 6

ICON_PX = 20

# Who wrote what is read once a row has been shown for this long, so that going
# down the table does not queue a read of the database for each row
READ_AFTER_MS = 200


def link(target: str, text: str) -> str:
    """A link for a label, which says `target` once it is clicked."""
    plain = f"{text_style('info')} text-decoration: none"

    return f'<a href="{escape(target)}" style="{plain}">{escape(text)}</a>'


class Section(QWidget):
    """
    What was entered about one kind of thing (`target`): its fields, and
    `above` and `below` them what cannot be changed here. The empty fields
    after the `first` ones wait behind a link, until it is clicked.
    """

    def __init__(
        self,
        target: str,
        title: str,
        fields: list[Field],
        first: int = FIRST_FIELDS,
        parent=None,
    ):
        super().__init__(parent)
        self.target, self.first = target, first
        self.form = Form(fields)
        self.above, self.below = ReadOnly(), ReadOnly()
        self.folded = True
        self.more = QPushButton()
        self.more.setObjectName("link")
        self.more.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more.clicked.connect(self._toggle)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(style.ROW_SPACING_PX)
        layout.addWidget(heading(title))
        layout.addWidget(self.above)
        layout.addWidget(self.form)
        layout.addWidget(self.more, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.below)

    def names(self) -> list[QLabel]:
        """The names of the fields, to give those of every section one width."""
        layout = self.form.layout()

        return [layout.labelForField(row) for row in self.form.rows.values()]

    def set_values(self, values: dict[str, Any]) -> None:
        self.form.set_values(values)
        self._fold()

        for row in self.form.rows.values():
            if isinstance(row.editor, QLineEdit):
                row.editor.setCursorPosition(0)  # a long text from its start

    def _toggle(self) -> None:
        self.folded = not self.folded
        self._fold()

    def _fold(self) -> None:
        rows = list(self.form.rows.values())
        rest = [row for row in rows[self.first :] if not _filled(row.value())]

        for row in rows:
            self.form.layout().setRowVisible(row, not self.folded or row not in rest)

        more = f"Show {len(rest)} empty fields" if self.folded else "Show fewer fields"
        self.more.setText(more)
        self.more.setVisible(bool(rest))


class ReadOnly(QWidget):
    """
    What is known and cannot be changed here, by name, without the blanks. The
    values can have a `link`, and `followed` says which one was clicked.
    """

    followed = Signal(str)

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.rows: list[tuple[QLabel, QLabel]] = []  # as many as were needed
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(style.LABEL_GAP_PX)
        self.grid.setVerticalSpacing(style.ROW_SPACING_PX)
        self.grid.setColumnStretch(1, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        if title:
            layout.addWidget(heading(title))

        layout.addLayout(self.grid)
        self.hide()

    def set_values(self, values: Mapping[str, Any]) -> None:
        said = [(name, show(value)) for name, value in values.items()]
        said = [(name, text) for name, text in said if text]
        self.setHidden(not said)

        for n in range(len(self.rows), len(said)):
            self.rows.append((QLabel(), dim()))
            self.rows[n][1].setWordWrap(True)
            self.rows[n][1].linkActivated.connect(self.followed)

            for column, label in enumerate(self.rows[n]):
                self.grid.addWidget(label, n, column, Qt.AlignmentFlag.AlignTop)

        for n, labels in enumerate(self.rows):
            texts = said[n] if n < len(said) else ("", "")

            for label, text in zip(labels, texts):
                label.setText(text)
                label.setHidden(n >= len(said))


class ProgressList(QWidget):
    """
    The parts of the pipeline, each with its steps: an icon for how far it is,
    what is known of it, and buttons for what can be done. Under the motion
    correction are its files on this computer.
    """

    # The icons of a part and of a step in each state, and their color
    MARKS = {
        DONE: ("done", "step-done", "ok"),
        OPEN: ("open", "step-open", "info"),
        RUNNING: ("running", "step-running", "computed"),
        STOPPED: ("stopped", "step-stopped", "error"),
        CLOSED: ("closed", "step-closed", "computed"),
        "old": ("old", "step-old", "warning"),
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parts: dict[str, tuple[QLabel, QLabel]] = {}  # the icon and the status
        self.rows: dict[str, tuple[QLabel, QLabel]] = {}  # the icon and the note
        self.offers: dict[str, Offers] = {}  # the buttons of a step
        self.files = QLabel("Files here")
        self.steps: dict[str, QWidget] = {}  # those of a part
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(heading("Progress"))

        for part in dict.fromkeys(step.part for step in STEPS):
            mark, status = self.parts[part] = QLabel(), dim()
            status.setWordWrap(True)  # or a long one would widen the card
            sides = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            status.setAlignment(sides)
            layout.addWidget(line())
            top = QHBoxLayout()
            top.setSpacing(10)
            top.addWidget(mark)
            top.addWidget(heading(part.capitalize()))
            top.addWidget(status, 1)
            layout.addLayout(top)
            self.steps[part] = QWidget()
            grid = QGridLayout(self.steps[part])
            grid.setContentsMargins(ICON_PX + 10, 0, 0, 0)
            grid.setHorizontalSpacing(6)
            grid.setVerticalSpacing(5)
            grid.setColumnMinimumWidth(1, 100)
            grid.setColumnStretch(2, 1)
            layout.addWidget(self.steps[part])
            named = {one.name: QLabel(STEP_TITLES[one.name]) for one in STEPS}
            shown = [step.name for step in STEPS if step.part == part]

            for n, name in enumerate(shown + [FILES] * (part == MCOR)):
                self.rows[name] = QLabel(), dim()
                self.offers[name] = Offers()
                mark, note = self.rows[name]
                note.setWordWrap(True)
                title = named.get(name, self.files)

                for column, widget in enumerate((mark, title, note)):
                    grid.addWidget(widget, n, column)

                grid.addWidget(self.offers[name], n, 3, Qt.AlignmentFlag.AlignRight)

    def show_steps(
        self, pipeline: Pipeline, offers: Mapping[str, Sequence[Offer]], files: str
    ) -> None:
        """
        Show how far each step is, what can be done (`offers`, by step), and its
        `files` on this computer, if it has any.
        """
        for name, buttons in self.offers.items():
            buttons.show_offers(offers.get(name, ()))

        for label in (self.files, *self.rows[FILES]):
            label.setVisible(bool(files))

        self.rows[FILES][1].setText(files)

        for part, labels in self.parts.items():
            states = {}

            for step in STEPS:
                if step.part == part:
                    text, old = step_note(step, pipeline)
                    states[step.name] = "old" if old else pipeline.states[step.name]
                    self._say(self.rows[step.name], states[step.name], text)

            # A part is where its first step not done is
            now = next((state for state in states.values() if state != DONE), DONE)
            text = "out of date" if now == "old" else pipeline.parts[part]
            self._say(labels, now, text, big=True)
            self.steps[part].setHidden(set(states.values()) == {CLOSED})

    def _say(self, labels: tuple, state: str, text: str, big: bool = False) -> None:
        """Show how far a step is, or (`big`) a part, and what is known of it."""
        mark, note = labels
        part, step, color = self.MARKS[state]
        symbol, size = (part, ICON_PX) if big else (step, SMALL_ICON_PX)
        mark.setPixmap(colored_icon(symbol, color).pixmap(size))
        note.setText(text)
        note.setStyleSheet(text_style("warning" if state == "old" else "computed"))


class Card(QWidget):
    """
    One row of `browse.recordings`, by `show_row`: at once, from the row, and
    then who wrote each thing on it, from the database. `buttons` go at the foot
    of the card, and `followed` fires with the target of a link clicked:
    "mouse", "day", or one of those given to `show_known`.

    Nothing is written before `save`, and then only what changed, as annotations
    of what they are about (`Database.add_annotations`). Another row can be shown
    while that is on its way: if it fails, what was typed is there again when its
    row is.
    """

    followed = Signal(str)

    def __init__(self, context: Context, first: bool = False, parent=None):
        """With the progress `first`, it is above the notes, not at the end."""
        super().__init__(parent)
        self.context = context
        self.known: dict[str, list[Field]] = {}  # by what they are about
        self.fields: dict[str, list[Field]] = {}  # those to fill in
        self.sections: dict[str, Section] = {}
        self.key: None | tuple[str, int] = None  # the row shown, by kind and id
        self.row: Mapping[str, Any] = {}
        self.targets: dict[str, int] = {}  # what it is about, `{"session": 9, ...}`
        self.stored: dict[str, dict[str, Any]] = {}  # the values of each
        self.sent: dict[tuple[str, int], dict] = {}  # saved, and not stored yet
        self.reading = QTimer(self)
        self.reading.setSingleShot(True)
        self.reading.setInterval(READ_AFTER_MS)
        self.reading.timeout.connect(self._read_more)

        self.title = heading("Pick a row in the table", "path")
        self.title.linkActivated.connect(self.followed)
        mark, word = QLabel(), QLabel("Flagged")
        mark.setPixmap(colored_icon("flag", "error").pixmap(SMALL_ICON_PX))
        word.setStyleSheet(f"{text_style('error')} font-weight: 500;")
        self.flag = QWidget()
        side = QHBoxLayout(self.flag)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(4)
        side.addWidget(mark)
        side.addWidget(word)
        self.flag.hide()
        top = QHBoxLayout()
        top.addWidget(self.title, 1)
        top.addWidget(self.flag)
        self.facts = dim()
        self.facts.setWordWrap(True)
        head = QVBoxLayout()
        head.setSpacing(4)
        head.addLayout(top)
        head.addWidget(self.facts)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(*style.SIDE_MARGINS)
        layout.setSpacing(style.SECTIONS_PX)
        layout.addLayout(head)
        layout.addWidget(self._notes())
        self.below = QVBoxLayout()
        self.below.setSpacing(style.SECTIONS_PX)
        layout.addLayout(self.below)
        self.metadata, self.linked = ReadOnly("Metadata"), ReadOnly("Linked")
        self.linked.followed.connect(self.followed)

        for part in (self.metadata, self.linked):
            layout.addWidget(part)

        self.progress = ProgressList()
        self.progress.hide()
        layout.insertWidget(1 if first else layout.count(), self.progress)
        layout.addStretch(1)

        self.show_folder = QPushButton("Show folder")
        self.show_folder.setStatusTip("Open its folder on the server")
        self.show_folder.clicked.connect(lambda: self.open_folder())
        self.save_changes = QPushButton("Save changes")
        self.save_changes.clicked.connect(self.save)
        self.buttons = QHBoxLayout()
        self.buttons.setSpacing(style.BUTTON_SPACING_PX)
        self.buttons.addStretch(1)

        for button in (self.show_folder, self.save_changes):
            button.setEnabled(False)
            self.buttons.addWidget(button)

    def _notes(self) -> QWidget:
        """The notes, in a box: one for each of `browse.note_places`."""
        self.notes = [NoteRow() for _ in note_places(EXPERIMENT)]
        self.add_note = QPushButton("Add note")
        self.add_note.setObjectName("small")
        self.add_note.setIcon(colored_icon("add", "computed"))
        menu = QMenu(self.add_note)
        menu.aboutToShow.connect(lambda: self._offer_notes(menu))
        self.add_note.setMenu(menu)

        top = QHBoxLayout()
        top.addWidget(heading("Notes"), 1)
        top.addWidget(self.add_note)
        box = QFrame()
        box.setObjectName("box")
        inside = QVBoxLayout(box)
        inside.setContentsMargins(11, 9, 11, 9)
        inside.setSpacing(9)

        for note in self.notes:
            inside.addWidget(note)
            note.flagged.connect(self._show_flag)

        self.about = QWidget()  # shown with the first row
        layout = QVBoxLayout(self.about)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(top)
        layout.addWidget(box)
        self.about.hide()

        return self.about

    def _offer_notes(self, menu: QMenu) -> None:
        menu.clear()

        for note in self.notes:
            if not note.isHidden():
                menu.addAction(note.title.text(), note.edit)

    def _show_flag(self) -> None:
        self.flag.setVisible(any(note.flag.isChecked() for note in self.notes))

    def set_fields(
        self, fields: dict[str, list[Field]], answers: dict[str, dict[str, list[str]]]
    ) -> None:
        """
        What is known about each kind of thing, and the `answers` given before
        under each key, offered while one is typed.
        """
        if fields != self.known:
            self.known = fields
            self.fields = {
                kind: [field for field in known if field.editable]
                for kind, known in fields.items()
            }

            for section in self.sections.values():
                section.setParent(None)
                section.deleteLater()

            self.sections = {}

            for target, title in TITLES.items():
                known = {field.key: field for field in self.fields[target]}
                timing = [known.pop(key) for key in TIMING_KEYS if key in known]
                others = [known[key] for key in known if key not in (NOTE, FLAG)]
                self.sections[target] = Section(target, title, others)

                if timing:
                    self.sections[TIMING] = Section(target, TIMING_TITLE, timing, 0)

            names = [name for one in self.sections.values() for name in one.names()]
            widest = max((name.sizeHint().width() for name in names), default=0)

            for name in names:
                name.setMinimumWidth(widest)

            for section in self.sections.values():
                for part in (section.above, section.below):
                    part.followed.connect(self.followed)

                section.hide()
                self.below.addWidget(section)

            for part in self.findChildren(ReadOnly):
                part.grid.setColumnMinimumWidth(0, widest)

        for section in self.sections.values():
            given = answers.get(section.target, {})

            for key, row in section.form.rows.items():
                if row.field.value_type == TEXT and isinstance(row.editor, QLineEdit):
                    row.editor.setCompleter(_offer(given.get(key, [])))

    def show_row(self, key: tuple[str, int], row: Mapping[str, Any]) -> None:
        """Show the row `key` of `browse.recordings`."""
        kind, row_id = key
        targets = {
            kind: int(row_id),
            SESSION: int(row["session_id"]),
            MOUSE: int(row["mouse_id"]),
        }

        if row["group_id"] > 0:  # else it has no QC
            targets[GROUP] = int(row["group_id"])

        if targets != self.targets:  # else what is known stays until read again
            self.title.setText(_path(row))
            self.facts.setText(facts(kind, row))
            self.facts.show()

            for note in self.notes:
                note.by.setText("")

        self.key, self.row, self.targets = key, row, targets
        self.about.show()

        for note, (place, name) in zip(self.notes, note_places(kind).items()):
            note.target, note.key = place
            known = self.fields[note.target] if note.target in self.targets else ()
            keys = {field.key for field in known}
            note.title.setText(name.capitalize())
            note.flag.setVisible(note.key == NOTE and FLAG in keys)
            note.setVisible(note.key in keys)

        stored = {
            target: {
                field.key: value
                for field in self.fields[target]
                if _filled(value := annotation(row, target, field.key))
            }
            for target in self.targets
        }
        self._type(stored)
        self.stored = self._typed()  # as the fields read them back

        for name, section in self.sections.items():
            # A grab has no trials
            none = name == TIMING and row["exp_type"] == "grab"
            section.setVisible(section.target in self.targets and not none)

        if key in self.sent:
            sent = self.sent[key]
            self._type({one: stored[one] | sent.get(one, {}) for one in stored})

        self.show_folder.setEnabled(True)
        self.save_changes.setEnabled(not self.context.worker.read_only)
        self.reading.start()

    def show_only(self, title: str) -> None:
        """Show what something is called (`title`), and no row of the table."""
        self.key, self.row, self.targets, self.stored = None, {}, {}, {}
        self.reading.stop()
        self.title.setText(title)
        parts = [self.facts, self.about, self.flag, self.metadata, self.linked]

        for part in (*parts, self.progress, *self.sections.values()):
            part.hide()

        for button in (self.show_folder, self.save_changes):
            button.setEnabled(False)

    def show_known(self, values: Mapping[str, str]) -> None:
        """
        What is known of the row and cannot be changed here, under what it is
        about: what was entered with it, what its files say, and what goes with
        it (`values`, by name, with a `link` in some).
        """

        def given(*names: str) -> dict[str, str]:
            return {name: values.get(name, "") for name in names}

        def entered(target: str) -> dict[str, Any]:
            return {name: said(self.row) for name, said in ENTERED[target].items()}

        sections = self.sections
        sections[EXPERIMENT].above.set_values(entered(EXPERIMENT))
        sections[EXPERIMENT].below.set_values(given("Conditions"))
        sections[ZSTACK].above.set_values(entered(ZSTACK) | given("Experiment"))
        sections[SESSION].below.set_values(given("Odor panel"))
        sections[MOUSE].above.set_values(entered(MOUSE))
        files = {name: said(self.row) for name, said in METADATA.items()}
        annotated = {
            field.prompt: annotation(self.row, target, field.key)
            for target in self.targets
            for field in self.known[target]
            if not field.editable
        }
        self.metadata.set_values(files | annotated | given("Programs"))
        self.linked.set_values(given("Pupil videos", "Same day", "Other days"))

    def show_progress(
        self,
        pipeline: None | Pipeline,
        offers: Mapping[str, Sequence[Offer]] = MappingProxyType({}),
        files: str = "",
    ) -> None:
        """How far the pipeline is on the experiment, if it has it."""
        self.progress.setVisible(pipeline is not None)

        if pipeline is not None:
            self.progress.show_steps(pipeline, offers, files)

    def _type(self, values: dict[str, dict[str, Any]]) -> None:
        """Fill in the notes and the fields of each target."""
        for note in self.notes:
            note.set_values(values.get(note.target, {}))

        for section in self._filled_in():
            section.set_values(values[section.target])

    def _filled_in(self) -> list[Section]:
        """The sections with the fields of the row."""
        return [one for one in self.sections.values() if one.target in self.targets]

    def _typed(self) -> dict[str, dict[str, Any]]:
        """What is filled in for each target."""
        typed: dict[str, dict[str, Any]] = {target: {} for target in self.targets}

        for section in self._filled_in():
            section.form.commit()
            said = section.form.values().items()
            typed[section.target] |= {key: one for key, one in said if _filled(one)}

        for note in self.notes:
            if note.target in typed:
                typed[note.target] |= note.values()

        return typed

    def _read_more(self) -> None:
        """Read who wrote what on the row, and how many acquisitions it has."""
        key, row, targets = self.key, self.row, self.targets

        def read(db):
            return written(db, targets.items()), acquisition_count(db, *key)

        def shown(found):
            if self.targets == targets:
                about, count = found
                self.facts.setText(facts(key[0], row, count))
                self._sign(about)

        self.context.run(read, shown, "read the card", owner=self, one_lock=True)

    def _sign(self, about: dict[tuple[str, int], dict[str, Written]]) -> None:
        """Say who wrote each note and field, and when."""

        def signed(target: str, key: str) -> str:
            said = about.get((target, self.targets.get(target)), {})
            one = said.get(key) if key in self.stored.get(target, {}) else None

            return "" if one is None else f"{one.user}, {show_day(one.called_at)}"

        for note in self.notes:
            flag = signed(note.target, FLAG) if note.key == NOTE else ""
            note.by.setText(signed(note.target, note.key) or flag or "none")

        for section in self._filled_in():
            for key, row in section.form.rows.items():
                said = (row.field.description, signed(section.target, key))
                row.editor.setToolTip("\n".join(filter(None, said)))

    def changes(self) -> dict[str, dict[str, Any]]:
        """What is typed and not stored, by target: a key emptied has `None`."""
        changed = {}

        for target, typed in self._typed().items():
            stored = self.stored[target]
            values = {
                key: typed.get(key)
                for key in typed.keys() | stored.keys()
                if typed.get(key) != stored.get(key)
            }

            if values:
                changed[target] = values

        return changed

    def typing(self) -> bool:
        """Whether something was typed and not saved."""
        changes = self.changes()

        return bool(changes) and changes != self.sent.get(self.key)

    def save(self) -> None:
        """Write what changed."""
        changes = self.changes()
        forms = [section.form for section in self._filled_in()]
        problems = [problem for form in forms for problem in form.problems()]

        if problems:
            self.context.report("Save changes", "\n".join(problems))
            return

        if not changes:
            self.context.status.emit("Nothing changed")
            return

        key, targets, name = self.key, self.targets, where(self.key[0], self.row)
        self.sent[key] = changes
        self.save_changes.setEnabled(False)
        self.context.status.emit(f"Saving {name}")

        def write(db):
            for target, values in changes.items():
                db.add_annotations(
                    target_type=target, target_id=targets[target], values=values
                )

        def saved(_):
            self.sent.pop(key, None)
            self.save_changes.setEnabled(True)

            if self.key == key:
                for target, values in changes.items():
                    kept = (self.stored[target] | values).items()
                    self.stored[target] = {k: v for k, v in kept if v is not None}

            self.context.status.emit(f"Saved {name}")

        def failed(_):
            self.save_changes.setEnabled(True)

            if self.key == key:  # typed and not saved, as before
                self.sent.pop(key, None)

        label = f"save the changes to {name}"
        job = self.context.run(write, saved, label, writes=True, one_lock=True)
        job.failed.connect(failed)

    def open_folder(self, inside: str = "") -> None:
        """Open the folder of the recording, or one `inside` it."""
        folder = self.context.main_folder / str(self.row["path"])
        folder = (folder if folder.is_dir() else folder.parent) / inside

        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self.context.status.emit(f"Could not open {folder}")


def _path(row: Mapping[str, Any]) -> str:
    """The mouse, the day (links, both) and the name of a recording, in a line."""
    between = f'<span style="{text_style("computed")}">&nbsp;›&nbsp;</span>'
    parts = (
        link("mouse", f"m{int(row['mouse_id'])}"),
        link("day", show_day(row["day"], year=True)),
        f"<b>{row['name']}</b>",
    )

    return between.join(parts)


def _offer(answers: list[str]) -> QCompleter:
    """Offers the `answers` that have what is being typed in them."""
    offered = QCompleter(answers)
    offered.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
    offered.setFilterMode(Qt.MatchFlag.MatchContains)

    return offered


def _filled(value: Any) -> bool:
    """Whether there is a value (a box not checked counts as none)."""
    return value is not False and not blank(value)
