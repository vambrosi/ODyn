"""
The card of one experiment or z-stack, to read and fill in: the notes on it, on
its session and on its mouse, the fields of each, as the annotation registry has
them, what its files say, and how far it is in the pipeline.
"""

from __future__ import annotations

import math

from collections.abc import Mapping
from html import escape
from typing import Any

from PySide6.QtCore import QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QTextBlockFormat, QTextCursor
from PySide6.QtWidgets import (
    QCompleter,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..browse import (
    METADATA,
    MOUSE,
    MOUSE_DATA,
    NAMES,
    SESSION,
    Pipeline,
    Written,
    acquisition_count,
    annotation,
    facts,
    step_note,
    where,
    written,
)
from ..drafts.fields import TEXT, Field
from ..steps import CLOSED, DONE, OPEN, RUNNING, STEPS, STOPPED
from ..steps import TITLES as STEP_TITLES
from ..utils import show_day
from . import style
from .bars import line
from .context import Context
from .forms import Form
from .models import blank, show
from .style import heading, text_style
from .symbols import colored_icon

# The titles of the sections, by what they are about
TITLES = {target: name.capitalize() for target, name in NAMES.items()}

# The keys shown as notes, apart from the other fields
NOTE, FLAG = "note", "flag"

# The fields always shown; the empty ones after them wait behind a button
FIRST_FIELDS = 6

SMALL_ICON_PX, ICON_PX = 17, 20

# Who wrote what is read once a row has been shown for this long, so that going
# down the table does not queue a read of the database for each row
READ_AFTER_MS = 200


def dim(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(text_style("computed"))
    by_mouse = Qt.TextInteractionFlag.TextSelectableByMouse
    label.setTextInteractionFlags(
        by_mouse | Qt.TextInteractionFlag.LinksAccessibleByMouse
    )

    return label


def link(target: str, text: str) -> str:
    """A link for a label, which says `target` once it is clicked."""
    plain = f"{text_style('info')} text-decoration: none"

    return f'<a href="{escape(target)}" style="{plain}">{escape(text)}</a>'


class NoteBox(QTextEdit):
    """The text of a note, as tall as it is."""

    left = Signal()  # to something else in the window

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("note")
        self.setPlaceholderText("What the next person should know")
        self.setAcceptRichText(False)
        self.setTabChangesFocus(True)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(0)
        self.document().documentLayout().documentSizeChanged.connect(
            lambda size: self.setFixedHeight(math.ceil(size.height()))
        )
        self.set_text("")

    def set_text(self, text: str) -> None:
        """Show `text`, with some room between its lines."""
        room = QTextBlockFormat()
        proportional = QTextBlockFormat.LineHeightTypes.ProportionalHeight
        room.setLineHeight(style.LINE_HEIGHT, proportional.value)
        self.document().setUndoRedoEnabled(False)
        self.setPlainText(text)
        cursor = QTextCursor(self.document())
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.mergeBlockFormat(room)
        self.document().setUndoRedoEnabled(True)

    def focusOutEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        super().focusOutEvent(event)
        self.left.emit()


class NoteRow(QWidget):
    """
    The note on one thing: its name, its flag, who wrote it and when, and the
    text, edited in place. With no note, only the first line shows until `edit`.
    """

    flagged = Signal()  # or no longer

    def __init__(self, parent=None):
        super().__init__(parent)
        self.title, self.by = heading(), dim()
        self.flag = QToolButton()
        self.flag.setObjectName("flag")
        self.flag.setCheckable(True)
        self.flag.setIconSize(QSize(SMALL_ICON_PX, SMALL_ICON_PX))
        self.flag.toggled.connect(self._show_flag)
        self.box = NoteBox()
        self.box.left.connect(self._fold)

        top = QHBoxLayout()
        top.setSpacing(4)
        top.addWidget(self.title)
        top.addWidget(self.flag)
        top.addStretch(1)
        top.addWidget(self.by)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(top)
        layout.addWidget(self.box)
        self._show_flag(False)

    def edit(self) -> None:
        self.box.show()
        self.box.setFocus()
        self.box.moveCursor(self.box.textCursor().MoveOperation.End)

    def set_values(self, values: Mapping[str, Any]) -> None:
        text = str(values.get(NOTE) or "")

        if text != self.box.toPlainText():  # else the cursor would move
            self.box.set_text(text)

        self.flag.setChecked(bool(values.get(FLAG)))
        self._fold()

    def values(self) -> dict[str, Any]:
        text = self.box.toPlainText().strip()
        typed: dict[str, Any] = {NOTE: text} if text else {}

        return typed | ({FLAG: True} if self.flag.isChecked() else {})

    def _fold(self) -> None:
        """Only the first line, with nothing written nor being written."""
        text = self.box.toPlainText().strip()
        self.box.setVisible(bool(text) or self.box.hasFocus())

    def _show_flag(self, on: bool) -> None:
        kind = "error" if on else "computed"
        self.flag.setIcon(colored_icon("flag", kind, filled=on))
        self.flag.setToolTip("Remove flag" if on else "Add flag")
        self.flag.setStatusTip("" if on else "Mark that something went wrong")
        self.flagged.emit()


class Section(QWidget):
    """
    The fields of one kind of thing. The empty ones after the first few wait
    behind a link, until it is clicked.
    """

    def __init__(self, title: str, fields: list[Field], parent=None):
        super().__init__(parent)
        self.form = Form(fields)
        self.folded = True
        self.more = QPushButton()
        self.more.setObjectName("link")
        self.more.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more.clicked.connect(self._toggle)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(style.ROW_SPACING_PX)
        layout.addWidget(heading(title))
        layout.addWidget(self.form)
        layout.addWidget(self.more, alignment=Qt.AlignmentFlag.AlignLeft)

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
        rest = [row for row in rows[FIRST_FIELDS:] if not _filled(row.value())]

        for row in rows:
            self.form.layout().setRowVisible(row, not self.folded or row not in rest)

        more = f"Show {len(rest)} more fields" if self.folded else "Show fewer fields"
        self.more.setText(more)
        self.more.setVisible(bool(rest))


class ReadOnly(QWidget):
    """
    What is known and cannot be changed here, by name, without the blanks. The
    values can have a `link`, and `followed` says which one was clicked.
    """

    followed = Signal(str)

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.rows: list[tuple[QLabel, QLabel]] = []  # as many as were needed
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(style.LABEL_GAP_PX)
        self.grid.setVerticalSpacing(style.ROW_SPACING_PX)
        self.grid.setColumnStretch(1, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(heading(title))
        layout.addLayout(self.grid)

    def set_values(self, values: Mapping[str, Any]) -> None:
        said = [(name, show(value)) for name, value in values.items()]
        said = [(name, text) for name, text in said if text]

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
    and what is known of it.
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
            first_line = Qt.AlignmentFlag.AlignTop  # of a note that wraps

            for n, step in enumerate(step for step in STEPS if step.part == part):
                self.rows[step.name] = QLabel(), dim()
                mark, note = self.rows[step.name]
                note.setWordWrap(True)
                grid.addWidget(mark, n, 0, first_line)
                grid.addWidget(QLabel(STEP_TITLES[step.name]), n, 1, first_line)
                grid.addWidget(note, n, 2)

    def show_steps(self, pipeline: Pipeline) -> None:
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
    of the card, and `followed` fires with the target of a link clicked: "mouse",
    "day", or one of those given to `show_linked`.

    Nothing is written before `save`, and then only what changed, as annotations
    of what they are about (`Database.add_annotations`). Another row can be shown
    while that is on its way: if it fails, what was typed is there again when its
    row is.
    """

    followed = Signal(str)

    def __init__(self, context: Context, parent=None):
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
        self.progress = ProgressList()

        for part in (self.metadata, self.linked, self.progress):
            layout.addWidget(part)
            part.hide()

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
        """The notes, in a box: its own, that of the session and of the mouse."""
        self.notes = [NoteRow() for _ in range(3)]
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

            self.sections = {
                kind: Section(
                    title, [f for f in self.fields[kind] if f.key not in (NOTE, FLAG)]
                )
                for kind, title in TITLES.items()
            }
            names = [name for one in self.sections.values() for name in one.names()]
            widest = max((name.sizeHint().width() for name in names), default=0)

            for name in names:
                name.setMinimumWidth(widest)

            for section in self.sections.values():
                section.hide()
                self.below.addWidget(section)

        for kind, section in self.sections.items():
            for key, row in section.form.rows.items():
                if row.field.value_type == TEXT and isinstance(row.editor, QLineEdit):
                    row.editor.setCompleter(_offer(answers.get(kind, {}).get(key, [])))

    def show_row(self, key: tuple[str, int], row: Mapping[str, Any]) -> None:
        """Show the row `key` of `browse.recordings`."""
        kind, row_id = key

        if key != self.key:  # else what is known of it stays until read again
            self.title.setText(_path(row))
            self.facts.setText(facts(kind, row))

            for note in self.notes:
                note.by.setText("")

        self.key, self.row = key, row
        self.targets = {
            kind: int(row_id),
            SESSION: int(row["session_id"]),
            MOUSE: int(row["mouse_id"]),
        }
        self.about.show()

        for note, target in zip(self.notes, self.targets):
            keys = {field.key for field in self.fields[target]}
            note.title.setText(TITLES[target])
            note.flag.setVisible(FLAG in keys)
            note.setVisible(NOTE in keys)

        for target, section in self.sections.items():
            section.setVisible(target in self.targets and bool(section.form.rows))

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
        self.metadata.set_values(self._read_from_files())
        self.metadata.show()

        if key in self.sent:
            sent = self.sent[key]
            self._type({one: stored[one] | sent.get(one, {}) for one in stored})

        self.show_folder.setEnabled(True)
        self.save_changes.setEnabled(not self.context.worker.read_only)
        self.reading.start()

    def _read_from_files(self) -> dict[str, Any]:
        """The metadata of the row, and the annotations that come from files."""
        files = {name: said(self.row) for name, said in METADATA.items()}
        annotated = {
            field.prompt: annotation(self.row, target, field.key)
            for target in self.targets
            for field in self.known[target]
            if not field.editable
        }
        mouse = {name: said(self.row) for name, said in MOUSE_DATA.items()}

        return files | annotated | mouse

    def show_linked(self, values: Mapping[str, str]) -> None:
        """What goes with the recording, by name, with a `link` in some."""
        self.linked.set_values(values)
        self.linked.setVisible(any(values.values()))

    def show_progress(self, pipeline: None | Pipeline) -> None:
        """How far the pipeline is on the experiment, if it has it."""
        self.progress.setVisible(pipeline is not None)

        if pipeline is not None:
            self.progress.show_steps(pipeline)

    def _type(self, values: dict[str, dict[str, Any]]) -> None:
        """Fill in the notes and the fields of each target."""
        for note, target in zip(self.notes, self.targets):
            note.set_values(values[target])
            self.sections[target].set_values(values[target])

    def _typed(self) -> dict[str, dict[str, Any]]:
        """What is filled in for each target."""
        typed = {}

        for note, target in zip(self.notes, self.targets):
            form = self.sections[target].form
            form.commit()
            said = {**form.values(), **note.values()}
            typed[target] = {k: v for k, v in said.items() if _filled(v)}

        return typed

    def _read_more(self) -> None:
        """Read who wrote what on the row, and how many acquisitions it has."""
        key, row, targets = self.key, self.row, self.targets

        def read(db):
            return written(db, targets), acquisition_count(db, *key)

        def shown(found):
            if self.key == key:
                about, count = found
                self.facts.setText(facts(key[0], row, count))
                self._sign(about)

        self.context.run(read, shown, "read the card", owner=self, one_lock=True)

    def _sign(self, about: dict[str, dict[str, Written]]) -> None:
        """Say who wrote each note and field, and when."""

        def signed(target: str, key: str) -> str:
            one = about[target].get(key) if key in self.stored[target] else None

            return "" if one is None else f"{one.user}, {show_day(one.called_at)}"

        for note, target in zip(self.notes, self.targets):
            note.by.setText(signed(target, NOTE) or signed(target, FLAG) or "none")

            for key, row in self.sections[target].form.rows.items():
                said = (row.field.description, signed(target, key))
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
        problems = [p for t in self.targets for p in self.sections[t].form.problems()]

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
