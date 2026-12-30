"""
The notes on an experiment, where people read and write them: a row of the card
on the Experiments page (`NoteRow`), and the panel at the side of a QC window
(`NotesPanel`).

The QC of a group has two notes of its own (`browse.QC_NOTES`), each written in
the window for that part. The panel has the note of its window at the top, and
under it, to read, what was written about the experiments, their sessions and
mice. `read_notes` reads them all from the database, and `keep_note` writes one.
"""

from __future__ import annotations

import math

from collections.abc import Mapping
from html import escape
from typing import Any, NamedTuple

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QTextBlockFormat, QTextCursor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..browse import (
    EXPERIMENT,
    FLAG,
    GROUP,
    MOUSE,
    NOTE,
    QC_NOTES,
    SESSION,
    Written,
    written,
)
from ..drafts.fields import registry_fields
from ..utils import show_day
from . import style
from .bars import tip
from .style import heading, text_style
from .symbols import colored_icon

PANEL_PX = 280
SMALL_ICON_PX = 17

# In the panel, the lines there are to write in, and the most a name takes of
# the button that adds it
NOTE_LINES = 4
NAME_PX = 100

MEMBERS_QUERY = """
SELECT exp_id, exp_path, session_id, session_date, mouse_id
FROM group_experiments
JOIN experiments USING (exp_id)
JOIN sessions USING (session_id)
WHERE group_id = ?
ORDER BY exp_id;
"""


class Note(NamedTuple):
    """
    What was written about `title` (an experiment, a session...) under `key`,
    last `by` whom and when. With `by` empty, nothing was.
    """

    title: str
    by: str
    flagged: bool
    text: str
    key: str = NOTE


def _note(title: str, said: Mapping[str, Written], key: str = NOTE) -> Note:
    """The note under `key` in what is `said` of a thing, and its flag."""
    keys = (NOTE, FLAG) if key == NOTE else (key,)
    # A flag taken back is 0
    found = {one: said[one] for one in keys if one in said and said[one].value}
    last = max(found.values(), key=lambda one: one.called_at, default=None)
    by = "" if last is None else f"{last.user}, {show_day(last.called_at)}"
    text = str(found[key].value).strip() if key in found else ""

    return Note(title, by, FLAG in found, text, key)


def read_notes(db, group_id: int) -> list[Note]:
    """
    The notes about group `group_id`: on its QC, all those the project has the
    field for, and then on its experiments, their sessions and mice.
    """
    members = list(db.from_query(MEMBERS_QUERY, [group_id]).itertuples())
    about = {(EXPERIMENT, one.exp_id): f"Experiment {one.exp_path}" for one in members}

    for one in members:
        day = one.session_date.replace("-", "")
        about[SESSION, one.session_id] = f"Session {day}/m{one.mouse_id}"

    about |= {(MOUSE, one.mouse_id): f"Mouse m{one.mouse_id}" for one in members}
    group = (GROUP, group_id)
    said = written(db, [*about, group])
    keys = {field.key for field in registry_fields(db, GROUP)}
    notes = [
        _note(part.capitalize(), said[group], key)
        for key, part in QC_NOTES.items()
        if key in keys
    ]
    notes += [_note(title, said[target]) for target, title in about.items()]
    own = _note(f"Group {group_id}", said[group])

    return notes + ([own] if own.by else [])  # few groups have one


def keep_note(db, group_id: int, key: str, text: str, before: str) -> str:
    """
    Write `text` as the note `key` of group `group_id`, and return the note as
    it is kept. It was typed over the note `before`: what someone else wrote
    since stays, above it.
    """
    group = (GROUP, group_id)
    now = _note("", written(db, [group])[group], key).text

    if now not in (before, text):
        # When both went on with the same note, that is not said twice
        added = text.removeprefix(before) if now.startswith(before) else text
        text = f"{now}\n{added.strip()}".strip()

    if text != now:
        values = {key: text or None}
        db.add_annotations(target_type=GROUP, target_id=group_id, values=values)

    return text


def dim(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(text_style("computed"))
    by_mouse = Qt.TextInteractionFlag.TextSelectableByMouse
    label.setTextInteractionFlags(
        by_mouse | Qt.TextInteractionFlag.LinksAccessibleByMouse
    )

    return label


class NoteBox(QTextEdit):
    """
    The text of a note, as tall as it is. With `lines`, it is at least that
    tall, in a frame as the other fields.

    While it is written in, the keys are for the text and not for the window,
    until Esc, or Ctrl+Return, which says that it is `done`.
    """

    left = Signal()  # to something else in the window
    done = Signal()

    def __init__(self, lines: int = 0, parent=None):
        super().__init__(parent)
        self.lines = lines
        self.setObjectName("" if lines else "note")
        self.setPlaceholderText("What the next person should know")
        self.setAcceptRichText(False)
        self.setTabChangesFocus(True)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(0)
        self.document().documentLayout().documentSizeChanged.connect(self._fit)
        self.set_text("")

    def _fit(self, size) -> None:
        line = self.fontMetrics().lineSpacing() * style.LINE_HEIGHT / 100
        frame = 2 * (style.FIELD_PADDING_PX + 1) if self.lines else 0
        self.setFixedHeight(math.ceil(max(size.height(), self.lines * line)) + frame)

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

    def edit(self) -> None:
        """Go on writing at the end of the text."""
        self.setFocus()
        self.moveCursor(QTextCursor.MoveOperation.End)

    def event(self, event) -> bool:  # noqa: D102 (Qt's)
        if event.type() == QEvent.Type.ShortcutOverride:
            held = event.modifiers() & (
                Qt.KeyboardModifier.ControlModifier
                | Qt.KeyboardModifier.AltModifier
                | Qt.KeyboardModifier.MetaModifier
            )

            if _ends(event) or (not held and event.key() < Qt.Key.Key_F1):
                event.accept()
                return True

        return super().event(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if event.key() == Qt.Key.Key_Escape:
            self.clearFocus()
        elif _ends(event):
            self.clearFocus()
            self.done.emit()
        else:
            super().keyPressEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        super().focusOutEvent(event)
        self.left.emit()


def _ends(event) -> bool:
    """Whether a key event is Ctrl+Return."""
    control = event.modifiers() & Qt.KeyboardModifier.ControlModifier

    return bool(control) and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)


class NoteRow(QWidget):
    """
    The note on one thing: its name, its flag, who wrote it and when, and the
    text, edited in place. With no note, only the first line shows until `edit`.
    What it is about (`target`) and the `key` it is kept under can change.
    """

    flagged = Signal()  # or no longer

    def __init__(self, parent=None):
        super().__init__(parent)
        self.target, self.key = "", NOTE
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
        self.box.edit()

    def set_values(self, values: Mapping[str, Any]) -> None:
        text = str(values.get(self.key) or "")

        if text != self.box.toPlainText():  # else the cursor would move
            self.box.set_text(text)

        self.flag.setChecked(self.key == NOTE and bool(values.get(FLAG)))
        self._fold()

    def values(self) -> dict[str, Any]:
        text = self.box.toPlainText().strip()
        typed: dict[str, Any] = {self.key: text} if text else {}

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


class NotesPanel(QScrollArea):
    """
    The notes of a group (`shown`, once read): the one on its QC under `key`,
    to write, and then the others, to read and copy. All of them are only to
    read when `read_only`, and in a project without the field.

    `wrote` fires with a note to keep, and the one it was typed over
    (`keep_note`), and `kept` is called with how that ended.
    """

    wrote = Signal(str, str)

    def __init__(self, key: str, parent=None):
        super().__init__(parent)
        self.key = key
        self.read_only = False
        self.shown: None | list[Note] = None
        self.stored, self.signed = "", ""  # the note under `key`, and by whom
        self.sent: None | str = None  # what is on its way to the database
        self.named = ""  # what is on screen (`name`)
        self.begun = ""  # a line begun with that, and nothing said yet

        self.box, self.state = NoteBox(NOTE_LINES), dim()
        # Only a click goes to the box: Qt gives the focus of a window shown
        # again to the first field Tab gets to, and the keys would go with it
        self.box.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.box.textChanged.connect(self._enable)
        self.box.done.connect(self.save)
        self.add_name, self.save_note = QPushButton(), QPushButton("Save note")
        self.add_name.setIcon(colored_icon("add", "computed"))
        self.add_name.setToolTip(tip("Write about it", "W"))
        self.add_name.clicked.connect(self.write)
        self.add_name.hide()
        self.save_note.setToolTip(tip("Save note", "Ctrl+Return"))
        self.save_note.clicked.connect(self.save)
        top, foot = QHBoxLayout(), QHBoxLayout()
        top.addWidget(heading(QC_NOTES[key].capitalize()), 1)
        top.addWidget(self.state)
        foot.setSpacing(style.BUTTON_SPACING_PX)
        foot.addWidget(self.add_name)
        foot.addStretch(1)
        foot.addWidget(self.save_note)

        for button in (self.add_name, self.save_note):
            button.setObjectName("small")
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.own = QWidget()
        own = QVBoxLayout(self.own)
        own.setContentsMargins(0, style.SECTIONS_PX, 0, 0)
        own.setSpacing(style.ROW_SPACING_PX)
        own.addLayout(top)
        own.addWidget(self.box)
        own.addLayout(foot)
        self.own.hide()

        self.text = QLabel("Not read yet")
        self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(*style.SIDE_MARGINS)
        layout.setSpacing(0)
        layout.addWidget(heading("Notes", "title"))
        layout.addWidget(self.own)
        layout.addWidget(self.text)
        layout.addStretch(1)
        self.setObjectName("notes")
        self.setFixedWidth(PANEL_PX)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the arrows are the window's
        self.setWidgetResizable(True)
        self.setWidget(holder)
        self.hide()

    def typed(self) -> str:
        """The note as it is now, without a line begun and nothing said."""
        return self.box.toPlainText().removesuffix(self.begun).strip()

    def name(self, on_screen: str) -> None:
        """What is on screen now, for a note to say ("" for nothing)."""
        if on_screen != self.named:
            self.named = on_screen
            middle = Qt.TextElideMode.ElideMiddle
            metrics = self.add_name.fontMetrics()
            self.add_name.setText(metrics.elidedText(on_screen, middle, NAME_PX))
            self.add_name.setHidden(not on_screen)

    def write(self) -> None:
        """Go on with the note, on a line about what is on screen."""
        if self.own.isHidden():
            return

        self.box.edit()
        text, start = self.box.toPlainText(), f"{self.named}: "

        if self.named and not text.endswith(start):
            self.begun = ("\n" if text and not text.endswith("\n") else "") + start
            self.box.insertPlainText(self.begun)

    def save(self) -> None:
        """Hand over what was typed since the note was read, or handed over."""
        before = self.stored if self.sent is None else self.sent
        text = self.typed()

        if text != before:
            self.sent = text
            self._enable()
            self.wrote.emit(text, before)

    def kept(self, sent: str, note: None | str) -> None:
        """The note `sent` is kept as `note`, or is not (`None`)."""
        if self.sent == sent:
            self.sent = None

        if note is not None:
            typed_on = self.typed() != sent
            self.stored = sent if typed_on else note
            self.signed = ""  # until read again

            if not typed_on:
                self._show_stored()

        self._enable()

    def _show_stored(self) -> None:
        if self.typed() != self.stored:  # else the cursor would move
            self.box.set_text(self.stored)

    def _enable(self) -> None:
        typing, waiting = self.typed() != self.stored, self.sent is not None
        self.save_note.setEnabled(typing and not waiting)
        state = "Saving" if waiting else "Not saved" if typing else self.signed
        self.state.setText(state)

    def show_notes(self, notes: list[Note]) -> None:
        """
        Show `notes`, each under what it is about, who wrote it and when. What
        is being written stays.
        """
        self.shown = notes
        mine = [note for note in notes if note.key == self.key and not self.read_only]
        self.own.setVisible(bool(mine))

        for note in mine:
            self.signed = note.by

            if self.typed() == self.stored:
                self.stored = note.text
                self._show_stored()

            self._enable()

        computed, red = text_style("computed"), text_style("error")
        # With one experiment, the title of the window says which
        alone = sum(note.title.startswith("Experiment") for note in notes) < 2
        parts = []

        for note in notes:
            if note in mine or (note.key != NOTE and not note.by):
                continue

            title = note.title.split()[0] if alone and "/" in note.title else note.title
            flag = f'&nbsp; <b style="{red}">Flagged</b>' if note.flagged else ""
            parts.append(
                '<table width="100%" cellspacing="0" cellpadding="0" '
                f'style="margin-top: 14px"><tr><td><b>{escape(title)}</b>{flag}</td>'
                f'<td align="right" style="{computed}">{escape(note.by) or "none"}'
                "</td></tr></table>"
            )

            if note.text:
                text = escape(note.text).replace("\n", "<br>")
                lines = f"margin: 0; line-height: {style.LINE_HEIGHT}%"
                parts.append(f'<p style="{lines}">{text}</p>')

        self.text.setText("".join(parts))
