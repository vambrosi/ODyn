"""
What the windows opened from the QC page share (`mcor_window`,
`curation_window`): the steps of the work on a bar at the left, each showing
a page, the tools of the page on a bar at the right, and between them a panel
with the notes of the group (`notes`), where the one on this part of the QC is
written.

The buttons both windows have are in the same place, with the same name and
key. The first tools are Zoom to fit, Clear selection and Select all. At the
foot are the notes and the shortcuts, and under them what ends the step shown
(Ctrl+Return).
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget

from . import style
from .bars import ShortcutsCard, button, foot, keys_of, line, side_bar
from .notes import Note, NotesPanel

# The room around a page, from the lines beside it
PAGE_MARGINS = (8, 8, 8, 8)


class QcWindow(QWidget):
    """
    The window for one part (`name`) of the QC of group `group_id`, with its
    experiments in `label`, as its title says. `note` is the key of the notes on
    that part (`browse.QC_NOTES`). It looks as the main window, and `closed`
    fires as it closes. Each window of this kind:

    - adds its steps (`_add_step`), its `pages`, its tools (on `right`, and on
      `foot` what ends a step), and its keys of no button (`_add_key`);
    - says what the buttons they share do: `show_step(step)`, `fit()`,
      `clear_selection()` and `select_all()`;
    - says what the mouse does on the page shown (`_mouse()`), for the card;
    - says what is selected or shown, for a note to name it (`notes.name`).

    The QC page gives it the notes of the group once read (`show_notes`), and
    keeps what is written here (`notes.wrote`).
    """

    closed = Signal()

    def __init__(self, name: str, note: str, group_id: int, label: str, parent=None):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"{name}: group {group_id}, {label}")
        self.setStyleSheet(style.window_stylesheet())
        # A click outside of the note being written gives the keys back
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.left = side_bar("Steps", row)
        row.addWidget(line(vertical=True))
        self.pages = QStackedWidget()
        self.pages.setContentsMargins(*PAGE_MARGINS)
        row.addWidget(self.pages, stretch=1)
        self.notes = NotesPanel(note)
        row.addWidget(self.notes)
        row.addWidget(line(vertical=True))
        self.right = side_bar("Tools", row)
        self.foot = foot(self.right)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(row, stretch=1)
        self.resize(1300, 850)

        self.steps = QActionGroup(self)
        self.keys: list[tuple[str, str, list[QShortcut]]] = []  # of no button

        self.fit_action = button(self.right, "fit", "Zoom to fit", self.fit, "Z")
        self.clear_action = button(
            self.right, "clear-focus", "Clear selection", key="Esc"  # `_escape`
        )
        self.clear_action.triggered.connect(lambda _=False: self.clear_selection())
        self.select_action = button(
            self.right, "select-all", "Select all", self.select_all, "Ctrl+A"
        )

        self.notes_action = button(
            self.foot, "notes", "Notes", self.notes.setVisible, "N", on=False
        )
        self.help = ShortcutsCard(self, self.foot, self._listed)
        self.foot.addSeparator()
        self.steps.triggered.connect(lambda _: self.help.action.setChecked(False))

        for key, do in (
            ("Esc", self._escape),
            (QKeySequence.StandardKey.FullScreen, self._toggle_full_screen),
        ):
            QShortcut(QKeySequence(key), self).activated.connect(do)

        self._add_key("W", "Write a note", self._write)

    def _write(self) -> None:
        self.notes_action.setChecked(True)
        self.notes.write()

    def show_notes(self, notes: list[Note]) -> None:
        """
        Put `notes` in their panel. The first ones open it, if there is
        anything to read.
        """
        if self.notes.shown is None and any(note.by for note in notes):
            self.notes_action.setChecked(True)

        self.notes.show_notes(notes)

    def _add_step(self, symbol: str, title: str) -> QAction:
        """Add the next step at the left. Ctrl and its place in the order show it."""
        step = len(self.steps.actions())

        return button(
            self.left,
            symbol,
            title,
            lambda: self.show_step(step),
            f"Ctrl+{step + 1}",
            group=self.steps,
        )

    def _add_key(self, keys: str, title: str, *does: Callable) -> list[QShortcut]:
        """
        Add keys of no button (`keys`, as "Up, Down"), each with its own of
        `does`, or all with the same one. The card lists them while enabled.
        """
        shortcuts = []

        for index, key in enumerate(keys.split(", ")):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(does[min(index, len(does) - 1)])
            shortcuts.append(shortcut)

        self.keys.append((keys, title, shortcuts))

        return shortcuts

    def _listed(self) -> tuple[list, list, list]:
        """What the shortcuts card lists of the page shown."""
        keys = [(key, title) for key, title, on in self.keys if on[0].isEnabled()]

        return keys_of(self.left, self.right, self.foot), keys, self._mouse()

    def _escape(self) -> None:
        """Esc: put the shortcuts away, or else let go of what is selected."""
        if self.help.action.isChecked():
            self.help.action.setChecked(False)
        else:
            self.clear_selection()

    def _timer(self, delay_ms: int, then: Callable) -> QTimer:
        """A timer that does `then` once, `delay_ms` after its last start."""
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(delay_ms)
        timer.timeout.connect(then)

        return timer

    def _toggle_full_screen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.notes.save()
        self.closed.emit()
        super().closeEvent(event)
