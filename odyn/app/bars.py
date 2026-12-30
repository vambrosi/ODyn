"""
The bars of icon buttons of the windows, all built the same way, and the card
of their shortcuts.

A window has its pages, or the steps of its work, on a bar at the left, and
its tools on one at the right (`side_bar`), which can have a `foot`. A
`button` names what it does and its shortcut in its tooltip. A window with
shortcuts lists them on a card (`ShortcutsCard`), opened by the same button
and key in each.

The right hand is often on the mouse, so the keys used most are at the left
of the keyboard, near the bottom. The others are those anyone would try (the
arrows, Return, ?...).

**USAGE**
```python
tools = side_bar("Tools", row)
button(tools, "fit", "Zoom to fit", canvas.fit, "Z")
button(tools, "plots", "Show plots", plots.setVisible, "G", on=True)
button(foot(tools), "approve", "Approve", approve, "Ctrl+Return")
```
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QAction, QActionGroup, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from . import style
from .symbols import icon

# The gaps on the shortcuts card, between its two columns and between the keys
# and what the mouse does
COLUMN_GAP_PX = 26
MOUSE_GAP_PX = 6


def line(vertical: bool = False) -> QFrame:
    """A 1 px division in the window's line color (see `style`)."""
    frame = QFrame()
    frame.setObjectName("line")

    if vertical:
        frame.setFixedWidth(1)
    else:
        frame.setFixedHeight(1)

    return frame


def icon_bar(name: str, vertical: bool = False) -> QToolBar:
    """A bar of icons across the top of a window, or at a side (`vertical`)."""
    bar = QToolBar(name)
    bar.setMovable(False)
    bar.setIconSize(QSize(style.BAR_ICON_PX, style.BAR_ICON_PX))
    bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)

    if vertical:
        bar.setOrientation(Qt.Orientation.Vertical)

    return bar


def side_bar(name: str, row: QHBoxLayout) -> QToolBar:
    """A vertical bar of icons, in its own margins, added to `row`."""
    bar = icon_bar(name, vertical=True)
    holder = QWidget()
    column = QVBoxLayout(holder)
    column.setContentsMargins(*style.BAR_MARGINS)
    column.addWidget(bar)
    row.addWidget(holder)

    return bar


def foot(bar: QToolBar) -> QToolBar:
    """
    A bar at the foot of the side bar `bar`, under a line. In a window too
    short for both, the buttons of `bar` go into its menu, and these stay.
    """
    low = icon_bar(f"{bar.windowTitle()} (foot)", vertical=True)
    low.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    low.addSeparator()
    bar.parentWidget().layout().addWidget(low)

    return low


def native(key: str) -> str:
    """A shortcut as this system writes it (on a Mac, Ctrl+Z is ⌘Z)."""
    return QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText)


def tip(title: str, key: str = "") -> str:
    """The tooltip of what `title` names, with its shortcut."""
    return f"{title} ({native(key)})" if key else title


def button(
    bar: QToolBar,
    symbol: str | QIcon,
    title: str,
    then: None | Callable = None,
    key: str = "",
    on: None | bool = None,
    group: None | QActionGroup = None,
) -> QAction:
    """
    A button on `bar` that does `then`, with the icon `symbol`. Its `title`
    says in words what it does, and `key` is its shortcut (or several, as in
    "X, Backspace").

    - With `on`, it stays pressed until pressed again. It starts as `on`
      says, and `then` gets whether it is pressed.
    - In a `group`, one button is pressed at a time.
    - Without `then`, `key` is only named, and something else answers it.
    """
    action = QAction(icon(symbol) if isinstance(symbol, str) else symbol, title, bar)
    action.setToolTip(tip(title, key))
    action.setStatusTip(tip(title, key))
    action.setData(key)  # what `keys_of` lists

    if on is not None:
        action.setCheckable(True)
        action.setChecked(on)
        action.toggled.connect(then)
    elif then is not None:
        action.triggered.connect(lambda _=False: then())

    if group is not None:
        action.setCheckable(True)
        group.addAction(action)

    if key and then is not None:
        action.setShortcuts([QKeySequence(one) for one in key.split(", ")])

    bar.addAction(action)
    bar.widgetForAction(action).setFocusPolicy(Qt.FocusPolicy.NoFocus)

    return action


def keys_of(*bars: QToolBar) -> list[tuple[str, str]]:
    """The buttons of `bars` shown that have a key, as `(key, title)`."""
    actions = [action for bar in bars for action in bar.actions()]

    return [(a.data(), a.text()) for a in actions if a.isVisible() and a.data()]


class ShortcutsCard(QFrame):
    """
    The shortcuts of `window`, on a card over its middle, and the button on
    `bar` that shows them (`action`). The button again puts the card away, and
    so does a click on it.

    `listed()` gives what to list as the card opens, three lists of pairs:
    the buttons and the other keys, as `(key, title)`, and what the mouse
    does, as `(word, title)`.
    """

    def __init__(
        self,
        window: QWidget,
        bar: QToolBar,
        listed: Callable[[], tuple[list, list, list]],
    ):
        super().__init__(window)
        self.listed = listed
        self.action = button(bar, "help", "Shortcuts", self._show, "?", on=False)
        self.setObjectName("card")
        self.rows = QWidget()  # made again each time it opens
        title = QLabel("Shortcuts")
        title.setStyleSheet("font-weight: bold;")
        column = QVBoxLayout(self)
        column.setContentsMargins(18, 12, 18, 14)
        column.setSpacing(10)
        column.addWidget(title)
        column.addWidget(self.rows)
        window.installEventFilter(self)
        self.hide()

    def _show(self, on: bool) -> None:
        if on:
            self._fill(*self.listed())
            self._place()
            self.raise_()

        self.setVisible(on)

    def _fill(self, buttons: list, keys: list, mouse: list) -> None:
        """The buttons in one column, the keys and the mouse in another."""
        self.rows.setParent(None)
        self.rows = QWidget()
        self.layout().addWidget(self.rows)
        grid = QGridLayout(self.rows)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(5)
        grid.setColumnMinimumWidth(2, COLUMN_GAP_PX)
        grid.setRowMinimumHeight(len(keys), MOUSE_GAP_PX)

        for column, first, kind, entries in (
            (0, 0, "key", [(native(key), title) for key, title in buttons]),
            (3, 0, "key", [(native(key), title) for key, title in keys]),
            (3, len(keys) + 1, "", mouse),
        ):
            for row, (name, title) in enumerate(entries, start=first):
                label = QLabel(name)
                label.setObjectName(kind)
                grid.addWidget(label, row, column, Qt.AlignmentFlag.AlignLeft)
                grid.addWidget(QLabel(title), row, column + 1)

    def _place(self) -> None:
        self.adjustSize()
        middle = self.parentWidget().rect().center() - self.rect().center()
        self.move(max(middle.x(), 0), max(middle.y(), 0))

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt's name)
        if event.type() == QEvent.Type.Resize and self.isVisible():
            self._place()

        return False

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.action.setChecked(False)
