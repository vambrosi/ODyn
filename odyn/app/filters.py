"""
Filters on the rows of a table, by the values of its columns: a panel to pick
them from, and a line of buttons that say what was picked and take it off.

**USAGE**
```python
filters = Filters()
filters.changed.connect(show)
columns = {"Goal": lambda row: row["goal"]}  # what each says of a row
filters.offer(columns, ["Goal"], rows, button)
shown = [row for row in rows if filters.let(row, columns)]
```
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date
from typing import Any

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QToolBar,
    QWidget,
)

from ..utils import MONTHS
from .bars import line
from .models import blank, show, sort_key
from .symbols import colored_icon

BLANK, NOT_BLANK = "blank", "not blank"

# The panel: the columns, their values, and how tall both are
NAMES_PX, VALUES_PX, PANEL_HEIGHT_PX = 210, 270, 400
CHECK_PX = 18

Columns = Mapping[str, Callable[[Any], Any]]


class Filters(QToolBar):
    """
    The filters picked: a button for each column, which a click takes off. A row
    has to have one of the values picked in every column. `changed` fires as
    they do. (A tool bar has a menu for the buttons it has no room for.)
    """

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.picked: dict[str, list[str]] = {}  # the values, by column
        self.panel = Panel(self)
        self.setObjectName("filters")
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.hide()

    def offer(
        self, columns: Columns, first: Iterable[str], rows: Sequence, under: QWidget
    ) -> None:
        """
        Open the panel `under` something, at its right end if it is as wide. It
        has the `columns` that tell some of the `rows` apart, `first` ones first.
        """
        self.panel.fill(columns, first, rows)
        left = max(under.width() - self.panel.width(), 0)
        self.panel.move(under.mapToGlobal(QPoint(left, under.height())))
        self.panel.show()

    def values(self, name: str, columns: Columns, rows: Sequence) -> dict[str, int]:
        """
        The values of a column, and how many rows have each, of those that the
        other filters let in.
        """
        cell = columns[name]
        found = [cell(row) for row in rows if self.let(row, columns, but=name)]
        values = {_text(value): value for value in found}
        counts = Counter(map(_text, found))
        some = {}

        if counts[BLANK] and len(values) > 2:
            some[NOT_BLANK] = len(found) - counts[BLANK]

        in_order = sorted(values, key=lambda text: _place(values[text]))

        return some | {text: counts[text] for text in in_order}

    def let(self, row: Any, columns: Columns, but: str = "") -> bool:
        """Whether `row` has a value picked in each column (`but` for one)."""
        for name, wanted in self.picked.items():
            if name == but or name not in columns:
                continue

            text = _text(columns[name](row))

            if text not in wanted and (text == BLANK or NOT_BLANK not in wanted):
                return False

        return True

    def toggle(self, name: str, text: str) -> None:
        """Pick a value of a column, or no longer."""
        wanted = list(self.picked.get(name, ()))
        (wanted.remove if text in wanted else wanted.append)(text)
        self._show(self.picked | {name: wanted})

    def pick(self, name: str, values: list) -> None:
        """Pick these values of a column, and no others."""
        self._show(self.picked | {name: [_text(value) for value in values]})

    def take_off(self, *names: str) -> None:
        """Take off the filters of the columns `names`, or all of them."""
        if self.picked:  # else nothing changes
            self._show(self.picked | dict.fromkeys(names or self.picked, []))

    def _show(self, picked: dict[str, list[str]]) -> None:
        self.picked = {name: wanted for name, wanted in picked.items() if wanted}
        self.clear()

        for name, wanted in self.picked.items():
            button = self.addAction(f"{name}: {' or '.join(wanted)}  ×")
            button.setToolTip("Remove filter")
            button.triggered.connect(lambda _, name=name: self.take_off(name))

        self.setVisible(bool(self.picked))
        self.changed.emit()


class Panel(QFrame):
    """
    The columns at the left, and at the right the values of the one selected, to
    check. What is checked applies at once, and the panel stays until a click
    out of it. (Menus inside of a menu take a moment to open.)
    """

    def __init__(self, filters: Filters):
        super().__init__(filters, Qt.WindowType.Popup)
        self.filters = filters
        self.columns: Columns = {}
        self.rows: Sequence = ()
        self.names, self.values = QListWidget(), QListWidget()
        self.names.currentItemChanged.connect(self._show_values)
        self.values.setIconSize(QSize(CHECK_PX, CHECK_PX))
        self.values.itemClicked.connect(self._pick)
        self.setObjectName("card")
        self.setAttribute(Qt.WidgetAttribute.WA_NoMouseReplay)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)

        for part, wide in ((self.names, NAMES_PX), (self.values, VALUES_PX)):
            part.setObjectName("offered")
            part.setFixedSize(wide, PANEL_HEIGHT_PX)
            part.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        layout.addWidget(self.names)
        layout.addWidget(line(vertical=True))
        layout.addWidget(self.values)
        self.adjustSize()

    def fill(self, columns: Columns, first: Iterable[str], rows: Sequence) -> None:
        """The columns that tell rows apart, with the one seen last selected."""
        self.columns, self.rows = columns, rows
        told = [
            name
            for name, cell in columns.items()
            if len({_text(cell(row)) for row in rows}) > 1
        ]
        names = [name for name in first if name in told]
        names += [name for name in told if name not in names]
        last = self._named()
        self.names.clear()
        self.names.addItems(names)
        self.names.setCurrentRow(names.index(last) if last in names else 0)

    def _named(self) -> str:
        item = self.names.currentItem()

        return "" if item is None else item.text()

    def _show_values(self, *_) -> None:
        self.values.clear()
        name = self._named()
        found = self.filters.values(name, self.columns, self.rows) if name else {}

        for text, count in found.items():
            item = QListWidgetItem(f"{text} ({count})", self.values)
            item.setData(Qt.ItemDataRole.UserRole, text)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            item.setToolTip(text)

        self._mark()

    def _pick(self, item: QListWidgetItem) -> None:
        self.filters.toggle(self._named(), item.data(Qt.ItemDataRole.UserRole))
        self._mark()

    def _mark(self) -> None:
        """Check the values picked, and mark the columns that have any."""
        picked = self.filters.picked
        marks = {
            True: colored_icon("checked", "info"),
            False: colored_icon("unchecked", "computed", filled=False),
        }

        for n in range(self.names.count()):
            item = self.names.item(n)
            font = item.font()
            font.setBold(item.text() in picked)
            item.setFont(font)

        for n in range(self.values.count()):
            item = self.values.item(n)
            on = item.data(Qt.ItemDataRole.UserRole) in picked.get(self._named(), ())
            item.setIcon(marks[on])
            item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, "picked" * on)


def _text(value: Any) -> str:
    """A value as it is offered: a day by its month."""
    if isinstance(value, date) and not blank(value):
        return f"{MONTHS[value.month - 1]} {value.year}"

    return " ".join(show(value).split()) or BLANK


def _place(value: Any) -> tuple:
    """Where a value goes in its list: the last month first, and blanks last."""
    if isinstance(value, date) and not blank(value):
        return (0, -value.toordinal())

    return (_text(value) == BLANK, *sort_key(value))
