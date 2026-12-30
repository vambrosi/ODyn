"""
Filters on the rows of a table, by the values of its columns: a menu to pick
them from, and a line of buttons that say what was picked and take it off.

**USAGE**
```python
filters = Filters()
filters.changed.connect(show)
columns = {"Goal": lambda row: row["goal"]}  # what each says of a row
filters.menu(columns, ["Goal"], rows).popup(QCursor.pos())
shown = [row for row in rows if filters.let(row, columns)]
```
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QMenu, QToolBar

from ..utils import MONTHS
from .models import blank, show, sort_key

# A column with more values than these only offers whether there is one
MOST_VALUES = 15
BLANK, NOT_BLANK = "blank", "not blank"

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
        self.setObjectName("filters")
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.hide()

    def menu(self, columns: Columns, first: Iterable[str], rows: Sequence) -> QMenu:
        """
        The `columns` that tell some of the `rows` apart, those not in `first`
        in a menu of their own. Each has its values, and how many rows have
        them, of those that the other filters let in.
        """
        menu, first = QMenu(self), set(first)
        menu.aboutToHide.connect(menu.deleteLater)
        others = QMenu("Other fields", menu)

        for name, cell in columns.items():
            found = [cell(row) for row in rows if self.let(row, columns, but=name)]
            values = {_text(value): value for value in found}
            counts = Counter(map(_text, found))

            if len(counts) > MOST_VALUES:
                some = len(found) - counts[BLANK]
                counts = +Counter({NOT_BLANK: some, BLANK: counts[BLANK]})

            if len(counts) < 2 and name not in self.picked:
                continue

            under = (menu if name in first else others).addMenu(name)

            for text in sorted(counts, key=lambda one: _place(values.get(one, one))):
                pick = under.addAction(f"{text} ({counts[text]})")
                pick.setCheckable(True)
                pick.setChecked(text in self.picked.get(name, ()))
                pick.triggered.connect(lambda _, a=name, b=text: self.toggle(a, b))

        if not others.isEmpty():
            menu.addSeparator()
            menu.addMenu(others)

        return menu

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


def _text(value: Any) -> str:
    """A value as it is offered: a day by its month."""
    if isinstance(value, date) and not blank(value):
        return f"{MONTHS[value.month - 1]} {value.year}"

    return " ".join(show(value).split()) or BLANK


def _place(value: Any) -> tuple:
    """Where a value goes in its menu: the last month first, and blanks last."""
    if isinstance(value, date) and not blank(value):
        return (0, -value.toordinal())

    return (_text(value) == BLANK, *sort_key(value))
