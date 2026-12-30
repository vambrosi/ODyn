"""
A table with its rows under headings (experiments under their mouse, say).

**USAGE**
```python
table = GroupedTable()
table.picked.connect(show)  # the key of the row selected
rows = [Row(12, [date(2026, 11, 12), "deep"])]
table.fill(["Day", "Goal"], [(Heading("m301", "Thy1-GCaMP, M", "1 day"), rows)])
```
"""

from __future__ import annotations

import datetime as dt

from typing import Any, NamedTuple

from PySide6.QtCore import QEvent, QRect, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QIcon, QPainter
from PySide6.QtWidgets import QHeaderView, QTreeWidget, QTreeWidgetItem

from ..utils import show_day
from .models import HEADER_PADDING_PX, blank, show, sort_key
from .style import CELL_PADDING_PX, TABLE_ROW_PX, text_color, window_colors
from .symbols import colored_icon

# How wide the texts of a column can be: the few longer than most are cut, unless
# they are short. The last column takes the room left, or this
SHORT_TEXT_PX, MAX_TEXT_PX = 100, 200
LAST_COLUMN_PX = 120

HEADING_SIZE, ROW_SIZE = QSize(0, 37), QSize(0, TABLE_ROW_PX)
ARROW_PX = 20


class Heading(NamedTuple):
    """The `name` of a group of rows, what it is `about`, and their `count`."""

    name: str
    about: str = ""
    count: str = ""


class Mark(NamedTuple):
    """How to make a cell stand out: an icon before its text, and a color."""

    icon: QIcon
    color: QColor


class Row(NamedTuple):
    """
    A row: its `key` (what `picked` says), its `cells`, one for each column, and
    a `Mark` for those that have one, by column.
    """

    key: Any
    cells: list[Any]
    marks: dict[int, Mark] = {}


class GroupedTable(QTreeWidget):
    """
    Rows of values under headings, which a click folds. `picked` fires with the
    key of the row selected, and `named` with the name of a heading clicked, if
    the names are `links`.

    A click on the name of a column sorts the rows under each heading by it, then
    the other way, then not at all; the headings stay in order, and blanks go
    last. The row selected, what is folded, the sorting and the scroll stay when
    the table is filled again.
    """

    picked = Signal(object)
    named = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.columns: list[str] = []
        self.groups: list[tuple[None | Heading, list[Row]]] = []
        self.links = False
        self.selected: Any = None  # a key, still known while no row has it
        self.folded: set[str] = set()  # by name
        self.sorted_by: None | tuple[str, bool] = None  # a column, whether down
        self._shown: list[Row] = []  # an item has the place of its row in it
        self._fitted: set[str] = set()  # the columns as wide as their texts

        self.setObjectName("registryTable")  # no frame: it meets the bars' lines
        self.setIndentation(0)
        self.setExpandsOnDoubleClick(False)
        self.setHorizontalScrollMode(self.ScrollMode.ScrollPerPixel)
        self.setMouseTracking(True)
        header = self.header()
        header.setFont(self.font())  # a Mac has a smaller one
        header.setSectionsClickable(True)
        header.setStretchLastSection(True)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.sectionClicked.connect(self._sort)
        self.currentItemChanged.connect(self._picked)

    def fill(self, columns: list[str], groups: list, unfold: bool = False) -> None:
        """
        Show `groups`, `(heading, rows)` each, or rows with no heading (`None`).
        `unfold` shows the rows under every heading, for a search.
        """
        again = columns == self.columns
        scroll = self.verticalScrollBar().value()
        self.columns, self.groups = columns, groups
        self._shown = []
        lines, tops = [], []  # an item for each row, and what goes in the table

        for heading, rows in groups:
            under = [self._row(row) for row in self._arranged(rows)]
            lines += under

            if heading is None:
                tops += under
            else:
                tops.append(self._heading(heading))
                tops[-1].addChildren(under)

        self.blockSignals(True)
        self.clear()
        self.setColumnCount(len(columns))
        self.setHeaderLabels(columns)
        self.addTopLevelItems(tops)

        for item in tops:
            if (heading := self.heading_of(item)) is not None:
                item.setFirstColumnSpanned(True)
                item.setExpanded(unfold or heading.name not in self.folded)

        for item, row in zip(lines, self._shown):
            if row.key == self.selected:
                self.setCurrentItem(item)

        self.blockSignals(False)
        name, down = self.sorted_by or (None, False)
        order = Qt.SortOrder.DescendingOrder if down else Qt.SortOrder.AscendingOrder
        self.header().setSortIndicatorShown(name in columns)

        if name in columns:
            self.header().setSortIndicator(columns.index(name), order)

        self._fit(again)

        if again:
            self.verticalScrollBar().setValue(scroll)
        else:
            self.scrollToItem(self.currentItem())

    def _heading(self, heading: Heading) -> QTreeWidgetItem:
        """A line for `heading`, which `drawRow` draws."""
        item = QTreeWidgetItem(["  ".join(filter(None, heading))])
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)

        for column in range(len(self.columns)):  # else Qt works out each cell's
            item.setSizeHint(column, HEADING_SIZE)

        return item

    def _row(self, row: Row) -> QTreeWidgetItem:
        """A line for `row`."""
        texts = [_line(value) for value in row.cells]
        item = QTreeWidgetItem(texts)
        item.setData(0, Qt.ItemDataRole.UserRole, len(self._shown))
        self._shown.append(row)

        for column, value in enumerate(row.cells):
            item.setSizeHint(column, ROW_SIZE)

            if len(texts[column]) > 20:
                item.setToolTip(column, show(value))

        for column, mark in row.marks.items():
            item.setIcon(column, mark.icon)
            item.setForeground(column, QBrush(mark.color))

        return item

    def _arranged(self, rows: list[Row]) -> list[Row]:
        """`rows` in the order picked, if one was."""
        if self.sorted_by is None or self.sorted_by[0] not in self.columns:
            return rows

        name, down = self.sorted_by
        column = self.columns.index(name)
        filled = [row for row in rows if not blank(row.cells[column])]
        filled.sort(key=lambda row: sort_key(row.cells[column]), reverse=down)

        return filled + [row for row in rows if blank(row.cells[column])]

    def _sort(self, section: int) -> None:
        name = self.columns[section]

        if self.sorted_by == (name, False):
            self.sorted_by = name, True
        else:
            self.sorted_by = None if self.sorted_by == (name, True) else (name, False)

        self.fill(self.columns, self.groups)

    def heading_of(self, item: None | QTreeWidgetItem) -> None | Heading:
        """The heading an item shows, `None` for a row."""
        if item is None or item.data(0, Qt.ItemDataRole.UserRole) is not None:
            return None

        return self.groups[self.indexOfTopLevelItem(item)][0]

    def _picked(self, item: None | QTreeWidgetItem) -> None:
        if item is None or self.heading_of(item) is not None:
            return

        row = self._shown[item.data(0, Qt.ItemDataRole.UserRole)]

        if row.key != self.selected:
            self.selected = row.key
            self.picked.emit(row.key)

    def select(self, key: Any) -> None:
        """Select the row of `key`, if it is shown, without saying so."""
        self.selected = key
        self.fill(self.columns, self.groups)

    # ----------------------------------------------------------------- #
    # The headings: drawn across the columns, folded and followed here
    # ----------------------------------------------------------------- #

    def moveCursor(self, action, modifiers):  # noqa: N802 (Qt's name)
        """Where a key leads, past the headings."""
        index = super().moveCursor(action, modifiers)
        up = action in (self.CursorAction.MoveUp, self.CursorAction.MovePageUp)

        while index.isValid() and self.heading_of(self.itemFromIndex(index)):
            index = self.indexAbove(index) if up else self.indexBelow(index)

        return index if index.isValid() else self.currentIndex()

    def _named_at(self, position) -> tuple[None | QTreeWidgetItem, bool]:
        """The heading at a place of the view, and whether its name is there."""
        item = self.itemAt(position)
        heading = self.heading_of(item)

        if heading is None:
            return None, False

        start = CELL_PADDING_PX + ARROW_PX + CELL_PADDING_PX
        long = self.fontMetrics().horizontalAdvance(heading.name) + CELL_PADDING_PX

        return item, self.links and start <= position.x() < start + long

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        super().mouseReleaseEvent(event)
        item, named = self._named_at(event.position().toPoint())

        if item is None or event.button() != Qt.MouseButton.LeftButton:
            return

        name = self.heading_of(item).name

        if named:
            self.named.emit(name)
            return

        item.setExpanded(not item.isExpanded())
        keep = self.folded.discard if item.isExpanded() else self.folded.add
        keep(name)

    def viewportEvent(self, event) -> bool:  # noqa: N802 (Qt's name)
        if event.type() == QEvent.Type.MouseMove:
            _, named = self._named_at(event.position().toPoint())
            shape = Qt.CursorShape
            self.viewport().setCursor(
                shape.PointingHandCursor if named else shape.ArrowCursor
            )

        return super().viewportEvent(event)

    def drawRow(self, painter: QPainter, option, index) -> None:  # noqa: N802
        item = self.itemFromIndex(index)
        heading = self.heading_of(item)

        if heading is None:
            super().drawRow(painter, option, index)
            return

        colors, sides = window_colors(), Qt.AlignmentFlag
        dim, name = text_color("computed"), self.palette().text().color()
        name = text_color("info") if self.links else name
        bold = QFont(painter.font())
        bold.setWeight(QFont.Weight.DemiBold)
        row = QRect(0, option.rect.y(), self.viewport().width(), option.rect.height())
        painter.save()
        painter.fillRect(row, QColor(colors["band"]))
        painter.fillRect(
            row.adjusted(0, row.height() - 1, 0, 0), QColor(colors["rule"])
        )

        # From the left: the arrow, the name, and what it is about. The count is
        # at the right
        room = row.adjusted(CELL_PADDING_PX, 0, -CELL_PADDING_PX, -1)
        top = room.y() + (room.height() - ARROW_PX) // 2
        arrow = colored_icon("unfolded" if item.isExpanded() else "folded", "computed")
        arrow.paint(painter, room.x(), top, ARROW_PX, ARROW_PX)
        room.setLeft(room.left() + ARROW_PX + CELL_PADDING_PX)
        painter.setPen(dim)
        painter.drawText(room, sides.AlignVCenter | sides.AlignRight, heading.count)

        for text, font, color in (
            (heading.name, bold, name),
            (heading.about, painter.font(), dim),
        ):
            painter.setFont(font)
            painter.setPen(color)
            painter.drawText(room, sides.AlignVCenter | sides.AlignLeft, text)
            long = painter.fontMetrics().horizontalAdvance(text)
            room.setLeft(room.left() + long + CELL_PADDING_PX)

        painter.restore()

    # ----------------------------------------------------------------- #
    # The columns
    # ----------------------------------------------------------------- #

    def _fit(self, again: bool) -> None:
        """
        Each column as wide as most of its texts, and as its name. Those fitted
        before stay as they are, dragged or not, when filled `again`.
        """
        texts, names = self.fontMetrics(), self.header().fontMetrics()
        self._fitted = self._fitted if again else set()

        for column, name in enumerate(self.columns):
            if name in self._fitted:
                continue

            widths = sorted(
                texts.horizontalAdvance(_line(row.cells[column]))
                for row in self._shown
                if not blank(row.cells[column])
            ) or [0]
            most = max(widths[len(widths) * 9 // 10], min(widths[-1], SHORT_TEXT_PX))
            width = min(most, MAX_TEXT_PX) + 2 * CELL_PADDING_PX + 2
            width = LAST_COLUMN_PX if name == self.columns[-1] else width
            named = names.horizontalAdvance(name) + HEADER_PADDING_PX
            self.setColumnWidth(column, max(width, named))
            self._fitted |= {name} if widths[-1] else set()


def _line(value: Any) -> str:
    """A value as text, on one line, and a day as "Nov 12"."""
    text = show_day(value) if isinstance(value, dt.date) else show(value)

    return " ".join(text.split())
