"""
A table with its rows under headings (experiments under their mouse, say).

**USAGE**
```python
table = GroupedTable()
table.picked.connect(show)  # the key of the row selected
rows = [Row(12, {"Day": date(2026, 11, 12), "Goal": "deep"})]
table.fill(["Day", "Goal"], [(Heading("m301", "Thy1-GCaMP, M", "1 day"), rows)])
```
"""

from __future__ import annotations

import datetime as dt

from typing import Any, NamedTuple

from PySide6.QtCore import QEvent, QRect, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QIcon, QPainter
from PySide6.QtWidgets import (
    QHeaderView,
    QStyle,
    QStyleOptionViewItem,
    QTreeWidget,
    QTreeWidgetItem,
)

from ..utils import show_day
from .models import HEADER_PADDING_PX, blank, show, sort_key
from .style import CELL_PADDING_PX, TABLE_ROW_PX, text_color, window_colors
from .symbols import colored_icon

# How wide the texts of a column can be at first: the few longer than most are
# cut, unless they are short. And how wide after a double click
SHORT_TEXT_PX, MAX_TEXT_PX, LONG_TEXT_PX = 140, 200, 500

# The room a text needs in its cell: the padding, and what is lost in rounding
TEXT_ROOM_PX = 2 * CELL_PADDING_PX + 2

# The last column takes the room left, if there is this much. With less, one has
# to scroll to it, so it is as wide as its texts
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
    A row: its `key` (what `picked` says), its `cells` by column, and a `Mark`
    for those that have one.
    """

    key: Any
    cells: dict[str, Any]
    marks: dict[str, Mark] = {}


class GroupedTable(QTreeWidget):
    """
    Rows of values under headings, which a click folds. `picked` fires with the
    key of the row selected, and `named` with the name of a heading clicked, if
    the names are `links`. While `searching`, what was folded shows too.

    A click on the name of a column sorts the rows under each heading by it, then
    the other way, then not at all; the headings stay in order, and blanks go
    last. A double click between two names fits the first to its longest text,
    and a name can be dragged to another place, but for the `frozen` ones: these
    stay first, and in view when the others scroll. The row selected, what is
    folded, the sorting, the scroll, and how wide and where each column was left
    stay when the table is filled again, with the same columns or with others.
    """

    picked = Signal(object)
    named = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.columns: list[str] = []  # as shown
        self.groups: list[tuple[None | Heading, list[Row]]] = []
        self.links = self.searching = False
        self.frozen = 0  # how many columns
        self.selected: Any = None  # a key, still known while no row has it
        self.folded: set[str] = set()  # by name
        self.sorted_by: None | tuple[str, bool] = None  # a column, whether down
        self.widths: dict[str, int] = {}  # of the columns shown so far, by name
        self.places: list[str] = []  # the columns, as last dragged
        self._shown: list[Row] = []  # an item has the place of its row in it

        self.setObjectName("registryTable")  # no frame: it meets the bars' lines
        self.setIndentation(0)
        self.setExpandsOnDoubleClick(False)
        self.setHorizontalScrollMode(self.ScrollMode.ScrollPerPixel)
        self.setMouseTracking(True)
        header = self.header()
        header.setFont(self.font())  # a Mac has a smaller one
        header.setSectionsClickable(True)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.sectionClicked.connect(self._sort)
        header.sectionMoved.connect(self._moved)
        self.currentItemChanged.connect(self._picked)

        # The names of the frozen columns, over the others while they scroll
        names = self.names = QHeaderView(Qt.Orientation.Horizontal, self)
        names.setObjectName("frozen")
        names.setModel(self.model())
        names.setFont(self.font())
        names.setDefaultAlignment(header.defaultAlignment())
        names.setSectionsClickable(True)
        names.sectionClicked.connect(self._sort)
        names.sectionHandleDoubleClicked.connect(self.resizeColumnToContents)
        names.sectionResized.connect(lambda n, _, wide: self.setColumnWidth(n, wide))
        names.hide()
        header.sectionResized.connect(self._freeze)

    def fill(self, columns: list[str], groups: list) -> None:
        """Show `groups`: `(heading, rows)` each, or `(None, rows)`."""
        columns = self._placed(columns)
        again = sorted(columns) == sorted(self.columns)
        bars = self.verticalScrollBar(), self.horizontalScrollBar()
        scrolled = [bar.value() for bar in bars]
        self._keep_widths()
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

        for n in range(len(columns)):  # they are in their places already
            self.header().moveSection(self.header().visualIndex(n), n)

        self.addTopLevelItems(tops)

        for item in tops:
            if (heading := self.heading_of(item)) is not None:
                item.setFirstColumnSpanned(True)
                item.setExpanded(self.searching or heading.name not in self.folded)

        for item, row in zip(lines, self._shown):
            if row.key == self.selected:
                self.setCurrentItem(item)

        self.blockSignals(False)
        name, down = self.sorted_by or (None, False)
        order = Qt.SortOrder.DescendingOrder if down else Qt.SortOrder.AscendingOrder

        for header in (self.header(), self.names):
            header.setSortIndicatorShown(name in columns)

            if name in columns:
                header.setSortIndicator(columns.index(name), order)

        self._fit()

        if again:
            for bar, value in zip(bars, scrolled):
                bar.setValue(value)
        else:
            self.horizontalScrollBar().setValue(0)
            self.scrollTo(self.currentIndex())

    def _heading(self, heading: Heading) -> QTreeWidgetItem:
        """A line for `heading`, which `drawRow` draws."""
        item = QTreeWidgetItem(["  ".join(filter(None, heading))])
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)

        for column in range(len(self.columns)):  # else Qt works out each cell's
            item.setSizeHint(column, HEADING_SIZE)

        return item

    def _row(self, row: Row) -> QTreeWidgetItem:
        """A line for `row`."""
        values = [row.cells[name] for name in self.columns]
        texts = [_line(value) for value in values]
        item = QTreeWidgetItem(texts)
        item.setData(0, Qt.ItemDataRole.UserRole, len(self._shown))
        self._shown.append(row)

        for column, value in enumerate(values):
            item.setSizeHint(column, ROW_SIZE)

            if len(texts[column]) > 20:
                item.setToolTip(column, show(value))

        for name, mark in row.marks.items():
            item.setIcon(self.columns.index(name), mark.icon)
            item.setForeground(self.columns.index(name), QBrush(mark.color))

        return item

    def _arranged(self, rows: list[Row]) -> list[Row]:
        """`rows` in the order picked, if one was."""
        if self.sorted_by is None or self.sorted_by[0] not in self.columns:
            return rows

        name, down = self.sorted_by
        filled = [row for row in rows if not blank(row.cells[name])]
        filled.sort(key=lambda row: sort_key(row.cells[name]), reverse=down)

        return filled + [row for row in rows if blank(row.cells[name])]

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
        self.scrollTo(self.currentIndex())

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

            if self.header().offset():
                self._draw_frozen(painter, option, index)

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
    # The frozen columns: drawn again over what is scrolled under them
    # ----------------------------------------------------------------- #

    def _frozen_px(self) -> int:
        return sum(self.columnWidth(column) for column in range(self.frozen))

    def _freeze(self, *_) -> None:
        """The names of the frozen columns in their places, once scrolled."""
        header = self.header()
        self.names.setHidden(not (self.frozen and header.offset()))

        for column in range(self.frozen):
            self.names.resizeSection(column, self.columnWidth(column))

        size = QSize(self._frozen_px() + 1, header.height())  # and a line
        self.names.setGeometry(QRect(header.pos(), size))

    def _draw_frozen(self, painter: QPainter, option, index) -> None:
        """The frozen cells of a row, over what is under them, and a line."""
        cell, line = QStyleOptionViewItem(option), QColor(window_colors()["line"])
        left, y, high = 0, option.rect.y(), option.rect.height()
        painter.fillRect(0, y, self._frozen_px(), high, self.palette().base())
        painter.fillRect(self._frozen_px(), y, 1, high, line)

        if self.selectionModel().isSelected(index):
            cell.state |= QStyle.StateFlag.State_Selected

        for column in range(self.frozen):
            cell.rect = QRect(left, y, self.columnWidth(column), high)
            left += cell.rect.width()
            self.itemDelegate().paint(painter, cell, index.siblingAtColumn(column))

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802 (Qt's name)
        super().scrollContentsBy(dx, dy)

        if dx:  # what is frozen has moved with the rest
            self.viewport().update()
            self._freeze()

    def scrollTo(self, index, hint=QTreeWidget.ScrollHint.EnsureVisible):  # noqa: N802
        """Up or down to a row, and never sideways."""
        bar = self.horizontalScrollBar()
        scrolled = bar.value()
        super().scrollTo(index, hint)
        bar.setValue(scrolled)

    def indexAt(self, position):  # noqa: N802 (Qt's name)
        """The cell at a place of the view, the frozen ones over the others."""
        index, scrolled = super().indexAt(position), self.header().offset()

        if index.isValid() and scrolled and position.x() < self._frozen_px():
            at_rest = self.header().logicalIndexAt(position.x() - scrolled)
            index = index.siblingAtColumn(at_rest)

        return index

    # ----------------------------------------------------------------- #
    # The columns
    # ----------------------------------------------------------------- #

    def _placed(self, columns: list[str]) -> list[str]:
        """
        `columns` as they were last dragged. One that was not there then goes
        after the one before it.
        """
        placed = [name for name in self.places if name in columns]

        for n, name in enumerate(columns):
            if name not in placed:
                placed.insert(placed.index(columns[n - 1]) + 1 if n else 0, name)

        return placed

    def _moved(self, _column: int, old: int, new: int) -> None:
        if self.signalsBlocked():  # not dragged
            return

        if min(old, new) < self.frozen:
            self.blockSignals(True)
            self.header().moveSection(new, old)
            self.blockSignals(False)

        seen = map(self.header().logicalIndex, range(len(self.columns)))
        self.places = [self.columns[column] for column in seen]

    def _keep_widths(self) -> None:
        """Remember how wide each column was left, but for the one stretched."""
        last = self.header().logicalIndex(len(self.columns) - 1)

        for column, name in enumerate(self.columns):
            if name in self.widths and column != last:
                self.widths[name] = self.columnWidth(column)

    def _fit(self) -> None:
        """Each column as wide as it was left, or as it is at first."""
        last = len(self.columns) - 1
        self.header().setStretchLastSection(False)

        for column in range(last):
            self.setColumnWidth(column, self._first_width(self.columns[column]))

        others = sum(self.columnWidth(column) for column in range(last))
        fits = others + LAST_COLUMN_PX <= self.viewport().width()
        least = LAST_COLUMN_PX if fits else self.sizeHintForColumn(last)
        self.setColumnWidth(last, least)
        self.header().setStretchLastSection(True)

    def _first_width(self, name: str) -> int:
        """As a column was left, or enough for most of its texts."""
        if name not in self.widths:
            texts = self._texts(name)
            most = max(texts[len(texts) * 9 // 10], min(texts[-1], SHORT_TEXT_PX))
            width = self._width(name, min(most, MAX_TEXT_PX))

            if self.searching or not texts[-1]:  # more may come
                return width

            self.widths[name] = width

        return self.widths[name]

    def _texts(self, name: str) -> list[int]:
        """How wide the texts of a column are, from the shortest."""
        metrics = self.fontMetrics()

        return sorted(
            metrics.horizontalAdvance(_line(row.cells[name]))
            for row in self._shown
            if not blank(row.cells[name])
        ) or [0]

    def _width(self, name: str, text: int) -> int:
        """How wide a column is for its `name` and a `text` of so many px."""
        named = self.header().fontMetrics().horizontalAdvance(name)

        return max(text + TEXT_ROOM_PX, named + HEADER_PADDING_PX)

    def sizeHintForColumn(self, column: int) -> int:  # noqa: N802 (Qt's name)
        """As wide as the longest text of a column, for a double click."""
        name = self.columns[column]

        return self._width(name, min(self._texts(name)[-1], LONG_TEXT_PX))


def _line(value: Any) -> str:
    """A value as text, on one line, and a day as "Nov 12"."""
    text = show_day(value) if isinstance(value, dt.date) else show(value)

    return " ".join(text.split())
