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

from collections.abc import Iterable
from typing import Any, NamedTuple

from PySide6.QtCore import (
    QEvent,
    QItemSelection,
    QItemSelectionModel,
    QRect,
    QSize,
    Qt,
    Signal,
)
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
from .offers import Offer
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

# How far past the end of a name a click is still on it
LINK_PX = 8

# What a click does to the rows selected. `Current` is for Shift
Flag = QItemSelectionModel.SelectionFlag


class Heading(NamedTuple):
    """
    The `name` of a group of rows, what it is `about`, their `count`, and an
    `offer` of something to do with all of them.
    """

    name: str
    about: str = ""
    count: str = ""
    offer: None | Offer = None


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
    key of the row selected, or `several` with those of a few (Shift and Ctrl
    select more), and `opened` with the key of one after a double click or
    Return. `named` fires with the name of a heading clicked, if the names are
    `links`. While `searching`, what was folded shows too.

    A click on the name of a column sorts the rows under each heading by it, then
    the other way, then not at all; the headings stay in order, and blanks go
    last. A double click between two names fits the first to its longest text,
    and a name can be dragged to another place, but for the `frozen` ones: these
    stay first, and in view when the others scroll. The rows selected, what is
    folded, the sorting, the scroll, and how wide and where each column was left
    stay when the table is filled again, with the same columns or with others.
    """

    picked = Signal(object)
    several = Signal(list)
    opened = Signal(object)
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
        self._items: dict[Any, QTreeWidgetItem] = {}  # by the key of its row
        self._anchor: Any = None  # the key of the row that Shift starts from
        self._before: set[Any] = set()  # those selected when it was picked
        self._on_row = False  # whether the mouse last went down on one

        self.setObjectName("registryTable")  # no frame: it meets the bars' lines
        self.setIndentation(0)
        self.setExpandsOnDoubleClick(False)
        self.setSelectionMode(self.SelectionMode.ExtendedSelection)
        self.setHorizontalScrollMode(self.ScrollMode.ScrollPerPixel)
        self.setMouseTracking(True)
        header = self.header()
        header.setFont(self.font())  # a Mac has a smaller one
        header.setSectionsClickable(True)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.sectionClicked.connect(self._sort)
        header.sectionMoved.connect(self._moved)
        self.itemSelectionChanged.connect(self._picked)
        self.itemDoubleClicked.connect(lambda item, _: self._open(item))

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
        chosen, now = self.chosen(), self._key(self.currentItem())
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

        self._items = {row.key: item for item, row in zip(lines, self._shown)}

        if self.selected is not None:
            self.setCurrentItem(self._items.get(self.selected))
        else:
            self._mark(chosen)
            self.setCurrentItem(self._items.get(now), 0, Flag.NoUpdate)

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
        item = QTreeWidgetItem(["  ".join(filter(None, heading[:3]))])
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

    def _key(self, item: None | QTreeWidgetItem) -> Any:
        """The key of the row an item shows, `None` for a heading."""
        place = None if item is None else item.data(0, Qt.ItemDataRole.UserRole)

        return None if place is None else self._shown[place].key

    def _mark(self, keys: Iterable[Any]) -> None:
        """Select the rows of `keys`, and no others."""
        rows = QItemSelection()

        for key in self._items.keys() & keys:
            index = self.indexFromItem(self._items[key])
            rows.select(index, index)

        self.selectionModel().select(rows, Flag.ClearAndSelect | Flag.Rows)

    def selectionCommand(self, index, event=None):  # noqa: N802 (Qt's name)
        """What a click or a key does to the selection, if it is on a row."""
        if self._key(self.itemFromIndex(index)) is None:
            return Flag.NoUpdate

        return super().selectionCommand(index, event)

    def setSelection(self, rect, command) -> None:  # noqa: N802 (Qt's name)
        """
        Select the rows that a click, a key or a drag asks for, up to the one at
        the end of `rect`. Shift starts from the last row picked. Qt forgets it
        when the table is filled again, so its key is kept here.
        """
        key = self._key(self.itemAt(rect.bottomRight()))

        if self.state() != self.State.DragSelectingState:
            self._on_row = key is not None

            if key is not None and not command & Flag.Current:
                more = command and not command & Flag.Clear  # with Ctrl
                self._anchor, self._before = key, set(self.chosen() if more else ())
            elif self.selected is not None:
                self._anchor, self._before = self.selected, set()

        if key is None or not self._on_row:
            return

        unfolded = [
            one
            for one, item in self._items.items()
            if item.parent() is None or item.parent().isExpanded()
        ]
        self._anchor = self._anchor if self._anchor in unfolded else key
        first, last = sorted(map(unfolded.index, (self._anchor, key)))
        taken = set(unfolded[first : last + 1])

        if command & Flag.Select:
            self._mark(self._before | taken)
        elif command & Flag.Deselect and self._before - taken:  # one stays
            self._mark(self._before - taken)

    def chosen(self) -> list[Any]:
        """The keys of the rows selected, from the top."""
        selected = set(map(self._key, self.selectedItems()))

        return [key for key in self._items if key in selected]

    def _picked(self) -> None:
        keys = self.chosen()

        if len(keys) > 1:
            self.selected = None  # not one, which is said again if it is next
            self.several.emit(keys)
        elif keys and keys[0] != self.selected:
            self.selected = keys[0]
            self.picked.emit(keys[0])

    def _open(self, item: None | QTreeWidgetItem) -> None:
        if (key := self._key(item)) is not None:
            self.opened.emit(key)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._open(self.currentItem())
        else:
            super().keyPressEvent(event)

    def select(self, key: Any) -> None:
        """Select the row of `key`, if it is there, without saying so."""
        self.selected = key

        for heading, rows in self.groups:
            if heading is not None and any(row.key == key for row in rows):
                self.folded.discard(heading.name)

        self.blockSignals(True)
        self.clearSelection()
        self.blockSignals(False)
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

    def _heading_at(self, position) -> tuple[None | QTreeWidgetItem, str]:
        """
        The heading at a place of the view, and which of its links is there: its
        "name", its "offer", or neither.
        """
        item = self.itemAt(position)
        heading = self.heading_of(item)

        if heading is None:
            return None, ""

        long = self.fontMetrics().horizontalAdvance
        name = CELL_PADDING_PX + ARROW_PX + CELL_PADDING_PX

        if self.links and 0 <= position.x() - name < long(heading.name) + LINK_PX:
            return item, "name"

        if heading.offer is not None:
            left = self.viewport().width() - position.x() - self._count_px(heading)

            if 0 <= left < long(heading.offer.text):
                return item, "offer"

        return item, ""

    def _count_px(self, heading: Heading) -> int:
        """How far from the right end of a heading its offer ends."""
        long = self.fontMetrics().horizontalAdvance(heading.count)

        return CELL_PADDING_PX + long + 2 * CELL_PADDING_PX

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        dragged = self.state() == self.State.DragSelectingState  # over some row
        super().mouseReleaseEvent(event)

        if len(self.chosen()) == 1:  # it may be what is left of several
            self._picked()

        item, there = self._heading_at(event.position().toPoint())

        if item is None or dragged or event.button() != Qt.MouseButton.LeftButton:
            return

        heading = self.heading_of(item)

        if there == "name":
            self.named.emit(heading.name)
        elif there == "offer":
            heading.offer.do()
        else:
            item.setExpanded(not item.isExpanded())
            keep = self.folded.discard if item.isExpanded() else self.folded.add
            keep(heading.name)

    def viewportEvent(self, event) -> bool:  # noqa: N802 (Qt's name)
        if event.type() == QEvent.Type.MouseMove:
            _, there = self._heading_at(event.position().toPoint())
            shape = Qt.CursorShape
            self.viewport().setCursor(
                shape.PointingHandCursor if there else shape.ArrowCursor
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

        # From the left: the arrow, the name, what it is about. At the right,
        # the count, and before it what can be done
        room = row.adjusted(CELL_PADDING_PX, 0, -CELL_PADDING_PX, -1)
        top = room.y() + (room.height() - ARROW_PX) // 2
        arrow = colored_icon("unfolded" if item.isExpanded() else "folded", "computed")
        arrow.paint(painter, room.x(), top, ARROW_PX, ARROW_PX)
        room.setLeft(room.left() + ARROW_PX + CELL_PADDING_PX)
        painter.setPen(dim)
        painter.drawText(room, sides.AlignVCenter | sides.AlignRight, heading.count)

        if heading.offer is not None:
            before = room.adjusted(0, 0, CELL_PADDING_PX - self._count_px(heading), 0)
            right = sides.AlignVCenter | sides.AlignRight
            painter.setPen(text_color("info"))
            painter.drawText(before, right, heading.offer.text)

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
        """Up or down to a row in view, and never sideways."""
        above = index.parent()

        if above.isValid() and not self.isExpanded(above):
            return  # or that would unfold it

        bar = self.horizontalScrollBar()
        scrolled = bar.value()
        super().scrollTo(index, hint)
        bar.setValue(scrolled)

    def indexAt(self, position):  # noqa: N802 (Qt's name)
        """The cell at a place of the view, the frozen ones over the others."""
        index, scrolled = super().indexAt(position), self.header().offset()

        if index.isValid() and scrolled and 0 <= position.x() < self._frozen_px():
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
