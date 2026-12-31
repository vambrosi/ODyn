"""
The Experiments page, offscreen: the table with its headings, the card that
reads and writes notes and fields, and what happens to what was typed.
"""

import os
import time

from datetime import date
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Needs Qt and the system libraries it loads: skipped where either is missing
try:
    from PySide6.QtCore import QEventLoop, QPoint, QRect, QSize, Qt
    from PySide6.QtGui import QMouseEvent, QTextDocumentFragment
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import (
        QApplication,
        QProxyStyle,
        QStyle,
        QStyleOptionViewItem,
    )

except ImportError as error:  # a missing library, not a missing module
    pytest.skip(f"Qt cannot load here: {error}", allow_module_level=True)

from generate_data import some_recordings  # noqa: E402

from odyn import Database  # noqa: E402
from odyn.app.card import TITLES  # noqa: E402
from odyn.app.context import Context  # noqa: E402
from odyn.app.grouped import GroupedTable, Heading, Row  # noqa: E402
from odyn.app.offers import Offer  # noqa: E402
from odyn.app.pane_experiments import ExperimentsPane  # noqa: E402
from odyn.app.pane_session import TIMING_KEYS  # noqa: E402
from odyn.app.qc_board import QcBoard  # noqa: E402
from odyn.app.style import window_stylesheet  # noqa: E402
from odyn.app.worker import DatabaseWorker  # noqa: E402
from odyn.browse import pipelines  # noqa: E402
from odyn.utils import show_day  # noqa: E402

E1, E2, OTHER = ("experiment", 1), ("experiment", 2), ("experiment", 3)
STACK = ("zstack", 2)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait_until(condition, seconds: float = 20) -> None:
    """Spin the event loop until `condition()` holds."""
    deadline = time.monotonic() + seconds

    while not condition():
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        assert time.monotonic() < deadline


@pytest.fixture
def page(app, tmp_path):
    """The page of a database with some notes, as ben."""
    db = some_recordings(tmp_path)

    for target, values in (
        ("experiment", {"note": "PMT off\nduring acq 81\n", "flag": True}),
        ("experiment", {"goal": "deep cells", "pmt_gain": 20, "laser_power_920": 30}),
        ("session", {"note": "pupil covered", "goal": "before and after ket"}),
    ):
        db.add_annotations(target_type=target, target_id=1, values=values)

    worker = DatabaseWorker(tmp_path, None, user="ben")
    opened = []
    worker.opened.connect(lambda: opened.append(True))
    worker.start()
    wait_until(lambda: opened)
    context = Context(worker, tmp_path, tmp_path / "drafts")
    page = ExperimentsPane(context, QcBoard(context))
    page.counts = []
    page.counted.connect(page.counts.append)
    page.resize(1400, 900)
    page.show()
    settle(page)

    yield page

    worker.stop()


def settle(page) -> None:
    """Wait for the database, and for the card to have read who wrote what."""
    wait_until(lambda: not (page.context.pending or page.card.reading.isActive()))


def pick(page, key) -> None:
    """Select a row, as a click does."""
    table = page.table
    rows = [item for item in lines(table) if table.heading_of(item) is None]
    keys = [row.key for row in table._shown]
    table.setCurrentItem(rows[keys.index(key)])
    settle(page)


def lines(table) -> list:
    """The items of a table from the top, headings included."""
    found = []

    for i in range(table.topLevelItemCount()):
        heading = table.topLevelItem(i)
        found += [heading, *(heading.child(j) for j in range(heading.childCount()))]

    return found


def shown(table) -> list[Heading | list[str]]:
    """The headings of a table, and the texts of its rows."""
    return [
        table.heading_of(one) or [one.text(i) for i in range(table.columnCount())]
        for one in lines(table)
    ]


def rows_of(table) -> list[dict[str, str]]:
    """The texts of its rows, by column."""
    rows = [row for row in shown(table) if not isinstance(row, Heading)]

    return [dict(zip(table.columns, row)) for row in rows]


def click(table, item, x: int) -> None:
    """Click on the line of `item`, `x` px from the left."""
    middle = table.visualItemRect(item).center().y()
    left = Qt.MouseButton.LeftButton
    QTest.mouseClick(table.viewport(), left, pos=QPoint(x, middle))


def notes_of(card) -> list[tuple[str, str, str, bool]]:
    """Each note: what it is about, who wrote it and when, its text and flag."""
    return [
        (one.title.text(), one.by.text(), one.box.toPlainText(), one.flag.isChecked())
        for one in card.notes
    ]


def read(part) -> dict[str, str]:
    """What a part of the card has to read, by name."""
    shown = [] if part.isHidden() else [r for r in part.rows if not r[0].isHidden()]

    return {
        name.text(): QTextDocumentFragment.fromHtml(value.text()).toPlainText()
        for name, value in shown
    }


def annotations(page) -> list[tuple]:
    """What was written by ben: target, id, key and value."""
    db = Database(page.context.main_folder)
    query = """
        SELECT target_type, target_id, key, value FROM annotations
        JOIN method_calls USING (method_call_id) WHERE user = 'ben'
        ORDER BY annotation_id;
    """

    return [tuple(row) for row in db.from_query(query).itertuples(index=False)]


def test_a_table_with_headings_sorts_folds_and_keeps_its_place(app):
    table, picked = GroupedTable(), []
    table.picked.connect(picked.append)
    m2, m1 = Heading("m2", "Thy1-GCaMP", "2 days"), Heading("m1")
    days = [date(2026, 1, day) for day in (9, 8, 7)]

    def row(key, day, depth):
        return Row(key, {"Day": day, "Depth": depth})

    groups = [
        (m2, [row("a", days[0], 10.0), row("b", days[1], 9.0)]),
        (m1, [row("c", days[2], None), row("d", "two\nlines", 3.0)]),
    ]
    table.fill(["Day", "Depth"], groups)
    assert shown(table) == [
        m2,
        [show_day(days[0]), "10"],
        [show_day(days[1]), "9"],
        m1,
        [show_day(days[2]), ""],
        ["two lines", "3"],
    ]

    # Numbers as numbers and blanks last, under each heading: up, down, and as is
    for depths in (["9", "10", "3", ""], ["10", "9", "3", ""], ["10", "9", "", "3"]):
        table.header().sectionClicked.emit(1)
        assert [row["Depth"] for row in rows_of(table)] == depths

    # The keys go from row to row, past the headings
    table.show()
    table.setCurrentItem(lines(table)[1])

    for key in (Qt.Key.Key_Down, Qt.Key.Key_Down, Qt.Key.Key_Up, Qt.Key.Key_Up):
        QTest.keyClick(table, key)

    QTest.keyClick(table, Qt.Key.Key_Up)  # there is none above
    assert picked == ["a", "b", "c", "b", "a"]
    picked.clear()

    # A row is picked, and a heading folded
    first, *_, last = lines(table)
    table.setCurrentItem(last)
    assert picked == ["d"]
    click(table, first, 60)
    assert not first.isExpanded() and table.grab().width()  # draws them

    # Both stay when it is filled again, even after the row was gone for a while,
    # and a search shows what is folded
    table.fill(["Day", "Depth"], groups[:1])
    assert not lines(table)[0].isExpanded() and table.currentItem() is None
    table.searching = True
    table.fill(["Day", "Depth"], groups)
    assert lines(table)[0].isExpanded()
    assert table.currentItem() is lines(table)[-1] and picked == ["d"]

    # A name can be a link, beside which the heading folds
    named = []
    table.named.connect(named.append)
    table.links = True
    click(table, lines(table)[0], 45)
    assert named == ["m2"] and lines(table)[0].isExpanded()
    click(table, lines(table)[0], 300)
    assert named == ["m2"] and not lines(table)[0].isExpanded()

    # That of the row selected stays folded too, until the row is asked for
    table.searching = False
    click(table, lines(table)[3], 300)

    for columns in (["Day", "Depth"], ["Depth", "Day"], ["Day"]):
        table.fill(columns, groups)
        assert not any(lines(table)[n].isExpanded() for n in (0, 3))

    table.select("d")
    assert [lines(table)[n].isExpanded() for n in (0, 3)] == [False, True]
    table.fill(["Day", "Depth"], groups)
    assert lines(table)[3].isExpanded() and table.chosen() == ["d"]

    # Rows need no heading
    table.fill(["Day", "Depth"], [(None, groups[0][1])])
    assert [row["Depth"] for row in rows_of(table)] == ["10", "9"]


def test_several_rows_are_selected_and_a_heading_acts_on_all_of_its_own(app):
    table, said, done = GroupedTable(), [], []
    table.picked.connect(said.append)
    table.several.connect(said.append)
    table.opened.connect(lambda key: done.append(f"open {key}"))
    fetch = Offer("download", "", lambda: done.append("download"), "Download 2")
    rows = {key: Row(key, {"Exp": key}) for key in ("e1", "e2", "e3")}
    m2 = Heading("m2", count="2", offer=fetch), [rows["e1"], rows["e2"]]
    groups = [m2, (Heading("m1", count="1"), [rows["e3"]])]
    table.resize(500, 300)
    table.fill(["Exp"], groups)
    table.show()
    table.grab()  # draws the headings
    top, e1, e2, _, e3 = lines(table)

    def select(item, key=Qt.KeyboardModifier.NoModifier) -> None:
        middle = table.visualItemRect(item).center()
        QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, key, middle)

    # Those between two clicks, but for the heading, and one more or less
    select(e1)
    select(e3, Qt.KeyboardModifier.ShiftModifier)
    select(e2, Qt.KeyboardModifier.ControlModifier)
    assert said == ["e1", ["e1", "e2", "e3"], ["e1", "e3"]]

    # They stay when it is filled again, those that are still there
    table.fill(["Exp"], groups[:1])
    assert table.chosen() == ["e1"]
    table.fill(["Exp"], groups)
    said.clear()
    _, e1, e2, _, e3 = lines(table)
    select(e2)
    select(e1, Qt.KeyboardModifier.ShiftModifier)
    table.fill(["Exp"], groups)
    assert table.chosen() == ["e1", "e2"] and said == ["e2", ["e1", "e2"]]
    table.select("e3")
    assert table.chosen() == ["e3"] and len(said) == 2

    # Return opens the row the keys are at, and a double click its own
    QTest.keyClick(table, Qt.Key.Key_Return)
    e2 = lines(table)[2]
    select(e2)
    middle = table.visualItemRect(e2).center()
    QTest.mouseDClick(table.viewport(), Qt.MouseButton.LeftButton, pos=middle)
    assert done == ["open e3", "open e2"]

    # What a heading offers is before its count, and does not fold it
    done.clear()
    top = lines(table)[0]
    end = table.viewport().width()
    count = table.fontMetrics().horizontalAdvance("2")
    click(table, top, end - count - 40)
    assert done == ["download"] and top.isExpanded()
    click(table, top, end - 10)
    assert done == ["download"] and not top.isExpanded()


def test_shift_starts_from_the_last_row_picked_whatever_came_since(app):
    table, picked, columns = GroupedTable(), [], [f"Field {n}" for n in range(14)]
    table.picked.connect(picked.append)
    table.frozen = 1
    table.resize(400, 300)
    table.show()
    view, keys, left = table.viewport(), Qt.KeyboardModifier, Qt.MouseButton.LeftButton
    shift, ctrl = keys.ShiftModifier, keys.ControlModifier

    def fill(names: str) -> None:
        """With four rows under each heading."""
        rows = {name: [f"{name}{n}" for n in range(4)] for name in names}
        groups = [
            (Heading(name), [Row(key, dict.fromkeys(columns, key)) for key in some])
            for name, some in rows.items()
        ]
        table.fill(columns, groups)

    def at(text: str) -> QPoint:
        item = next(one for one in lines(table) if one.text(0) == text)
        table.scrollToItem(item)

        return QPoint(60, table.visualItemRect(item).center().y())

    def drag(*places: QPoint, held=keys.NoModifier) -> str:
        """Press at the first of `places`, and let go at the last."""
        QTest.mousePress(view, left, held, places[0])

        for to in places[1:]:
            move = QMouseEvent.Type.MouseMove, to, view.mapToGlobal(to)
            app.sendEvent(view, QMouseEvent(*move, left, left, held))

        QTest.mouseRelease(view, left, held, places[-1])

        return " ".join(table.chosen())

    def select(key: str, held=keys.NoModifier) -> str:
        """Click on a row, with a hand that moves a little."""
        return drag(at(key), at(key) + QPoint(2, 1), held=held)

    # Filled again, with others above, and scrolled
    fill("abc")
    assert select("a1") == "a1"
    assert select("b1", shift) == "a1 a2 a3 b0 b1"
    fill("zabc")
    assert select("a3", shift) == "a1 a2 a3"
    table.verticalScrollBar().setValue(table.verticalScrollBar().maximum())
    fill("zabc")
    assert select("b0", shift) == "a1 a2 a3 b0"

    # By the keys too, even scrolled sideways
    fill("abc")
    QTest.keyClick(table, Qt.Key.Key_Down, shift)
    assert table.chosen() == ["a1", "a2", "a3", "b0", "b1"]
    wait_until(lambda: table.horizontalScrollBar().maximum() > 200)
    table.horizontalScrollBar().setValue(200)
    QTest.keyClick(table, Qt.Key.Key_Down)
    QTest.keyClick(table, Qt.Key.Key_Down, shift)
    assert table.chosen() == ["b2", "b3"]
    assert select("c1", shift) == "b2 b3 c0 c1"
    table.select("c1")
    assert select("c3", shift) == "c1 c2 c3"

    # A heading folds, and they stay. A drag to or from one is no click on it
    assert select("a2") == select("b") == "a2"
    assert not table.topLevelItem(1).isExpanded()
    assert select("c1", shift) == "a2 a3 c0 c1"
    drag(at("b"))
    assert drag(at("a2"), at("a3"), at("b")) == "a2 a3"
    assert table.topLevelItem(1).isExpanded()
    assert drag(at("b"), at("b0"), at("b1")) == "a2 a3"

    # One more, and one less, but for the last. The one left is picked
    picked.clear()
    assert select("a1") == "a1"
    assert select("a3", ctrl) == "a1 a3"
    assert select("a1", ctrl) == select("a3", ctrl) == "a3"
    assert select("b0", shift) == "a3 b0"
    assert picked == ["a1", "a3"]
    fill("b")
    assert table.chosen() == ["b0"] and picked == ["a1", "a3"]
    assert select("b0") == "b0" and picked == ["a1", "a3", "b0"]

    # A click below the rows is on none
    assert drag(QPoint(60, view.height() - 5)) == "b0"


class MacMargins(QProxyStyle):
    """Leaves as much around the text of a cell as macOS does."""

    def pixelMetric(self, metric, option=None, widget=None):  # noqa: N802
        if metric == QStyle.PixelMetric.PM_FocusFrameHMargin:
            return 4

        return super().pixelMetric(metric, option, widget)


@pytest.fixture
def mac_margins(app):
    before = app.style().name()
    app.setStyle(MacMargins("Fusion"))

    yield

    app.setStyle(before)


def test_columns_fit_their_texts_and_stay_as_they_were_left(app, mac_margins):
    table = GroupedTable()
    table.setStyleSheet(window_stylesheet())
    table.resize(700, 400)
    table.show()
    days = [date(2026, 12, day) for day in range(10, 30)]
    goals = ["pre and post ket"] * 19 + ["the glomerular layer, " * 20]
    everything = {"Day": days, "Goal": goals, "Mouse": ["m301"] * 20, "Notes": goals}

    def fill(columns, rows=range(20)):
        cells = [{name: everything[name][n] for name in columns} for n in rows]
        table.fill(columns, [(None, [Row(n, row) for n, row in zip(rows, cells)])])

    def cut(name) -> int:
        """How many texts of a column do not fit in it."""
        option, column = QStyleOptionViewItem(), table.columns.index(name)
        table.initViewItemOption(option)
        option.features |= option.ViewItemFeature.HasDisplay
        kind, needed = QStyle.ContentsType.CT_ItemViewItem, []

        for item in lines(table):
            option.text = item.text(column)
            size = table.style().sizeFromContents(kind, option, QSize(), table)
            needed.append(size.width())

        return sum(width > table.columnWidth(column) for width in needed)

    # What is short shows in full, and the one text longer than most does not
    fill(["Day", "Goal", "Notes"])
    assert (cut("Day"), cut("Goal")) == (0, 1)
    day, goal = table.columnWidth(0), table.columnWidth(1)

    # A double click shows more of it, but not so much that it hides the rest
    table.header().sectionHandleDoubleClicked.emit(1)
    assert goal < table.columnWidth(1) < 600
    table.header().sectionHandleDoubleClicked.emit(0)
    assert table.columnWidth(0) == day

    # Other columns, what a search finds, and back: each is as it was left
    table.setColumnWidth(1, 333)
    fill(["Day", "Mouse", "Goal", "Notes"])
    table.searching = True
    fill(["Day", "Mouse", "Goal", "Notes"], rows=[0])
    table.searching = False
    fill(["Goal", "Day", "Notes"])
    assert [table.columnWidth(n) for n in (0, 1)] == [333, day]

    # The last one has the room left, or enough for its texts if there is none.
    # The table then scrolls, and stays there when its rows change
    assert table.header().length() == table.viewport().width()
    table.setColumnWidth(0, 640)
    fill(["Goal", "Day", "Notes"])
    assert table.columnWidth(2) > 500
    wait_until(lambda: table.horizontalScrollBar().maximum() > 90)
    table.horizontalScrollBar().setValue(90)
    fill(["Goal", "Day", "Notes"], rows=[0, 19])
    assert table.horizontalScrollBar().value() == 90

    # One dragged to another place stays there, among others too
    table.setColumnWidth(0, 200)
    table.header().moveSection(1, 0)
    fill(["Goal", "Day", "Notes"])
    assert table.columns == ["Day", "Goal", "Notes"]
    assert [table.header().visualIndex(n) for n in range(3)] == [0, 1, 2]
    assert [table.columnWidth(n) for n in (0, 1)] == [day, 200]
    fill(["Mouse", "Goal", "Day", "Notes"])
    assert table.columns == ["Mouse", "Day", "Goal", "Notes"]


def test_the_first_columns_stay_in_view(app):
    table, places = GroupedTable(), ("Day", "Exp", *(f"Field {n}" for n in range(12)))
    table.setStyleSheet(window_stylesheet())
    table.resize(500, 300)
    table.show()
    cells = [{name: f"{name} of {n}" for name in places} for n in range(30)]
    cells[3]["Exp"] = "one that is longer than most of them are"
    rows = [Row(n, one) for n, one in enumerate(cells)]
    table.frozen = 2
    table.fill([*places], [(Heading("m1"), rows)])
    header, names, bar = table.header(), table.names, table.horizontalScrollBar()
    wait_until(lambda: bar.maximum() > 700)
    wide = table.columnWidth(0) + table.columnWidth(1)

    def drawn():
        """The names and the cells at the left, as they are drawn."""
        return table.grab(QRect(0, 0, wide, table.height() - 40)).toImage()

    at_rest = drawn()
    assert names.isHidden()
    bar.setValue(700)
    assert drawn() == at_rest and not names.isHidden()
    assert names.width() == wide + 1

    # A row is found there, with the text of the cell that is seen, and picking
    # one does not scroll the table sideways
    row = table.visualItemRect(lines(table)[4]).center().y()
    assert table.itemAt(5, row) is lines(table)[4]
    assert table.indexAt(QPoint(5, row)).column() == 0
    assert table.indexAt(QPoint(wide - 5, row)).column() == 1
    assert table.indexAt(QPoint(wide + 5, row)).column() > 1
    left = Qt.MouseButton.LeftButton
    QTest.mouseClick(table.viewport(), left, pos=QPoint(5, row))
    assert table.selected == 3 and bar.value() == 700
    table.select(25)
    assert table.selected == 25 and bar.value() == 700
    line = table.visualItemRect(table.currentItem())
    assert 0 < line.top() and line.bottom() < table.viewport().height()

    # The names do as those of the others: a click sorts, and a double click
    # beside one fits it
    QTest.mouseClick(names.viewport(), left, pos=QPoint(20, 10))
    assert table.sorted_by == ("Day", False) and bar.value() == 700
    names.sectionHandleDoubleClicked.emit(1)
    fitted = table.columnWidth(1)
    assert fitted == names.sectionSize(1) > wide - table.columnWidth(0)
    names.resizeSection(0, 90)
    assert table.columnWidth(0) == 90 and names.width() == 90 + fitted + 1

    # They stay first: none is dragged away, nor another put before
    bar.setValue(0)
    header.moveSection(0, 5)
    header.moveSection(6, 1)
    assert [header.visualIndex(n) for n in range(14)] == [*range(14)]
    header.moveSection(6, 2)
    table.fill([*places], [(Heading("m1"), rows)])
    assert table.columns[:4] == ["Day", "Exp", "Field 4", "Field 0"]


def test_recordings_are_listed_by_mouse_by_day_and_by_words(page):
    first, second = show_day("2026-01-01"), show_day("2026-01-02")
    assert [row[:4] for row in shown(page.table)] == [
        Heading("m2", "", "3 recordings"),
        [second, "z-stack (e1)", "", ""],
        [second, "e1", "3", ""],
        [second, "z-stack", "", ""],
        Heading("m1", "DAT-Cre (het), TIGRE2 (het), F", "2 recordings"),
        [first, "e2 grab", "2", "before and after ket"],
        [first, "e1", "1", "deep cells"],
    ]
    assert page.counts[-1] == "5 recordings of 2 mice"
    assert [row["Notes"] for row in rows_of(page.table)][-2:] == [
        "pupil covered (session)",
        "PMT off during acq 81 (experiment); pupil covered (session)",
    ]

    page.grouping.setCurrentText("Day")
    assert shown(page.table)[0] == Heading("Jan 2, 2026", "", "3 recordings")
    assert shown(page.table)[1][:2] == ["m2", "z-stack (e1)"]

    # Rows with every word, wherever it is
    for words in ("PMT m1", "flagged", "tigre2 jan loop"):
        page.search.setText(words)
        assert [row["Exp"] for row in rows_of(page.table)] == ["e1"]
        assert page.counts[-1] == "1 of 5 recordings"

    # Which one it is, in every view
    page.search.clear()

    for view in ("QC overview", "Acq overview", "All fields"):
        page.columns.setCurrentText(view)
        page.grouping.setCurrentText("Day")
        assert page.table.columns[:3] == ["Mouse", "Exp", "Group"]
        page.grouping.setCurrentText("Mouse")
        assert page.table.columns[:3] == ["Day", "Exp", "Group"]
        assert page.table.frozen == 3

    # What matters to someone recording, then everything there is
    page.columns.setCurrentText("Acq overview")
    first, *others, last = page.table.columns
    assert (first, last) == ("Day", "Notes") and "QC" not in others
    e1 = rows_of(page.table)[-1]
    assert (e1["PMT gain"], e1["Laser power 920 nm (%)"]) == ("20", "30")
    assert (e1["Size (px)"], e1["Goal"]) == ("1024 x 512", "deep cells")
    assert {"Headplate", "Mouse weight (g)", "Power at z end (%)"} < set(others)

    page.columns.setCurrentText("All fields")
    e1 = rows_of(page.table)[-1]
    assert e1["Session: Goal"] == "before and after ket"
    assert (e1["Size (µm)"], e1["Path"]) == ("1000 x 500", "20260101/m1/e1")
    fields = [field for kind in TITLES for field in page.fields[kind]]
    named = {one.prompt for one in fields if one.key not in ("note", "flag")}
    assert named < set(e1)


# As in the QC view, by experiment
LINKED = {
    "1": {
        "conditions": {"baseline": "1-80", "ket/xyl": "81-160"},
        "programs": {"passive": "1-80, 81-160"},
        "panel": "16 Odors",
        "made_on": "2025-12-29",
        "videos": 160,
    }
}


def test_what_goes_with_an_experiment_is_in_the_table(page):
    added = {
        "kind": "experiment",
        "id": 1,
        "user": "ana",
        "sync": "FAILED, NO_SYNC_FILE",
    }
    page.show_view({}, {"links": LINKED, "recordings": [added]})
    page.columns.setCurrentText("All fields")
    *others, e1 = rows_of(page.table)
    assert (e1["Added by"], e1["Sync file"]) == ("ana", "failed, no sync file")
    assert (e1["Conditions"], e1["Programs"]) == ("baseline, ket/xyl", "passive")
    assert (e1["Odor panel"], e1["Pupil videos"]) == ("16 Odors", "160")
    assert not any(row["Conditions"] for row in others)

    page.search.setText("ket/xyl")
    assert [row["Path"] for row in rows_of(page.table)] == ["20260101/m1/e1"]


def test_filters_choose_the_rows_too(page):
    added = [{"kind": kind, "id": n, "user": "ana"} for kind, n in (E1, E2, STACK)]
    page.show_view({}, {"recordings": added, "users": {"ana": "Ana"}})
    page.filter.trigger()
    panel = page.filters.panel
    names = [panel.names.item(n).text() for n in range(4)]
    assert names == ["Added by", "Mouse", "Exp", "Group"]

    def pick_value(name, text):
        [column] = panel.names.findItems(name, Qt.MatchFlag.MatchExactly)
        panel.names.setCurrentItem(column)
        [value] = panel.values.findItems(text, Qt.MatchFlag.MatchExactly)
        panel.values.itemClicked.emit(value)

    # Who added each comes with the QC view, by name
    pick_value("Added by", "Ana (3)")
    assert page.counts[-1] == "3 of 5 recordings"
    pick_value("Obj", "20x (3)")
    pick_value("Added by", "Ana (3)")
    panel.hide()
    assert page.counts[-1] == "4 of 5 recordings"
    assert {row["Obj"] for row in rows_of(page.table)} == {"20x"}

    # With the search, and what is folded shows
    page.table.folded.add("m1")
    page.search.setText("deep")
    assert page.counts[-1] == "1 of 5 recordings"
    assert lines(page.table)[0].isExpanded()

    # The day of a recording shows all there is
    pick(page, E1)
    page.card.title.linkActivated.emit("day")
    assert page.counts[-1] == "5 recordings of 2 mice" and page.filters.isHidden()


def test_the_mouse_and_the_day_are_links(page):
    wanted = []
    page.mouse_wanted.connect(wanted.append)
    page.table.named.emit("m2")
    pick(page, E1)
    page.card.title.linkActivated.emit("mouse")
    assert wanted == [2, 1]

    page.search.setText("m1")
    page.card.title.linkActivated.emit("day")
    assert page.grouping.currentText() == "Day" and page.table.selected == E1
    assert page.counts[-1] == "5 recordings of 2 mice"


def test_the_card_is_divided_as_the_forms_are(page):
    page.show_view({}, {"links": LINKED})
    pick(page, E1)
    card, about = page.card, page.card.sections
    assert read(about["experiment"].above) == {"Type": "loop", "Objective": "20x"}
    assert [*about["experiment"].form.rows][:2] == ["goal", "fov_description"]
    assert [*about["timing"].form.rows] == list(TIMING_KEYS)
    conditions = "baseline (1-80), ket/xyl (81-160)"
    assert read(about["experiment"].below) == {"Conditions": conditions}
    panel = "16 Odors, made 3 days before"
    assert read(about["session"].below) == {"Odor panel": panel}
    mouse = read(about["mouse"].above)
    assert (mouse["Sex"], mouse["Lines"]) == ("F", "DAT-Cre (het), TIGRE2 (het)")

    # Apart, what the files say and nobody entered
    files = read(card.metadata)
    assert (files["Size (px)"], files["Size (µm)"]) == ("1024 x 512", "1000 x 500")
    assert files["Laser power 920 nm (%)"] == "30"  # a field nobody types
    assert files["Programs"] == "passive (1-80, 81-160)"
    assert "laser_power_920" not in about["experiment"].form.rows
    assert not {"Type", "Objective", "Sex", "Conditions"} & set(files)

    # A grab has no trials, and a z-stack may have been taken for an experiment
    pick(page, E2)
    assert about["timing"].isHidden() and not about["experiment"].isHidden()
    assert read(about["experiment"].below) == {}
    pick(page, STACK)
    assert read(about["zstack"].above) == {"Objective": "20x", "Experiment": "e1"}
    assert about["timing"].isHidden() and about["experiment"].isHidden()
    assert read(card.metadata)["Slices"] == "61" and "Slices" not in files
    assert "Sex" not in read(about["mouse"].above)  # nobody said


def test_the_card_leads_to_what_goes_with_a_recording(page, monkeypatch):
    page.rows[STACK]["mouse_id"] = 1  # another day of the mouse
    page.show_view({}, {"links": LINKED})
    pick(page, E1)
    assert read(page.card.linked) == {
        "Pupil videos": "160",
        "Same day": "e2 grab",
        "Other days": f"{show_day('2026-01-02')} z-stack (e1)",
    }

    # To the page of the panels, to the videos, and to another recording, even
    # if the search or a folded heading hides it
    panels, opened = [], []
    page.panel_wanted.connect(panels.append)
    monkeypatch.setattr(
        "odyn.app.card.QDesktopServices.openUrl",
        lambda url: opened.append(Path(url.toLocalFile())) or True,
    )
    page.card.sections["session"].below.followed.emit("panel")
    page.card.linked.followed.emit("videos")
    assert panels == ["16 Odors"]
    assert opened == [page.context.main_folder / "20260101/m1/camera"]

    page.search.setText("deep cells")
    page.table.folded.add("m1")
    page.card.linked.followed.emit("experiment:2")
    settle(page)
    assert page.card.key == page.table.selected == E2 and not page.search.text()
    row = page.table.currentItem()
    assert row.parent().isExpanded() and page.table.visualItemRect(row).height()

    # What was typed is not lost on the way
    page.card.sections["experiment"].form.rows["goal"].editor.setText("typed")
    monkeypatch.setattr(page.context, "confirm", lambda *_: False)
    page.card.linked.followed.emit("experiment:1")
    assert page.card.key == page.table.selected == E2

    page.show_view({}, {})
    assert list(read(page.card.linked)) == ["Same day", "Other days"]


def test_the_card_writes_what_changed_and_nothing_else(page):
    card, today = page.card, show_day(date.today())
    assert not card.save_changes.isEnabled()  # nothing is shown yet

    pick(page, E1)
    title = QTextDocumentFragment.fromHtml(card.title.text()).toPlainText()
    assert title == "m1 › Jan 1, 2026 › e1"
    assert "3 acquisitions" in card.facts.text()
    assert notes_of(card) == [
        ("Experiment", f"ana, {today}", "PMT off\nduring acq 81\n", True),
        ("Session", f"ana, {today}", "pupil covered", False),
        ("Mouse", "none", "", False),
        ("Motion correction", "none", "", False),
        ("Segmentation", "none", "", False),
    ]
    assert not card.flag.isHidden()
    own = card.sections["experiment"].form.rows
    assert own["goal"].value() == "deep cells"
    assert own["goal"].editor.toolTip().endswith(f"ana, {today}")

    card.save()
    assert annotations(page) == []  # nothing was typed (a line ends the note)

    # A text, a number emptied and another filled in, a flag taken back
    assert card.notes[2].box.isHidden()  # with nothing in it, until asked for
    assert card.notes[0].flag.toolTip() == "Remove flag"
    assert card.notes[1].flag.toolTip() == "Add flag"
    menu = card.add_note.menu()
    menu.aboutToShow.emit()
    assert [one.text() for one in menu.actions()] == [
        note.title.text() for note in card.notes
    ]
    menu.actions()[2].trigger()
    assert not card.notes[2].box.isHidden()
    card.notes[2].box.setPlainText("left bulb ")
    card.notes[3].box.setPlainText("rigid is enough")  # of its group
    card.notes[0].flag.setChecked(False)
    assert card.flag.isHidden()
    own["pmt_gain"].editor.clear()
    card.sections["timing"].form.rows["block_iti_s"].editor.setText("35")
    card.save_changes.click()
    assert not card.save_changes.isEnabled()  # until it is written
    settle(page)
    assert sorted(annotations(page)) == [
        ("experiment", 1, "block_iti_s", 35.0),
        ("experiment", 1, "flag", None),
        ("experiment", 1, "pmt_gain", None),
        ("group", 1, "mcor_note", "rigid is enough"),
        ("mouse", 1, "note", "left bulb"),
    ]
    assert card.save_changes.isEnabled() and not card.typing()
    assert notes_of(card)[2:4] == [
        ("Mouse", f"ben, {today}", "left bulb", False),
        ("Motion correction", f"ben, {today}", "rigid is enough", False),
    ]
    assert shown(page.table)[-1][-1].endswith("; rigid is enough (motion correction)")

    # The other experiment of the mouse has its note too, in the table as well
    assert shown(page.table)[-2][-1] == ("pupil covered (session); left bulb (mouse)")
    pick(page, E2)
    assert [text for _, _, text, _ in notes_of(card)[2:4]] == ["left bulb", ""]

    # What cannot be read is said, and nothing is written
    card.sections["experiment"].form.rows["pmt_gain"].editor.setText("high")
    card.save()
    assert page.context.last_report[0] == "Save changes"
    assert len(annotations(page)) == 5


def test_a_zstack_has_a_card_too(page):
    pick(page, STACK)
    card = page.card
    assert "61 slices of 2 µm" in card.facts.text()
    assert card.notes[0].title.text() == "Z-stack"
    # With no QC to write about
    assert [note.isHidden() for note in card.notes] == [False] * 3 + [True] * 2
    assert card.sections["experiment"].isHidden()
    card.sections["zstack"].form.rows["z_landmark"].editor.setText("bubble")
    card.save()
    settle(page)
    assert annotations(page) == [("zstack", 2, "z_landmark", "bubble")]


def test_the_empty_fields_wait_behind_a_button(page):
    pick(page, E1)
    section = page.card.sections["session"]
    rows = list(section.form.rows.values())
    assert [row for row in rows if not row.isHidden()] == rows[:6] != rows
    assert section.more.text() == f"Show {len(rows) - 6} empty fields"
    assert page.card.sections["timing"].more.text() == "Show 7 empty fields"

    section.more.click()
    assert not any(row.isHidden() for row in rows)
    pick(page, E2)  # and stay for the next one
    assert not any(row.isHidden() for row in rows)
    section.more.click()
    assert sum(not row.isHidden() for row in rows) == 6


def test_a_recording_added_since_has_its_card_once_it_is_read(page):
    page.rows.pop(OTHER)  # as if it was not there yet
    page._list()
    page._show()
    page.table.selectAll()
    assert page.count.text() == "4 selected" and not page.several.isHidden()
    page.show_recording(OTHER)  # from the QC page
    page.reload()
    settle(page)
    assert page.at == page.card.key == OTHER and page.several.isHidden()


def test_what_was_typed_is_not_lost_without_asking(page, monkeypatch):
    asked, card = [], page.card

    def answer(yes):
        monkeypatch.setattr(
            page.context, "confirm", lambda *text: asked.append(text[1]) or yes
        )

    answer(False)
    pick(page, E1)
    pick(page, E2)
    assert not asked  # nothing was typed

    card.notes[0].box.setPlainText("woke up")
    pick(page, E1)
    assert asked == ["Discard the changes to 20260101/m1/e2?"]
    assert card.key == page.table.selected == E2
    assert not page.let_go()  # as when the app closes

    # Others write, and the page is shown again: the text stays
    page.refresh()
    settle(page)
    assert card.notes[0].box.toPlainText() == "woke up"

    answer(True)
    pick(page, E1)
    assert card.key == E1 and page.let_go()
    pick(page, E2)
    assert card.notes[0].box.toPlainText() == ""


def test_what_could_not_be_saved_is_still_there(page, monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("the network is down")

    pick(page, E2)
    page.card.notes[0].box.setPlainText("woke up")
    monkeypatch.setattr(Database, "add_annotations", refuse)
    page.card.save()
    assert not page.card.typing()  # it is on its way
    settle(page)
    assert page.card.typing()  # and is asked about again

    page.card.save()
    pick(page, E1)
    title, message = page.context.last_report
    assert title == "save the changes to 20260101/m1/e2 failed"
    assert "the network is down" in message
    assert page.card.notes[0].box.toPlainText() == "PMT off\nduring acq 81\n"

    monkeypatch.undo()
    pick(page, E2)
    assert page.card.notes[0].box.toPlainText() == "woke up"
    page.card.save()
    settle(page)
    assert annotations(page) == [("experiment", 2, "note", "woke up")]


def test_the_steps_of_an_experiment_are_in_the_table_and_on_its_card(page):
    e1 = {"group_id": 1, "path": "20260101/m1/e1"}
    done = {"state": "finished", "pick_call_id": None}
    summary = {
        "recordings": [e1 | {"user": "ana", "sync": "CLOCK_SKEW"}],
        "tests": [e1 | {"step": step} | done for step in ("prepare", "sweep")],
        "raw_checks": {"1": {"call_id": 4, "excluded": [81]}},
    }

    def steps():
        return [row["QC"] for row in rows_of(page.table)]

    pick(page, E1)
    assert page.card.progress.isHidden() and not any(steps())

    page.show_view(pipelines(summary), {})
    assert steps() == ["", "", "", "", "ready to pick"]
    said = {name: note.text() for name, (_, note) in page.card.progress.rows.items()}
    assert said["raw"] == "1 excluded" and said["pick"] == "to do"
    assert (said["added"], said["sync"]) == ("ana", "clock skew")
    assert not page.card.progress.isHidden()
    assert page.card.progress.steps["segmentation"].isHidden()  # not there yet

    # A long status takes several lines, and does not widen the card
    why = "the tests changed since, so this has to be picked again " * 3
    refused = {(1, "pick"): {"user": "eva", "run": "rigid", "failed": why}}
    page.show_view(pipelines(summary, refused), {})
    status = page.card.progress.parts["motion correction"][1]
    assert why in status.text()
    wait_until(lambda: status.height() > 2 * status.fontMetrics().height())
    assert page.card.width() == page.card.parentWidget().width()
    page.show_view(pipelines(summary), {})

    page.search.setText("ready to pick")
    assert page.counts[-1] == "1 of 5 recordings"
    page.search.clear()
    pick(page, STACK)  # which has none
    assert page.card.progress.isHidden()

    # What was done before something else changed says so
    old = {
        "picks": {"1": {"call_id": 5, "user": "ana", "run": "rigid"}},
        "approvals": {"1": {"call_id": 9, "user": "ana", "called_at": "2026-01-04"}},
        "segmentation": {
            "1": {
                "candidates": {"call_id": 10, "state": "done"},
                "rois": {"call_id": 7, "state": "done", "user": "eva", "count": 3},
            }
        },
    }
    progress = page.card.progress
    page.show_view(pipelines(summary | old), {})
    pick(page, E1)
    assert progress.parts["motion correction"][1].text() == "approved"
    assert progress.parts["segmentation"][1].text() == "out of date"
    assert progress.rows["rois"][1].text() == "3 ROIs, eva"


def test_an_experiment_in_two_groups_is_in_that_of_its_progress(page, tmp_path):
    db = Database(tmp_path, user="ana")

    for exp_ids, text in (([1], "alone"), ([1, 2], "a lot of drift")):
        group_id, said = db.add_group(exp_ids).group_id, {"mcor_note": text}
        db.add_annotations(target_type="group", target_id=group_id, values=said)

    def listed() -> list[tuple[str, str]]:
        """The group of e2, that of e1, and the last of the notes on each."""
        rows = rows_of(page.table)[-2:]

        return [(row["Group"], row["Notes"].rsplit("; ")[-1]) for row in rows]

    alone, drift = "alone (motion correction)", "a lot of drift (motion correction)"
    page.reload()
    settle(page)
    assert listed() == [("4", drift), ("4", drift)]

    # Only e1 went through it alone too
    e1, e2 = "20260101/m1/e1", "20260101/m1/e2"
    both = {"group_id": 4, "path": f"{e1}, {e2}", "step": "sweep", "state": "finished"}
    summary = {"recordings": [], "tests": [both | {"group_id": 1, "path": e1}, both]}
    page.show_view(pipelines(summary), {})
    assert listed() == [("4", drift), ("1", alone)]


def test_a_read_only_database_is_only_read(page):
    page.context.worker.read_only = "no write permission"
    pick(page, E1)
    assert page.card.show_folder.isEnabled()
    assert not page.card.save_changes.isEnabled()


def test_the_folder_of_a_recording_opens(page, monkeypatch):
    opened = []
    monkeypatch.setattr(
        "odyn.app.card.QDesktopServices.openUrl",
        lambda url: opened.append(url.toLocalFile()) or True,
    )
    main = page.context.main_folder
    (main / "20260101/m1/e1").mkdir(parents=True)

    for key in (E1, STACK):  # a folder, and the one of a file
        pick(page, key)
        page.card.show_folder.click()

    assert [Path(one) for one in opened] == [
        main / "20260101/m1/e1",
        main / "20260102/m2/zstacks/raw",
    ]
