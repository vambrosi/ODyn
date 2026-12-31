"""The filters of a table, offscreen: what is offered, and the rows let in."""

import os

from datetime import date

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Needs Qt and the system libraries it loads: skipped where either is missing
try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget

except ImportError as error:  # a missing library, not a missing module
    pytest.skip(f"Qt cannot load here: {error}", allow_module_level=True)

from odyn.app.filters import Filters  # noqa: E402

COLUMNS = {
    "Day": lambda row: date(2026, *row["day"]),
    "Obj": lambda row: row["obj"],
    "Goal": lambda row: row.get("goal"),
    "Gain": lambda row: row.get("gain", float("nan")),
}


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def filters(app):
    """No filters yet, and a widget for the panel to open under."""
    under = QWidget()
    under.resize(600, 30)
    filters = Filters(under)
    filters.under = under

    yield filters

    filters.panel.close()


def offered(filters, rows, first=()) -> dict[str, list[str]]:
    """
    The values under each column of the panel. Those checked start with "x".
    """
    filters.offer(COLUMNS, first, rows, filters.under)
    names, values = filters.panel.names, filters.panel.values
    found = {}

    for n in range(names.count()):
        names.setCurrentRow(n)
        items = [values.item(k) for k in range(values.count())]
        role = Qt.ItemDataRole.AccessibleDescriptionRole
        found[names.item(n).text()] = [
            "x " * (item.data(role) == "picked") + item.text() for item in items
        ]

    return found


def test_each_column_offers_its_values_and_how_many_rows_have_them(filters):
    rows = [
        {"day": (12, 3), "obj": "10x", "goal": "deep\ncells", "gain": 15.0},
        {"day": (12, 1), "obj": "20x", "gain": 9.0},
        {"day": (11, 9), "obj": "20x", "goal": ""},
    ]
    said = []
    filters.changed.connect(lambda: said.append(dict(filters.picked)))

    def left():
        return [n for n, row in enumerate(rows) if filters.let(row, COLUMNS)]

    # The last month first, numbers by value, blanks last
    assert offered(filters, rows) == {
        "Day": ["Dec 2026 (2)", "Nov 2026 (1)"],
        "Obj": ["10x (1)", "20x (2)"],
        "Goal": ["deep cells (1)", "blank (2)"],
        "Gain": ["not blank (2)", "9 (1)", "15 (1)", "blank (1)"],
    }
    assert left() == [0, 1, 2] and filters.isHidden()

    # A row needs one of the values picked in each column. The values of a
    # column are counted among the rows that the others let in
    filters.toggle("Obj", "20x")
    filters.toggle("Gain", "9")
    assert left() == [1] and not filters.isHidden()
    assert offered(filters, rows)["Obj"] == ["x 20x (1)"]
    assert offered(filters, rows)["Gain"] == ["x 9 (1)", "blank (1)"]
    filters.toggle("Gain", "blank")
    assert left() == [1, 2]
    assert [one.text() for one in filters.actions()] == [
        "Obj: 20x  ×",
        "Gain: 9 or blank  ×",
    ]

    # Taken off, by its button or in the panel
    filters.actions()[0].trigger()
    filters.toggle("Gain", "9")
    assert filters.picked == {"Gain": ["blank"]} == said[-1] and len(said) == 5
    filters.take_off()
    filters.take_off()
    assert left() == [0, 1, 2] and len(said) == 6  # with none, nothing changes

    filters.toggle("Gain", "not blank")
    assert left() == [0, 1]


def test_the_panel_stays_from_one_pick_to_the_next(filters):
    rows = [{"day": (n, 1), "obj": "10x" if n % 2 else "20x"} for n in range(1, 5)]
    assert list(offered(filters, rows, first=["Obj", "Gain"])) == ["Obj", "Day"]
    panel, left = filters.panel, Qt.MouseButton.LeftButton
    names, values = panel.names, panel.values
    names.setCurrentRow(0)

    # A click anywhere on a value checks it, and one more takes it back
    for n, wanted in ((0, ["10x"]), (1, ["10x", "20x"]), (0, ["20x"])):
        middle = values.visualItemRect(values.item(n)).center()
        QTest.mouseClick(values.viewport(), left, pos=middle)
        assert filters.picked == {"Obj": wanted} and panel.isVisible()

    assert [names.item(n).font().bold() for n in range(2)] == [True, False]

    # Opened again, it is where it was left
    names.setCurrentRow(1)
    panel.hide()
    filters.offer(COLUMNS, ["Obj"], rows, filters.under)
    assert names.currentItem().text() == "Day"
    texts = [values.item(n).text() for n in range(values.count())]
    assert texts == ["Apr 2026 (1)", "Feb 2026 (1)"]  # of those with "20x"
