"""The filters of a table, offscreen: what is offered, and the rows let in."""

import os

from datetime import date

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Needs Qt and the system libraries it loads: skipped where either is missing
try:
    from PySide6.QtWidgets import QApplication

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


def offered(menu) -> dict[str, list[str]]:
    """The values under each column of a menu. Those picked start with "x"."""
    return {
        action.text(): [
            "x " * one.isChecked() + one.text() for one in action.menu().actions()
        ]
        for action in menu.actions()
        if action.menu() is not None
    }


def test_each_column_offers_its_values_and_how_many_rows_have_them(app):
    rows = [
        {"day": (12, 3), "obj": "10x", "goal": "deep\ncells", "gain": 15.0},
        {"day": (12, 1), "obj": "20x", "gain": 9.0},
        {"day": (11, 9), "obj": "20x", "goal": ""},
    ]
    filters, said = Filters(), []
    filters.changed.connect(lambda: said.append(dict(filters.picked)))

    def menu(rows=rows):
        return offered(filters.menu(COLUMNS, COLUMNS, rows))

    def left():
        return [n for n, row in enumerate(rows) if filters.let(row, COLUMNS)]

    # The last month first, numbers by value, blanks last
    assert menu() == {
        "Day": ["Dec 2026 (2)", "Nov 2026 (1)"],
        "Obj": ["10x (1)", "20x (2)"],
        "Goal": ["deep cells (1)", "blank (2)"],
        "Gain": ["9 (1)", "15 (1)", "blank (1)"],
    }
    assert left() == [0, 1, 2] and filters.isHidden()

    # A row needs one of the values picked in each column. The values of a
    # column are counted among the rows that the others let in
    filters.toggle("Obj", "20x")
    filters.toggle("Gain", "9")
    assert left() == [1] and not filters.isHidden()
    assert menu()["Obj"] == ["x 20x (1)"]
    assert menu()["Gain"] == ["x 9 (1)", "blank (1)"]
    filters.toggle("Gain", "blank")
    assert left() == [1, 2]
    assert [one.text() for one in filters.actions()] == [
        "Obj: 20x  ×",
        "Gain: 9 or blank  ×",
    ]

    # Taken off, by its button or in the menu
    filters.actions()[0].trigger()
    filters.toggle("Gain", "9")
    assert filters.picked == {"Gain": ["blank"]} == said[-1] and len(said) == 5
    filters.take_off()
    filters.take_off()
    assert left() == [0, 1, 2] and len(said) == 6  # with none, nothing changes

    # A column with many values only says whether there is one
    many = [{"day": (1, 1), "obj": f"{n}x", "goal": "a" * (n % 20)} for n in range(40)]
    assert menu(many) == {"Goal": ["not blank (38)", "blank (2)"]}
    filters.toggle("Goal", "not blank")
    assert left() == [0]


def test_the_columns_not_shown_are_in_a_menu_of_their_own(app):
    rows = [{"day": (n, 1), "obj": f"{n}0x"} for n in (1, 2)]
    menu = Filters().menu(COLUMNS, ["Obj"], rows)
    assert list(offered(menu)) == ["Obj", "Other fields"]
    assert list(offered(menu.actions()[-1].menu())) == ["Day"]
