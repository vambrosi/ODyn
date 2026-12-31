"""
The QC page, offscreen: a row for each thing to do, by step, before and after
the database is read, and the card with what can be done. What it does with real
files is in `test_app_gui`.
"""

import json
import os
import threading

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Needs Qt and the system libraries it loads: skipped where either is missing
try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

except ImportError as error:  # a missing library, not a missing module
    pytest.skip(f"Qt cannot load here: {error}", allow_module_level=True)

from generate_data import some_recordings  # noqa: E402
from test_experiments_page import pick, rows_of, settle, shown, wait_until  # noqa: E402

from odyn import Database  # noqa: E402
from odyn.app.context import Context  # noqa: E402
from odyn.app.grouped import Heading  # noqa: E402
from odyn.app.notes import read_notes  # noqa: E402
from odyn.app.pane_qc import QcPane  # noqa: E402
from odyn.app.qc_board import QcBoard  # noqa: E402
from odyn.app.worker import DatabaseWorker  # noqa: E402
from odyn.qc import qc_path, qc_summary  # noqa: E402
from odyn.utils import show_day  # noqa: E402

E1, E2, OTHER = "20260101/m1/e1", "20260101/m1/e2", "20260102/m2/e1"
STACK = "20260102/m2/zstacks/raw/a_00001.tif"

# The columns that are the same for each row of an experiment, as shown
FIRST = ["Day", "Mouse", "Exp", "Group"]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def recording(kind, row_id, path, user, sync="succeeded") -> dict:
    """A recording as the view has it."""
    about = {"kind": kind, "id": row_id, "path": path, "user": user, "sync": sync}

    return about | {"submitted_at": "2026-01-03 09:00:00"}


def job(group_id, path, step="sweep", state="finished") -> dict:
    """A job as the view has it, with no files."""
    about = {"group_id": group_id, "path": path, "step": step, "state": state}

    return about | {
        "job": step,
        "run": "rigid",
        "folder": "t",
        "experiment_folder": "t",
    }


@pytest.fixture
def view(tmp_path):
    """
    Writes the view of a database: e1 waits for its raw check, e2 for a pick and
    its sync file, both of ana. And of eva, a loop with no job yet, and a
    z-stack with no landmark.
    """
    db = some_recordings(tmp_path)
    db.add_user(user_name="ana", display_name="Ana Lee")
    db.update_annotation_key(applies_to="zstack", key="z_landmark", required=True)
    known = qc_summary(db) | {
        "recordings": [
            recording("experiment", 1, E1, "ana"),
            recording("experiment", 2, E2, "ana", "FAILED, CLOCK_SKEW"),
            recording("experiment", 3, OTHER, "eva", "not processed"),
            recording("zstack", 1, STACK, "eva", ""),
        ],
        "missing": [
            {
                "target_type": "zstack",
                "target_id": 1,
                "key": "z_landmark",
                "label": "Z=0 landmark",
            }
        ],
        "tests": [job(1, E1), job(2, E2)],
        "raw_checks": {"2": {"call_id": 1, "excluded": []}},
    }
    path = qc_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def write(**changed) -> None:
        path.write_text(json.dumps(known | changed))
        write.times += 1
        os.utime(path, (write.times, write.times))  # each newer than the last

    write.times = 0
    write()

    return write


@pytest.fixture
def make(app, tmp_path, view):
    """Makes the page, for `user`."""
    workers = []

    def make(user: None | str = None) -> QcPane:
        worker = DatabaseWorker(tmp_path, None, user=user)
        workers.append(worker)
        opened = []
        worker.opened.connect(lambda: opened.append(True))
        worker.start()
        wait_until(lambda: opened)
        context = Context(worker, tmp_path, tmp_path / "base" / "drafts")
        page = QcPane(context, QcBoard(context))
        page.counts, page.led = [], []
        page.counted.connect(page.counts.append)
        page.recording_wanted.connect(lambda *to: page.led.append(to))
        page.resize(1400, 900)
        page.show()

        return page

    yield make

    for worker in workers:
        worker.stop()


def listed(page) -> dict[str, list[str]]:
    """What is waiting for each experiment, by heading."""
    found, name = {}, ""

    for row in shown(page.table):
        if isinstance(row, Heading):
            name = row.name
        else:
            said = dict(zip(page.table.columns, row))
            about = f"{said['Mouse']}/{said['Exp']}: {said['What is waiting']}"
            found.setdefault(name, []).append(about)

    return found


def test_the_list_goes_by_step_by_mouse_or_by_day(make):
    page = make()
    settle(page)
    everything = {
        "Fill in": ["m2/z-stack: Z=0 landmark"],
        "Sync file": ["m1/e2 grab: failed: clock skew"],
        "Raw check": ["m1/e1: raw video, 1 test"],
        "Pick": ["m1/e2 grab: 1 test to compare"],
        "On the cluster": ["m2/e1: preparing"],
    }
    assert listed(page) == everything
    assert page.counts[-1] == "4 to do, 1 on the cluster"
    columns = [*FIRST, "What is waiting", "Since", "Files here", "Added by", "Notes"]
    assert page.table.columns == columns
    headings = [one for one in shown(page.table) if isinstance(one, Heading)]
    assert headings[2] == ("Raw check", "motion correction", "1", None)
    assert headings[-1].about == "has not run yet"

    # By mouse, the newest first, with the step of each row
    page.grouping.setCurrentText("Mouse")
    assert [(one["Step"], one["Exp"]) for one in rows_of(page.table)] == [
        ("Fill in", "z-stack"),
        ("On the cluster", "e1"),
        ("Sync file", "e2 grab"),
        ("Raw check", "e1"),
        ("Pick", "e2 grab"),
    ]
    headings = [one for one in shown(page.table) if isinstance(one, Heading)]
    assert [one.name for one in headings] == ["m2", "m1"]
    assert headings[1] == ("m1", "DAT-Cre (het), TIGRE2 (het), F", "3", None)
    page.grouping.setCurrentText("Day")
    headings = [one for one in shown(page.table) if isinstance(one, Heading)]
    assert [one.name for one in headings] == ["Jan 2, 2026", "Jan 1, 2026"]

    # The words of the list are searched too
    page.grouping.setCurrentText("Step")
    page.search.setText("m1 to compare")
    assert listed(page) == {"Pick": everything["Pick"]}
    page.search.setText("sync file")
    assert listed(page) == {"Sync file": everything["Sync file"]}


def test_the_rows_do_not_wait_for_the_database(make, view, monkeypatch):
    import odyn.app.pane_experiments as pane

    read, original = threading.Event(), pane.recordings
    monkeypatch.setattr(pane, "recordings", lambda db: read.wait(20) and original(db))
    page = make("ana")
    wait_until(lambda: page.listed)

    # Those of the user, with what the view says of them
    assert page.filters.picked == {"Added by": ["Ana Lee"]}
    assert listed(page) == {
        "Sync file": ["m1/e2: failed: clock skew"],
        "Raw check": ["m1/e1: raw video, 1 test"],
        "Pick": ["m1/e2: 1 test to compare"],
    }
    [row, *_] = rows_of(page.table)
    assert [row[name] for name in FIRST] == [show_day("2026-01-01"), "m1", "e2", "2"]

    # In any columns, and on a card with how far it is and what can be done
    page.columns.setCurrentText("All fields")
    assert [row["Goal"] for row in rows_of(page.table)] == [""] * 3
    page.columns.setCurrentText("To do")
    page.table.setCurrentItem(page.table.topLevelItem(1).child(0))
    assert page.card.title.text() == "m1, Jan 1, 2026, e1" and page.card.key is None
    assert not page.card.progress.isHidden() and page.card.about.isHidden()
    assert not page.card.save_changes.isEnabled()

    # The rest once it is read, with the same row on the card
    read.set()
    settle(page)
    assert listed(page)["Pick"] == ["m1/e2 grab: 1 test to compare"]
    assert page.card.key == ("experiment", 1) and not page.card.about.isHidden()
    assert page.table.chosen() == [(E1, "raw")]


def test_a_field_filled_in_leaves_the_list(make, monkeypatch):
    page = make("eva")
    settle(page)
    assert page.filters.picked == {"Added by": ["eva"]}  # with no other name
    assert list(listed(page)) == ["Fill in", "On the cluster"]
    pick(page, (STACK, "fill in"))
    assert page.card.progress.isHidden()  # it has no pipeline
    landmark = page.card.sections["zstack"].form.rows["z_landmark"]

    # Something else first: it still has no landmark
    page.card.notes[0].box.setPlainText("too bright")
    page.card.save()
    settle(page)
    assert page.table.chosen() == [(STACK, "fill in")]
    landmark.set_value("glass")
    page.card.save()
    settle(page)
    assert list(listed(page)) == ["On the cluster"]
    assert page.at is None and page.card.title.text() == "Pick a row in the table"


def test_the_card_stays_with_an_experiment_as_it_moves_on(make, view):
    page = make()
    settle(page)
    pick(page, (E2, "sync"))
    page.card.notes[0].box.setPlainText("half")  # not lost by what follows

    # Its sync file worked: it is still there for the pick. Then nothing is left
    recordings = [recording("experiment", 2, E2, "ana")]
    view(recordings=recordings)
    page.refresh()
    settle(page)
    assert page.at == (E2, "pick") and page.table.chosen() == [(E2, "pick")]
    assert page.card.progress.rows["sync"][1].text() == ""
    assert page.card.notes[0].box.toPlainText() == "half"
    called = {"user": "ana", "state": "done"}
    names = ("candidates", "rois", "traces", "checked")
    made = {name: {**called, "call_id": 9} for name in names}
    done = {"approvals": {"2": {**called, "call_id": 8}}, "segmentation": {"2": made}}
    view(recordings=recordings, **done)
    page.refresh()
    settle(page)
    assert page.at == (E2, "finished") and listed(page)["Done"] == ["m1/e2 grab: "]
    assert page.counts[-1] == "1 to do, 0 on the cluster"

    # Under a heading folded at first, until its row is asked for
    done = page.table.topLevelItem(page.table.topLevelItemCount() - 1)
    assert not done.isExpanded()
    page.card.notes[0].box.clear()


def test_the_rows_selected_stay_as_the_list_is_read_again(make, view):
    page = make()
    settle(page)
    table, shift = page.table, Qt.KeyboardModifier.ShiftModifier

    def select(n: int, held=Qt.KeyboardModifier.NoModifier) -> list[str]:
        """Click on the row under a heading: the steps of those selected."""
        place = table.visualItemRect(table.topLevelItem(n).child(0)).center()
        QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, held, place)

        return [step for _, step in table.chosen()]

    assert select(0) == ["fill in"]
    assert select(3, shift) == ["fill in", "sync", "raw", "pick"]
    view()
    page.refresh()
    settle(page)
    assert page.count.text() == "3 selected"  # as two rows are of the same one
    assert select(1, shift) == ["fill in", "sync"]
    assert page.count.text() == "2 selected"

    # The side panel is for those the search leaves, if any
    page.search.setText("m1")
    assert table.chosen() == [(E2, "sync")] and page.count.text() == "1 selected"
    page.search.setText("nothing like it")
    assert page.several.isHidden() and not page.card.isHidden()
    assert page.card.title.text() == "Pick a row in the table"


def test_a_group_of_several_experiments_has_one_row(make, view, tmp_path):
    both = f"{E1}, {E2}"
    view(tests=[job(4, both)], raw_checks={})
    page = make()
    settle(page)
    [row] = [row for row in rows_of(page.table) if row["Group"]][-1:]
    assert listed(page)["Raw check"] == ["m1/e1, e2: raw video, 1 test"]
    assert "Pick" not in listed(page)

    # On the card, the notes and the fields are those of the first
    pick(page, (both, "raw"))
    assert page.card.key == ("experiment", 1)
    assert page.card.progress.rows["raw"][1].text() == "to do"

    # But for those on its QC, also when the first went through it alone
    db = Database(tmp_path, user="ana")
    group_ids = {E1: 1, both: db.add_group([1, 2]).group_id}
    view(tests=[job(group_id, path) for path, group_id in group_ids.items()])
    page.refresh()
    settle(page)

    for path, group_id in group_ids.items():
        pick(page, (path, "raw"))
        assert page.card.facts.text().endswith(f"group {group_id}")
        note = page.card.notes[3]
        assert (note.title.text(), note.values()) == ("Motion correction", {})
        note.box.setPlainText(f"drift in {group_id}")
        page.card.save()
        settle(page)
        assert read_notes(db, group_id)[0].text == f"drift in {group_id}"

    said = [row["Notes"] for row in rows_of(page.table) if row["Notes"]]
    assert said == ["drift in 1 (motion correction)", "drift in 4 (motion correction)"]


def test_other_recordings_are_on_the_experiments_page(make):
    page = make()
    settle(page)
    pick(page, (E2, "pick"))
    page.card.followed.emit("experiment:1")
    page.card.followed.emit("day")
    assert page.led == [(("experiment", 1), False), (("experiment", 2), True)]
    mice = []
    page.mouse_wanted.connect(mice.append)
    page.card.followed.emit("mouse")
    assert mice == [1] and len(page.led) == 2


def test_the_page_says_when_the_cluster_may_have_stopped(make, view):
    page = make()
    settle(page)
    assert page.warning.isHidden()
    view(heartbeat={"started_at": "2026-01-03 09:00:00", "exit": 0})
    page.refresh()
    settle(page)
    assert page.warning.text().endswith("it may have stopped")
    assert shown(page.table)[-2] == ("On the cluster", "", "1", None)
