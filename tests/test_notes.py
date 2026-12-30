"""
`odyn.app.notes`, offscreen: the notes and flags of a group, read from a
database (the latest of each, and none where nothing was written) and shown
in their panel.
"""

import os
from datetime import date

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Needs Qt and the system libraries it loads: skipped where either is missing
try:
    from PySide6.QtGui import QTextDocumentFragment
    from PySide6.QtWidgets import QApplication

except ImportError as error:  # a missing library, not a missing module
    pytest.skip(f"Qt cannot load here: {error}", allow_module_level=True)

from odyn import Database  # noqa: E402
from odyn.app.notes import Note, NotesPanel, read_notes  # noqa: E402
from odyn.utils import show_day  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def db(tmp_path):
    """An experiment of each of two mice, with no files."""
    db = Database(tmp_path, can_create=True, user="ana")

    for n in (1, 2):
        db.set_mouse(mouse_id=n)
        db.add_session(mouse_id=n, session_date=f"2026-01-0{n}")

    with db._writing() as cur:
        for n in (1, 2):
            cur.execute(
                """
                INSERT INTO experiments
                    ( exp_id, session_id, exp_number, exp_path, exp_start
                    , height_px, width_px, height_um, width_um, frames_per_slice
                    , frame_rate, objective, exp_type
                    ) VALUES (?, ?, 1, ?, ?, 1, 1, 1, 1, 1, 1, 20, 'loop');
                """,
                [n, n, f"2026010{n}/m{n}/e1", f"2026-01-0{n} 10:00:00"],
            )

    return db


def test_a_group_has_the_latest_notes_and_flags_about_it(db, tmp_path):
    group_id = db.add_group([1]).group_id
    assert read_notes(db, group_id) == [
        Note("Experiment 20260101/m1/e1", "", False, ""),
        Note("Session 20260101/m1", "", False, ""),
        Note("Mouse m1", "", False, ""),
    ]

    def write(db, target_type, **values):
        db.add_annotations(target_type=target_type, target_id=1, values=values)

    write(db, "experiment", note="first", flag=True)
    write(db, "session", note="wrong day", flag=True)
    write(db, "session", note=None, flag=False)  # both taken back
    write(db, "experiment", depth_goal="deep")  # neither a note nor a flag
    write(Database(tmp_path, user="ben"), "experiment", note="second")
    write(db, "group", note="with e1 of m2")

    today = show_day(date.today())
    assert read_notes(db, group_id) == [
        Note("Experiment 20260101/m1/e1", f"ben, {today}", True, "second"),
        Note("Session 20260101/m1", "", False, ""),
        Note("Mouse m1", "", False, ""),
        Note("Group 1", f"ana, {today}", False, "with e1 of m2"),
    ]


def test_a_group_of_two_experiments_has_the_notes_of_both(db):
    db.add_annotations(target_type="mouse", target_id=2, values={"note": "left bulb"})
    notes = read_notes(db, db.add_group([1, 2]).group_id)
    assert [(note.title, note.text) for note in notes] == [
        ("Experiment 20260101/m1/e1", ""),
        ("Experiment 20260102/m2/e1", ""),
        ("Session 20260101/m1", ""),
        ("Session 20260102/m2", ""),
        ("Mouse m1", ""),
        ("Mouse m2", "left bulb"),
    ]


def test_the_panel_shows_the_notes_as_written(app):
    panel = NotesPanel()

    def shown(*notes) -> list[str]:
        panel.show_notes(list(notes))
        text = QTextDocumentFragment.fromHtml(panel.text.text()).toPlainText()

        return [" ".join(line.split()) for line in text.splitlines() if line]

    e1 = Note("Experiment d/m1/e1", "ana, Jan 1", True, "z < 60 & up\nPMT off\n")
    e2 = Note("Experiment d/m1/e2", "", False, "")
    mouse = Note("Mouse m1", "", False, "")
    written = ["ana, Jan 1", "z < 60 & up", "PMT off"]
    assert shown(e1, mouse) == ["Experiment Flagged", *written, "Mouse m1", "none"]

    # With two experiments, which is which
    assert shown(e1, e2) == [
        "Experiment d/m1/e1 Flagged",
        *written,
        "Experiment d/m1/e2",
        "none",
    ]
