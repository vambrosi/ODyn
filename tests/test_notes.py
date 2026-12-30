"""
`odyn.app.notes`, offscreen: the notes and flags of a group, read from a
database (the latest of each, and none where nothing was written) and shown
in their panel, where the one on its QC is written.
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
from odyn.app.notes import Note, NotesPanel, keep_note, read_notes  # noqa: E402
from odyn.utils import show_day  # noqa: E402

MCOR, SEGMENTATION = "mcor_note", "segmentation_note"
# The notes on the QC of a group with nothing written yet
NO_QC = [
    Note("Motion correction", "", False, "", MCOR),
    Note("Segmentation", "", False, "", SEGMENTATION),
]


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
        *NO_QC,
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
        *NO_QC,
        Note("Experiment 20260101/m1/e1", f"ben, {today}", True, "second"),
        Note("Session 20260101/m1", "", False, ""),
        Note("Mouse m1", "", False, ""),
        Note("Group 1", f"ana, {today}", False, "with e1 of m2"),
    ]


def test_a_group_of_two_experiments_has_the_notes_of_both(db):
    db.add_annotations(target_type="mouse", target_id=2, values={"note": "left bulb"})
    notes = read_notes(db, db.add_group([1, 2]).group_id)
    assert [(note.title, note.text) for note in notes[2:]] == [
        ("Experiment 20260101/m1/e1", ""),
        ("Experiment 20260102/m2/e1", ""),
        ("Session 20260101/m1", ""),
        ("Session 20260102/m2", ""),
        ("Mouse m1", ""),
        ("Mouse m2", "left bulb"),
    ]


def test_the_notes_on_the_qc_stay_with_the_group(db, tmp_path):
    group_id, ben = db.add_group([1]).group_id, Database(tmp_path, user="ben")

    def keep(db, text, before) -> str:
        return keep_note(db, group_id, MCOR, text, before)

    today, first = show_day(date.today()), "rigid is enough"
    assert keep(db, first, "") == first
    assert read_notes(db, group_id)[:2] == [
        Note("Motion correction", f"ana, {today}", False, first, MCOR),
        NO_QC[1],
    ]

    # Two people go on with the note they read: the one who saves last has
    # both lines, and the first line once
    keep(ben, f"{first}\ns128 shimmers", first)
    both = keep(db, f"{first}\nacq 81 is dark", first)
    assert both == f"{first}\ns128 shimmers\nacq 81 is dark"

    # One changes what the other read, or writes as the other did
    keep(ben, "rigid is not enough", both)
    now = keep(db, "redo", both)
    assert now == "rigid is not enough\nredo"
    assert keep(ben, now, both) == now

    # Taken back, and nothing is written for a note that stays
    assert keep(db, "", now) == "" and read_notes(db, group_id)[:2] == NO_QC
    count = len(db.annotations)
    assert keep(db, "", "") == "" and len(db.annotations) == count


def test_a_project_without_the_notes_on_the_qc_has_the_others(app, db):
    with db._writing() as cur:
        cur.execute("DELETE FROM annotation_keys WHERE applies_to = 'group';")

    notes = read_notes(db, db.add_group([1]).group_id)
    assert [note.key for note in notes] == ["note"] * 3
    panel = NotesPanel(MCOR)
    panel.show_notes(notes)
    assert panel.own.isHidden()
    panel.write()  # and nothing begins
    assert panel.typed() == ""


def in_words(panel, *notes) -> list[str]:
    """The lines under the note of the panel, once it shows `notes`."""
    panel.show_notes(list(notes))
    text = QTextDocumentFragment.fromHtml(panel.text.text()).toPlainText()

    return [" ".join(line.split()) for line in text.splitlines() if line]


def test_the_panel_has_the_note_of_its_window_to_write(app):
    panel, wrote = NotesPanel(MCOR), []
    panel.wrote.connect(lambda *note: wrote.append(note))
    mcor = Note("Motion correction", "ana, Jan 1", False, "rigid is enough", MCOR)
    rois = Note("Segmentation", "ben, Jan 2", False, "blurry", SEGMENTATION)
    state, save = panel.state.text, panel.save_note.isEnabled
    assert in_words(panel, mcor, rois) == ["Segmentation", "ben, Jan 2", "blurry"]
    assert in_words(panel, mcor, NO_QC[1]) == []  # only when written
    assert (panel.typed(), state()) == ("rigid is enough", "ana, Jan 1")
    assert panel.add_name.isHidden() and not save()

    # A line about what is on screen is only begun, and not a note yet
    panel.name("s128_o64_d24")
    assert panel.add_name.text() == "s128_o64_d24"
    panel.add_name.click()
    assert panel.box.toPlainText() == "rigid is enough\ns128_o64_d24: "
    panel.add_name.click()  # once
    panel.save()
    assert panel.box.toPlainText().count("s128") == 1 and wrote == []

    panel.box.insertPlainText("shimmers")
    typed = "rigid is enough\ns128_o64_d24: shimmers"
    assert state() == "Not saved" and save()

    # What others write meanwhile does not replace what is typed here
    panel.show_notes([mcor._replace(text="", by="")])
    assert panel.typed() == typed
    panel.save_note.click()
    assert wrote == [(typed, "rigid is enough")]
    assert state() == "Saving" and not save()

    # Not written: it can be saved again
    panel.kept(typed, None)
    assert state() == "Not saved" and save()
    panel.save()
    assert len(wrote) == 2

    # Written, with what someone else wrote
    panel.kept(typed, f"{typed}\nyes")
    assert panel.typed() == f"{typed}\nyes" and not save()
    panel.save()
    assert len(wrote) == 2
    panel.show_notes([mcor._replace(text=f"{typed}\nyes", by="ben, Jan 3")])
    assert state() == "ben, Jan 3"


def test_what_is_typed_while_a_note_is_saved_goes_after_it(app):
    panel, wrote = NotesPanel(MCOR), []
    panel.wrote.connect(lambda *note: wrote.append(note))
    panel.show_notes(NO_QC)
    panel.box.insertPlainText("one")
    panel.save()
    panel.box.insertPlainText(", two")
    panel.save()  # as the window closes
    assert wrote == [("one", ""), ("one, two", "one")]

    panel.kept("one", "zero\none")
    assert panel.typed() == "one, two" and panel.state.text() == "Saving"
    panel.kept("one, two", "zero\none, two")
    assert panel.typed() == "zero\none, two" and panel.state.text() == ""


def test_a_note_that_cannot_be_written_is_to_read(app):
    panel = NotesPanel(SEGMENTATION)
    panel.read_only = True
    rois = Note("Segmentation", "ben, Jan 2", False, "blurry", SEGMENTATION)
    assert in_words(panel, rois) == ["Segmentation", "ben, Jan 2", "blurry"]
    assert panel.own.isHidden()


def test_the_panel_shows_the_notes_as_written(app):
    panel = NotesPanel(MCOR)

    def shown(*notes) -> list[str]:
        return in_words(panel, *notes)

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
