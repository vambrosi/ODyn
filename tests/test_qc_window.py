"""
`odyn.app.qc_window`, offscreen: what the windows opened from the QC page
share, seen in both (the motion correction and the ROIs): the same buttons in
the same place, the card of the shortcuts of the page shown, and the notes.
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Needs Qt and the system libraries it loads: skipped where either is missing
try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLabel

except ImportError as error:  # a missing library, not a missing module
    pytest.skip(f"Qt cannot load here: {error}", allow_module_level=True)

from odyn.browse import QC_NOTES  # noqa: E402
from odyn.app.curation_window import CurationWindow  # noqa: E402
from odyn.app.mcor_window import McorWindow, Run  # noqa: E402
from odyn.app.notes import Note  # noqa: E402
from test_curation_window import files, press  # noqa: E402
from test_player import a_video  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def windows(app, tmp_path):
    """Each window with something to show, and with its decisions."""
    a_video(tmp_path / "raw" / "e1_raw.avi")
    a_video(tmp_path / "e1_test.avi")
    mean, candidates = files(tmp_path)
    opened = [
        McorWindow(
            "20260304/m1/e1",
            1,
            tmp_path,
            [Run("test", tmp_path)],
            print,
            pick=lambda run, hidden: None,
        ),
        CurationWindow(
            "20260304/m1/e1",
            1,
            mean,
            candidates,
            submit=lambda curated, counts: None,
            main_folder=tmp_path,
        ),
    ]

    for window in opened:
        window.show()

    opened[1].loader.wait()
    app.processEvents()
    app.processEvents()

    yield opened

    for window in opened:
        window.close()


def on_card(window) -> dict[str, str]:
    """What the shortcuts card lists: what each key, and the mouse, does."""
    texts = [label.text() for label in window.help.rows.findChildren(QLabel)]

    return dict(zip(texts[::2], texts[1::2]))


def test_the_title_has_the_group_before_the_experiment(windows):
    assert [window.windowTitle() for window in windows] == [
        "Motion correction: group 1, 20260304/m1/e1",
        "ROIs: group 1, 20260304/m1/e1",
    ]


def test_the_buttons_both_windows_have_are_in_the_same_place(windows):
    def named(bar) -> list[tuple[str, str]]:
        return [(a.text(), a.data()) for a in bar.actions() if a.isVisible()]

    mcor, rois = windows
    assert [named(w.right)[:2] for w in windows] == [
        [("Zoom to fit", "Z"), ("Clear selection", "Esc")]
    ] * 2
    first = [action.text() for action in (mcor.fit_action, mcor.select_action)]
    assert first == [action.text() for action in (rois.fit_action, rois.select_action)]

    # A line, the notes and the shortcuts, a line, and what ends the step
    assert [named(w.foot)[1:3] for w in windows] == [
        [("Notes", "N"), ("Shortcuts", "?")]
    ] * 2
    assert [named(w.foot)[-1] for w in windows] == [
        ("Pick candidate", "Ctrl+Return"),
        ("Submit the ROIs", "Ctrl+Return"),
    ]


def test_the_foot_stays_in_view_in_a_short_window(app, windows):
    for window in windows:
        window.resize(1000, 420)
        app.processEvents()

        def seen(bar) -> list[bool]:
            shown = [action for action in bar.actions() if action.isVisible()]
            return [bar.widgetForAction(action).isVisible() for action in shown]

        assert all(seen(window.foot)) and not all(seen(window.right))


def test_the_shortcuts_card_lists_the_page_shown(windows):
    mcor, rois = windows
    press(mcor, "?")
    assert mcor.help.isVisible()
    listed = on_card(mcor)
    assert listed["Space"] == "Play or pause" and listed["S"] == "Star"
    assert listed["Click on plots"] == "Go to frame"
    assert "Pick candidate" in listed.values()
    assert "Approve corrected files" not in listed.values()  # of another step

    # Esc puts it away, and leaves what is selected
    mcor.grid.tiles[1].clicked.emit(False)
    press(mcor, "Esc")
    assert not mcor.help.isVisible() and len(mcor.grid.focused) == 1
    press(mcor, "Esc")
    assert mcor.grid.focused == []

    # Another page has others, and showing it puts the card away
    press(rois, "?")
    assert on_card(rois)["B"] == "Switch between basin and image"
    assert "Back to average" not in on_card(rois).values()
    rois.steps.actions()[1].trigger()
    assert not rois.help.isVisible()
    press(rois, "?")
    assert on_card(rois)["A"] == "Back to average"
    assert "Switch between basin and image" not in on_card(rois).values()


def test_a_key_does_one_thing_on_each_page(windows):
    for window in windows:
        for step in window.steps.actions():
            if not step.isEnabled():
                continue

            step.trigger()
            buttons, keys, _ = window._listed()
            pressed = [one for key, _ in buttons + keys for one in key.split(", ")]
            assert sorted(set(pressed)) == sorted(pressed)  # else none of them works


def test_the_notes_open_by_themselves_if_there_are_any(windows):
    none = [Note("Experiment e1", "", False, "")]
    some = [Note("Experiment e1", "ana, 2026-03-04", True, "PMT off")]
    mcor, rois = windows
    rois.show_notes(some)
    assert rois.notes.isVisible() and rois.notes_action.isChecked()
    press(rois, "N")
    assert not rois.notes.isVisible()

    # Nothing to read: closed until asked for. Notes written since do not
    # open it, or it would come back each time something is written
    mcor.show_notes(none)
    assert not mcor.notes.isVisible()
    press(mcor, "N")
    assert mcor.notes.isVisible()
    press(mcor, "N")
    mcor.show_notes(some)
    assert not mcor.notes.isVisible() and mcor.notes.shown == some


def test_each_window_has_the_note_on_its_part_to_write(app, windows):
    empty = [Note(name, "", False, "", key) for key, name in QC_NOTES.items()]
    mcor, rois = windows
    wrote = []

    for window in windows:
        window.notes.wrote.connect(lambda *note: wrote.append(note))
        window.show_notes(empty)
        assert not window.notes.isVisible()  # nothing to read

    # A line on what is selected: a run, or a cell
    mcor.grid.tiles[1].clicked.emit(False)
    press(mcor, "W")
    box = mcor.notes.box
    assert box.isVisible() and box.hasFocus()

    # The keys of the window are now for the text
    QTest.keyClicks(box, "shakes")
    QTest.keyClick(box, Qt.Key.Key_Left)
    QTest.keyClick(box, Qt.Key.Key_Space)
    assert box.toPlainText() == "test: shake s"
    assert mcor.grid.starred == [] and mcor.grid.index == 0
    QTest.keyClick(box, Qt.Key.Key_Escape)
    assert not box.hasFocus() and len(mcor.grid.focused) == 1

    # Ctrl+Return keeps the note, and does not end the step
    picked = []
    mcor.pick = lambda run, hidden: picked.append(run)
    press(mcor, "W")
    assert box.toPlainText() == "test: shake s\ntest: "
    QTest.keyClick(box, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    assert wrote == [("test: shake s", "")] and picked == []
    assert not box.hasFocus()

    # A click anywhere else gives the keys back
    star = mcor.right.widgetForAction(mcor.star_action)

    for elsewhere, starred in ((mcor.grid.tiles[1], 0), (star, 1), (mcor.state, 1)):
        box.setFocus()
        app.processEvents()
        assert box.hasFocus()
        QTest.mouseClick(elsewhere, Qt.MouseButton.LeftButton)
        assert not box.hasFocus() and len(mcor.grid.starred) == starred

    # What was typed is kept as the window closes, but not a line only begun
    rois.click(10, 10)
    press(rois, "W")
    assert rois.notes.box.toPlainText() == "cell 1: "
    rois.notes.box.insertPlainText("blurry")
    rois.close()
    mcor.close()
    assert wrote[1:] == [("cell 1: blurry", "")]
