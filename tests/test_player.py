"""`odyn.app.player`: videos side by side, playing in step."""

import time

import numpy as np
import pytest

from PySide6.QtCore import QEventLoop, QPointF, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication

from odyn.app.player import Video, VideoGrid, read_frames


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def a_video(path, frames=6, height=40, width=60):
    """
    Frame i is a flat gray of 20 * (i + 1) (round 255), so frames can be told
    apart.
    """
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (width, height), isColor=False
    )

    for i in range(frames):
        writer.write(np.full((height, width), 20 * (i + 1) % 256, np.uint8))

    writer.release()

    return path


def loaded(grid, timeout_s=10):
    deadline = time.monotonic() + timeout_s

    while grid.reader is not None and grid.reader.isRunning():
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)

        if time.monotonic() > deadline:
            raise TimeoutError("the videos were not read in time")

    QApplication.processEvents()


def test_a_video_is_read_whole_and_gray(tmp_path):
    frames = read_frames(a_video(tmp_path / "a.avi", frames=4))

    assert frames.shape == (4, 40, 60) and frames.dtype == np.uint8
    assert abs(int(frames[2].mean()) - 60) <= 3

    with pytest.raises(OSError):
        read_frames(tmp_path / "missing.avi")


def test_the_videos_play_in_step(app, tmp_path):
    grid = VideoGrid()
    grid.set_videos(
        [
            Video("raw", a_video(tmp_path / "raw.avi", frames=6)),
            Video("rigid", a_video(tmp_path / "rigid.avi", frames=6), "corr 0.9"),
            Video("short", a_video(tmp_path / "short.avi", frames=4)),
        ]
    )
    loaded(grid)

    # Together, up to the shortest
    assert grid.frame_count == 4 and grid.columns.value() == 2
    grid.seek(2)
    assert [tile.index for tile in grid.tiles] == [2, 2, 2]
    grid.seek(10)
    assert grid.index == 3 and grid.position.text() == "4 / 4"

    # Playing goes round
    grid.played_from = grid.index
    grid.speed.setCurrentIndex(0)
    assert grid.frame_at(100) == 0  # 10 frames/s: one frame later
    grid.play()
    assert grid.timer.isActive() and grid.play_button.text() == "Pause"
    grid.toggle()
    assert not grid.timer.isActive()
    grid.close()


def test_zoom_and_pan_follow_on_every_tile(app, tmp_path):
    grid = VideoGrid()
    grid.set_videos([Video(n, a_video(tmp_path / f"{n}.avi")) for n in "ab"])
    loaded(grid)
    first, second = grid.tiles

    for tile in (first, second):
        tile.resize(186, 144)  # inside: 180 x 120, the frame's shape (60 x 40)

    first.zoomed.emit(4.0, QPointF(0.25, 0.25))
    assert second.view.zoom == 4.0
    assert first.source_rect() == second.source_rect()
    assert first.source_rect().width() == pytest.approx(15)

    # Zoomed in, a tile of another shape is filled: the part shown takes its
    # shape, as far as the frame goes
    for tile in (first, second):
        tile.resize(366, 144)  # inside: 360 x 120, three times wider than high

    shown = first.source_rect()
    assert (shown.width(), shown.height()) == (pytest.approx(30), pytest.approx(10))
    assert first.target_rect().width() == pytest.approx(360)

    first.panned.emit(QPointF(-1, -1))  # as far as it goes: the corner
    assert second.source_rect().topLeft().x() == pytest.approx(0)

    grid.fit()
    assert second.source_rect().width() == pytest.approx(60)  # whole, at 1
    grid.close()


def test_the_pointer_shows_on_every_other_tile(app, tmp_path):
    grid = VideoGrid()
    grid.set_videos([Video(n, a_video(tmp_path / f"{n}.avi")) for n in "ab"])
    loaded(grid)
    first, second = grid.tiles

    for tile in (first, second):
        tile.resize(186, 144)

    first.hovered.emit(QPointF(0.5, 0.25))
    assert grid.view.pointer == QPointF(0.5, 0.25)
    assert grid.view.pointer_tile is first
    at = second.tile_point(grid.view.pointer)
    target = second.target_rect()
    assert at.x() == pytest.approx(target.x() + 90)
    assert at.y() == pytest.approx(target.y() + 30)

    # Leaving a tile after entering the next keeps the next one's
    second.hovered.emit(QPointF(0.1, 0.1))
    first.hovered.emit(None)
    assert grid.view.pointer_tile is second
    second.hovered.emit(None)
    assert grid.view.pointer is None

    # Off, and kept off for the next videos
    grid.set_mirror(False)
    grid.set_videos([Video("c", a_video(tmp_path / "c.avi"))])
    assert grid.view.mirror is False
    grid.close()


def test_playing_keeps_time_whatever_the_ticks(app, tmp_path):
    from odyn.app.player import SPEEDS

    grid = VideoGrid()
    assert SPEEDS == (10, 20, 30, 60, 120, 240)

    # A tick per frame, up to the screen's refresh
    grid.speed.setCurrentIndex(SPEEDS.index(30))
    assert grid.timer.interval() == 33
    grid.speed.setCurrentIndex(SPEEDS.index(240))
    assert grid.timer.interval() == 16

    # The frame shown is the one due by the clock: a late tick skips ahead
    grid.set_videos([Video("a", a_video(tmp_path / "a.avi", frames=60))])
    loaded(grid)
    grid.seek(5)
    grid.play()
    assert grid.played_from == 5
    assert grid.frame_at(100) == 5 + 24  # 240 frames/s, 0.1 s
    assert grid.frame_at(1000) == (5 + 240) % 60

    # The slider moved while playing: on from there
    grid.slider.setValue(40)
    assert grid.played_from == 40
    grid.close()


def test_tiles_are_focused_starred_and_set_aside(app, tmp_path):
    grid = VideoGrid()
    grid.set_videos(
        [Video("raw", a_video(tmp_path / "raw.avi"), candidate=False)]
        + [Video(n, a_video(tmp_path / f"{n}.avi")) for n in "abc"]
    )
    loaded(grid)
    grid.show()
    raw, a, b, c = grid.tiles

    def names(videos):
        return [video.name for video in videos]

    # A click focuses one; Shift adds or removes one
    a.clicked.emit(False)
    c.clicked.emit(True)
    assert names(grid.focused) == ["a", "c"]
    b.clicked.emit(False)
    assert names(grid.focused) == ["b"]
    c.clicked.emit(True)
    c.clicked.emit(True)
    assert names(grid.focused) == ["b"]

    # Focused only keeps those focused then, whatever the focus after
    a.clicked.emit(True)
    grid.show_focused_only(True)
    assert names(grid.visible()) == ["a", "b"]
    grid.clear_focus()
    assert grid.focused == [] and names(grid.visible()) == ["a", "b"]
    grid.show_focused_only(False)
    assert names(grid.visible()) == ["raw", "a", "b", "c"]

    # A star stays; starring all the starred unstars them
    a.clicked.emit(False)
    grid.star_focused()
    grid.clear_focus()
    assert names(grid.starred) == ["a"]
    a.clicked.emit(False)
    b.clicked.emit(True)
    grid.star_focused()
    assert names(grid.starred) == ["a", "b"]
    grid.star_focused()
    assert grid.starred == []

    # Select all: every tile shown, for every run on the plots
    grid.focus_all()
    assert names(grid.focused) == ["raw", "a", "b", "c"]
    grid.clear_focus()

    # Hidden, in order, out of the grid and into the strip; the raw too
    c.clicked.emit(False)
    grid.set_aside_focused()
    a.clicked.emit(False)
    raw.clicked.emit(True)
    grid.set_aside_focused()
    assert names(grid.set_aside) == ["c", "raw", "a"]  # at once: grid order
    assert (c.aside_rank, a.aside_rank) == (1, 3)
    assert grid.layout_grid.indexOf(c) == -1 and grid.layout_strip.indexOf(c) == 0
    assert grid.strip.isVisible()
    assert grid.focused == []

    # Select all leaves the hidden ones hidden
    grid.focus_all()
    assert names(grid.focused) == ["b"]
    grid.clear_focus()

    # Brought back: the last one, or one clicked in the strip
    grid.bring_back()
    grid.bring_back()
    assert names(grid.set_aside) == ["c"] and a.aside_rank is None
    c.clicked.emit(False)
    assert grid.set_aside == [] and not grid.strip.isVisible()
    grid.close()


def test_a_runs_tile_shows_its_numbers_and_its_older_videos(tmp_path):
    from odyn.app.mcor_window import Run, numbers_line, raw_video, test_video

    run = Run("s128", tmp_path, corr_with_ref=0.91234, flow_px=0.5, at_limit=0.0)
    assert numbers_line(run) == "corr 0.912  flow 0.50 px"
    assert numbers_line(Run("x", tmp_path, jitter_px=float("nan"))) == ""
    assert numbers_line(Run("x", tmp_path, at_limit=0.012)) == "at limit 1.2%"

    # The flow typical and worst, and in words under the grid
    from odyn.app.mcor_window import details_line

    run = Run("s128", tmp_path, 0.91, 0.4, flow_worst_px=2.1, flow_worst_acq=17)
    assert numbers_line(run) == "corr 0.910  flow 0.40 / 2.10 px"
    assert details_line(run) == (
        "s128: correlation with the reference 0.910, residual flow 0.40 px "
        "typical, 2.10 px worst (acquisition 17)"
    )
    assert details_line(Run("raw", tmp_path)) == "raw"

    # Folders from before the raw video was apart: raw | test, and the raw
    # video in the sweep's baseline
    (tmp_path / "rigid").mkdir()
    (tmp_path / "rigid" / "e1_raw.avi").write_bytes(b"")
    (tmp_path / "e1_raw_test.avi").write_bytes(b"")
    assert raw_video(tmp_path) == tmp_path / "rigid" / "e1_raw.avi"
    assert test_video(tmp_path) == tmp_path / "e1_raw_test.avi"

    # Now: the raw video in `raw/`, and the test alone first
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "e1_raw.mp4").write_bytes(b"")
    (tmp_path / "e1_test.avi").write_bytes(b"")
    assert raw_video(tmp_path) == tmp_path / "raw" / "e1_raw.mp4"
    assert test_video(tmp_path) == tmp_path / "e1_test.avi"
    assert test_video(tmp_path / "missing") is None


def test_a_narrow_tile_leaves_its_numbers_out(app, tmp_path):
    from odyn.app.player import Video, VideoTile, View

    tile = VideoTile(
        Video("s128_o64_d6", tmp_path / "x.avi", "corr 0.912  flow 0.52 px"), View()
    )
    tile.resize(600, 300)
    assert tile.numbers_fit()
    tile.resize(150, 150)
    assert not tile.numbers_fit()
    assert tile.toolTip() == ""  # nothing pops up over the videos
    assert not VideoTile(Video("raw", tmp_path / "x.avi"), View()).numbers_fit()


def test_the_qc_window_looks_as_the_main_window(app, tmp_path):
    from odyn.app import style
    from odyn.app.mcor_window import McorWindow

    window = McorWindow("e1", 1, tmp_path, [], print)
    assert window.styleSheet() == style.window_stylesheet()

    # The steps at the left; without a full run, only the tests, the others
    # saying why
    steps = [a for a in window.left.actions() if not a.isSeparator()]
    assert [a.toolTip() for a in steps] == [
        f"{name} ({QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText)})"
        + why
        for name, key, why in (
            ("Raw check", "Ctrl+1", "\nNot downloaded yet"),
            ("Tests", "Ctrl+2", ""),
            ("Final check", "Ctrl+3", "\nNot downloaded yet"),
        )
    ]
    assert [a.isEnabled() for a in steps] == [False, True, False]
    assert window.tests_action.isChecked()

    # Every tool says its key
    tools = [a for a in window.right.actions() if a.toolTip()]
    assert all(a.toolTip().endswith(")") for a in tools)
    assert window.fit_action.shortcut() == QKeySequence("Z")
    window.close()


def test_a_long_list_does_not_widen_the_qc_window(app, tmp_path):
    from odyn.app.mcor_window import McorWindow, Run

    runs = [Run(f"s192x512_o96x256_d{n}", tmp_path / str(n)) for n in range(12)]
    window = McorWindow("e1", 1, tmp_path, runs, print, excluded=range(100, 160))
    window.show()
    window.resize(900, 700)
    assert "s192x512_o96x256_d11" in window.missing.text()
    assert window.width() == 900
    window.close()


def test_the_qc_window_is_driven_from_the_keyboard(app, tmp_path):
    from PySide6.QtTest import QTest

    from odyn.app.mcor_window import McorWindow, Run

    a_video(tmp_path / "raw" / "e1_raw.avi", frames=30)
    a_video(tmp_path / "e1_test.avi", frames=30)
    window = McorWindow("e1", 1, tmp_path, [Run("test", tmp_path)], print)
    window.show()
    window.activateWindow()
    grid = window.grid
    loaded(grid)

    QTest.keyClick(window, Qt.Key.Key_Right)
    assert grid.index == 1
    QTest.keyClick(window, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    assert grid.index == 11
    QTest.keyClick(window, Qt.Key.Key_Left)
    assert grid.index == 10
    assert grid.speed.currentText() == "240 frames/s"  # the fastest
    QTest.keyClick(window, Qt.Key.Key_A)
    assert grid.speed.currentText() == "120 frames/s"
    QTest.keyClick(window, Qt.Key.Key_Space)
    assert grid.timer.isActive()
    QTest.keyClick(window, Qt.Key.Key_Space)
    assert not grid.timer.isActive()

    # Show selected and Clear selection follow the selection; Show all
    # the view; none stays pressed
    actions = (window.only_action, window.all_action, window.clear_action)
    assert not any(action.isCheckable() for action in actions)
    assert not any(action.isEnabled() for action in actions)
    grid.tiles[1].clicked.emit(False)
    assert window.report_action.isEnabled() is False  # no plot in this folder
    QTest.keyClick(window, Qt.Key.Key_F)
    assert [v.name for v in grid.visible()] == ["test"]
    assert window.all_action.isEnabled()
    QTest.keyClick(window, Qt.Key.Key_Escape)  # the view stays
    assert grid.focused == [] and not window.only_action.isEnabled()
    assert [v.name for v in grid.visible()] == ["test"]
    QTest.keyClick(window, Qt.Key.Key_F, Qt.KeyboardModifier.ShiftModifier)
    assert len(grid.visible()) == 2 and not window.all_action.isEnabled()

    # A double click shows its tile alone; Show selected again narrows
    grid.tiles[0].double_clicked.emit()
    assert [v.name for v in grid.focused] == ["raw"]
    assert [v.name for v in grid.visible()] == ["raw"]
    window.all_action.trigger()
    window.select_action.trigger()
    window.only_action.trigger()
    grid.tiles[1].clicked.emit(False)
    window.only_action.trigger()
    assert [v.name for v in grid.visible()] == ["test"]
    window.all_action.trigger()
    window.clear_action.trigger()

    # Star, hide and undo; the raw video hides too
    grid.tiles[1].clicked.emit(False)
    QTest.keyClick(window, Qt.Key.Key_S)
    assert [v.name for v in grid.starred] == ["test"]
    grid.tiles[0].clicked.emit(False)
    assert window.aside_action.isEnabled()
    grid.tiles[1].clicked.emit(False)
    QTest.keyClick(window, Qt.Key.Key_X)
    assert [v.name for v in grid.set_aside] == ["test"]
    assert window.back_action.toolTip().startswith("Undo last hide")
    QTest.keyClick(window, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert grid.set_aside == []

    # Select all
    window.select_action.trigger()
    assert len(grid.focused) == 2

    # The mirrored pointer starts off
    assert grid.view.mirror is False
    QTest.keyClick(window, Qt.Key.Key_C)
    assert grid.view.mirror is True
    window.close()


def test_the_plots_show_the_focused_runs_on_shared_axes(app, tmp_path):
    from odyn.app.mcor_window import McorWindow, Run
    from odyn.app.plots import RAW_COLOR
    from odyn.groups import frame_map_path, write_frame_map
    from odyn.mcor_report import write_shifts_summary

    # Two acquisitions of 100 frames; the videos keep 3 of each
    raw = a_video(tmp_path / "raw" / "e1_raw.avi")
    write_frame_map(frame_map_path(raw), [4, 4, 4, 9, 9, 9], [0, 50, 99] * 2)
    runs = []

    for name, size in (("rigid", 1.0), ("s128", 3.0)):
        folder = tmp_path / name
        a_video(folder / "e1_test.avi")
        shifts = np.stack([np.linspace(0, size, 200)] * 2, axis=1)
        patches = None if name == "rigid" else (np.ones((200, 4)),) * 2
        write_shifts_summary(
            folder / "shifts_summary.npz",
            shifts,
            patches,
            [0.3] * 200,
            [0.8] * 200,
            [4, 9],
            [100, 100],
        )
        runs.append(Run(name, folder))

    a_video(tmp_path / "old" / "e1_test.avi")  # from before: no numbers
    runs.append(Run("old", tmp_path / "old"))
    window = McorWindow("e1", 1, tmp_path, runs, print)
    plots = window.plots
    assert [s.name for s in plots.series] == ["rigid", "s128"]
    assert "older tests): old" in window.missing.text()

    # Shared ranges, over every run loaded
    assert plots.ranges["dy"][1] > 3.0 and plots.ranges["dy"][0] < 0.0
    assert plots.edges.tolist() == [0, 100]
    assert plots.ranges["corr"][0] == 0  # the correlation axis starts at 0

    # Only the focused runs drawn; the marker follows the video frame
    assert plots.shown == []
    window.grid.tiles[2].clicked.emit(False)
    assert plots.shown == ["s128"]
    loaded(window.grid)
    window.grid.seek(4)  # acquisition 9, its frame 50
    assert plots.marker == 150
    assert window.grid.tiles[1].video.color is not None
    assert window.grid.tiles[0].video.color == RAW_COLOR  # as its gray line

    # One line of numbers: the run under the pointer, else the focused one
    assert window.details.text() == "s128"
    window.grid.tiles[1].hovered.emit(QPointF(0.5, 0.5))
    assert window.details.text() == "rigid"
    window.grid.tiles[1].hovered.emit(None)
    assert window.details.text() == "s128"
    window.grid.tiles[1].clicked.emit(True)
    assert window.details.text() == ""  # two focused, none hovered

    # Drawn (the picture is kept once drawn whole), marker and all
    plots.resize(400, 200)
    image = plots.grab().toImage()
    assert plots._picture is not None
    marker = plots._x(plots._rows()[0], plots.marker)
    assert image.pixelColor(int(marker), 30).alpha() > 0

    window.plots_action.trigger()
    assert not plots.isVisibleTo(window)
    window.close()


def test_the_frames_of_a_segment_fall_on_it_in_the_plots():
    import pandas as pd

    from odyn.app.mcor_window import frame_positions

    # Acquisition 4 whole, then two segments of 500 frames of acquisition 9
    # (a grab): its frames 0 to 499 and 2000 to 2499
    data = {
        "acq_ids": np.array([4, 9, 9]),
        "frame_counts": np.array([100, 500, 500]),
        "first_frames": np.array([0, 0, 2000]),
    }
    frames = pd.DataFrame({"acq_id": [4, 9, 9, 9], "frame_in_acq": [50, 0, 2000, 2499]})
    assert frame_positions(frames, data).tolist() == [50, 100, 600, 1099]

    # A frame of no segment plotted: the video is of another test
    frames = pd.DataFrame({"acq_id": [9], "frame_in_acq": [1000]})
    assert frame_positions(frames, data) is None


def a_run_folder(folder, corr):
    """
    A finished test of acquisitions 4, 9 and 12 (100 frames each; its video
    keeps 3 of each), with `corr` as their correlations with the reference.
    """
    import json

    import pandas as pd

    from odyn.groups import frame_map_path, write_frame_map
    from odyn.mcor_report import write_shifts_summary

    video = a_video(folder / "e1_test.avi", frames=9)
    write_frame_map(
        frame_map_path(video), [4] * 3 + [9] * 3 + [12] * 3, [0, 50, 99] * 3
    )
    shifts = np.stack([np.arange(300.0)] * 2, axis=1)
    write_shifts_summary(
        folder / "shifts_summary.npz", shifts, None, [], [], [4, 9, 12], [100] * 3
    )
    metrics = {"frames_at_limit": 0.0, "settings": {"run": folder.name}}
    (folder / "metrics.json").write_text(json.dumps(metrics))
    pd.DataFrame(
        {
            "position": [0, 1, 2],
            "acq_id": [4, 9, 12],
            "file": ["a.tif", "b.tif", "c.tif"],
            "test_corr_with_ref": corr,
            "test_flow_median_px": [0.2, 3.0, 0.4],
            "test_flow_p90_px": [0.5, 6.0, 0.9],
            "at_limit": [0.0, 0.0, 0.0],
        }
    ).to_csv(folder / "summary.csv", index=False)


def test_the_tests_leave_out_what_the_raw_check_excluded(app, tmp_path):
    from odyn.app.mcor_window import McorWindow, Run
    from odyn.groups import frame_map_path, write_frame_map

    raw = a_video(tmp_path / "raw" / "e1_raw.avi", frames=9)
    write_frame_map(frame_map_path(raw), [4] * 3 + [9] * 3 + [12] * 3, [0, 50, 99] * 3)
    a_run_folder(tmp_path / "rigid", [0.8, 0.1, 0.9])
    a_run_folder(tmp_path / "s128", [0.7, 0.2, 0.6])
    # The numbers of the QC view: of every acquisition
    runs = [
        Run("rigid", tmp_path / "rigid", corr_with_ref=0.8, flow_worst_px=6.0),
        Run("s128", tmp_path / "s128", corr_with_ref=0.6, flow_worst_px=6.0),
    ]

    def frames(grid):
        return [[int(round(f.mean() / 20)) for f in t.video.frames] for t in grid.tiles]

    # No raw check: every frame, the numbers as given
    window = McorWindow("e1", 1, tmp_path, runs, print)
    loaded(window.grid)
    assert frames(window.grid) == [list(range(1, 10))] * 3
    assert window.runs["rigid"] == runs[0]
    assert window.plots.frames == 300
    window.close()

    # Acquisition 9 excluded: the videos skip its frames, the numbers and
    # the plots are of 4 and 12 alone
    window = McorWindow("e1", 1, tmp_path, runs, print, left_out=[9])
    loaded(window.grid)
    assert frames(window.grid) == [[1, 2, 3, 7, 8, 9]] * 3
    rigid = window.runs["rigid"]
    assert rigid.corr_with_ref == pytest.approx(0.85) and rigid.flow_worst_px == 0.9
    assert window.grid.tiles[1].video.numbers.startswith("corr 0.850")
    assert window.plots.frames == 200 and window.plots.edges.tolist() == [0, 100]
    window.grid.seek(3)  # acquisition 12, its frame 0
    assert window.plots.marker == 100
    window.close()

    # Every test acquisition excluded: empty, with a word on why
    window = McorWindow("e1", 1, tmp_path, runs, print, left_out=[4, 9, 12])
    loaded(window.grid)
    assert window.grid.frame_count == 0
    assert all(len(tile.video.frames) == 0 for tile in window.grid.tiles)
    assert np.isnan(window.runs["rigid"].corr_with_ref)  # a median of none
    assert window.grid.tiles[1].video.numbers == ""
    assert "The raw check excluded every test acquisition" in window.missing.text()
    window.plots.resize(400, 200)
    window.plots.grab()  # draws with no frame
    window.close()

    # A raw check recorded while open: shown again, the marks kept
    window = McorWindow("e1", 1, tmp_path, runs, print)
    loaded(window.grid)
    window.grid.tiles[2].clicked.emit(False)
    window.star_action.trigger()
    window.set_status("ready to pick", left_out=[9])
    loaded(window.grid)
    assert frames(window.grid) == [[1, 2, 3, 7, 8, 9]] * 3
    assert [video.name for video in window.grid.starred] == ["s128"]
    window.close()


def test_the_full_run_page_streams_every_acquisition(app, tmp_path):
    from odyn.app.mcor_window import FULL_PAGE, TESTS_PAGE, McorWindow
    from odyn.app.player import FrameStream
    from odyn.groups import frame_map_path, write_frame_map
    from odyn.mcor_report import write_shifts_summary

    full = tmp_path / "full"
    raw = a_video(full / "G_e1_raw.avi", frames=6)
    a_video(full / "G_e1_mcor.avi", frames=6)
    write_frame_map(frame_map_path(raw), [4, 4, 4, 9, 9, 9], [0, 50, 99] * 2)
    write_shifts_summary(
        full / "shifts_summary.npz",
        np.zeros((200, 2)),
        None,
        [0.3] * 200,
        [0.8] * 200,
        [4, 9],
        [100, 100],
    )

    # Opened on the raw check, as it comes first: the raw video alone
    window = McorWindow(
        "e1", 1, tmp_path, [], print, why_closed=(None, None, "Pick a candidate first")
    )
    assert window.raw_action.isEnabled() and window.raw_action.isChecked()
    assert not window.final_action.isEnabled()
    assert window.final_action.toolTip().endswith(")\nPick a candidate first")
    assert window.pages.currentIndex() == FULL_PAGE
    grid = window.current_grid()
    assert grid is window.full_grid
    assert [tile.video.name for tile in grid.tiles] == ["raw"]
    loaded(grid)

    # Read from the file as shown, not held
    assert isinstance(grid.tiles[0].video.frames, FrameStream)
    assert grid.frame_count == 6
    grid.seek(4)
    assert window.full_info.text().startswith("Acquisition 9 (2 of 2)")
    assert "half resolution" in window.full_info.text()
    assert window.full_plots.marker == 150
    assert window.full_plots.shown == ["corrected"]
    assert not window.full_plots.isHidden() and window.plots_action.isEnabled()

    # The same selection tools as the tests; the tests' own greyed
    assert not window.report_action.isEnabled()
    assert not window.pick_action.isVisible()
    grid.tiles[0].double_clicked.emit()
    assert window.star_action.isEnabled() and window.aside_action.isEnabled()
    assert window.all_action.isEnabled()
    window.all_action.trigger()

    # A click on the plots goes to the frame shown nearest there
    plots = window.full_plots
    plots.resize(400, 200)
    rect = plots._rows()[0]
    assert plots.frame_at(rect.left()) == 0
    assert plots.frame_at(rect.left() - 10) is None
    plots.frame_clicked.emit(160.0)  # acquisition 9, past frame 50 of it
    assert grid.index == 4
    plots.frame_clicked.emit(0.0)
    assert grid.index == 0

    window.tests_action.trigger()
    assert window.pages.currentIndex() == TESTS_PAGE
    assert window.current_grid() is window.grid
    window.close()


def test_without_a_full_run_the_window_opens_on_the_tests(app, tmp_path):
    from odyn.app.mcor_window import TESTS_PAGE, McorWindow

    window = McorWindow("e1", 1, tmp_path, [], print)
    assert not window.raw_action.isEnabled()
    assert window.pages.currentIndex() == TESTS_PAGE
    window.close()


def test_the_raw_check_opens_on_the_raw_video_before_any_correction(app, tmp_path):
    from odyn.app.mcor_window import FINAL_STEP, FULL_PAGE, McorWindow
    from odyn.groups import frame_map_path, write_frame_map

    raw = a_video(tmp_path / "full" / "G_e1_raw.avi", frames=6)
    write_frame_map(frame_map_path(raw), [4, 4, 4, 9, 9, 9], [0, 50, 99] * 2)

    # The raw video alone, nothing to plot yet
    window = McorWindow("e1", 1, tmp_path, [], print, check_raw=print)
    assert window.raw_action.isEnabled() and window.raw_action.isChecked()
    assert window.pages.currentIndex() == FULL_PAGE
    assert [tile.video.name for tile in window.full_grid.tiles] == ["raw"]
    assert window.check_action.isVisible() and window.exclude_action.isEnabled()

    # No plots with nothing to plot, and G does nothing until the tests
    assert window.full_plots.isHidden() and not window.plots_action.isEnabled()
    assert window.full_missing.text() == ""

    # No final check without the corrected video, done or not: the open
    # step before it
    assert not window.final_action.isEnabled()
    window.set_status("ready for final check", (None, None, None), FINAL_STEP)
    assert not window.final_action.isEnabled() and window.tests_action.isChecked()
    assert window.final_action.toolTip().endswith("\nNot downloaded yet")
    window.close()

    window = McorWindow("e1", 1, tmp_path, [], print, at=FINAL_STEP)
    assert window.tests_action.isChecked() and not window.final_action.isEnabled()
    window.close()


def test_acquisitions_are_excluded_on_the_full_run(app, tmp_path):
    from PySide6.QtTest import QTest

    from odyn.app.mcor_window import TESTS_STEP, McorWindow
    from odyn.groups import frame_map_path, write_frame_map
    from odyn.mcor_report import write_shifts_summary

    full = tmp_path / "full"
    raw = a_video(full / "G_e1_raw.avi", frames=9)
    a_video(full / "G_e1_mcor.avi", frames=9)
    write_frame_map(frame_map_path(raw), [4] * 3 + [9] * 3 + [12] * 3, [0, 1, 2] * 3)
    write_shifts_summary(
        full / "shifts_summary.npz",
        np.zeros((30, 2)),
        None,
        [],
        [],
        [4, 9, 12],
        [10] * 3,
    )
    checked = []

    # Opened with the exclusions recorded before; the tests wait for the
    # raw check
    closed = (None, "Finish the raw check first", "Pick a candidate first")
    window = McorWindow(
        "e1",
        1,
        tmp_path,
        [],
        print,
        check_raw=checked.append,
        excluded=[12],
        why_closed=closed,
    )
    assert not window.tests_action.isEnabled()
    assert window.tests_action.toolTip().endswith("\nFinish the raw check first")
    window.show()
    window.activateWindow()
    loaded(window.full_grid)
    assert window.excluded_label.text() == "Excluded: 12"
    assert window.full_plots.excluded == [(20.0, 29.0)]
    assert window.check_action.isVisible() and not window.pick_action.isVisible()

    # E excludes the acquisition shown, again keeps it; Cmd+Z undoes
    window.full_grid.seek(4)  # acquisition 9
    QTest.keyClick(window, Qt.Key.Key_E)
    assert window.excluded == [12, 9]
    assert "Acquisition 9 (2 of 3), excluded" in window.full_info.text()
    QTest.keyClick(window, Qt.Key.Key_E)
    assert window.excluded == [12]
    QTest.keyClick(window, Qt.Key.Key_E)
    QTest.keyClick(window, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert window.excluded == [12]
    QTest.keyClick(window, Qt.Key.Key_E)

    # Finished: what is excluded goes to the record, sorted; once claimed,
    # on to the tests
    window.check_action.trigger()
    assert checked == [[9, 12]]
    window.set_status("ready to pick", (None, None, closed[2]), TESTS_STEP)
    assert window.tests_action.isEnabled() and window.tests_action.isChecked()
    assert window.current_grid() is window.grid
    window.close()


def test_the_final_check_shows_raw_and_corrected_and_approves(app, tmp_path):
    from odyn.app.mcor_window import FINAL_STEP, TESTS_STEP, McorWindow
    from odyn.groups import frame_map_path, write_frame_map

    full = tmp_path / "full"
    raw = a_video(full / "G_e1_raw.avi", frames=6)
    a_video(full / "G_e1_mcor.avi", frames=6)
    write_frame_map(frame_map_path(raw), [4] * 3 + [9] * 3, [0, 1, 2] * 2)
    checked, approved = [], []
    window = McorWindow(
        "e1",
        1,
        tmp_path,
        [],
        print,
        check_raw=checked.append,
        excluded=[9],
        approve=approved.append,
        why_closed=(None, None, "The final correction is still running"),
        at=TESTS_STEP,
    )

    # Raw check done, nothing saved yet: the tests, no final check
    assert window.tests_action.isChecked()
    assert window.raw_action.isEnabled() and not window.final_action.isEnabled()

    # Back to the raw check: its own button, not Approve; the work at the
    # same step, it stays there
    window.raw_action.trigger()
    assert window.check_action.isVisible() and not window.approve_action.isVisible()
    window.set_status("correcting", window.why_closed, TESTS_STEP)
    assert window.raw_action.isChecked()

    # The picked correction saved: raw | corrected, Approve, same exclusions
    window.set_status("ready for final check", (None, None, None), FINAL_STEP)
    assert window.final_action.isEnabled() and window.final_action.isChecked()
    tiles = window.full_grid.tiles
    assert [tile.video.name for tile in tiles] == ["raw", "corrected"]
    assert window.approve_action.isVisible() and not window.check_action.isVisible()
    assert window.exclude_action.isEnabled()

    # The raw video hides here too; Cmd+Z undoes the last of hide or exclude
    window.full_grid.tiles[0].clicked.emit(False)
    window.aside_action.trigger()
    assert [v.name for v in window.full_grid.set_aside] == ["raw"]
    window.full_grid.seek(0)  # acquisition 4
    window.exclude_action.trigger()
    assert window.back_action.toolTip().startswith("Undo last exclusion")
    window.back_action.trigger()
    assert window.excluded == [9]
    assert window.back_action.toolTip().startswith("Undo last hide")
    window.back_action.trigger()
    assert window.full_grid.set_aside == [] and not window.back_action.isEnabled()

    window.approve_action.trigger()
    assert approved == [[9]] and checked == []
    window.close()

    # Opened once saved: on the final check
    window = McorWindow("e1", 1, tmp_path, [], print, at=FINAL_STEP)
    assert window.final_action.isChecked()
    assert len(window.full_grid.tiles) == 2
    window.close()


def test_the_final_check_leaves_out_what_the_raw_check_excluded(app, tmp_path):
    from odyn.app.mcor_window import FINAL_STEP, McorWindow
    from odyn.groups import frame_map_path, write_frame_map
    from odyn.mcor_report import write_shifts_summary

    # Raw: acquisitions 4, 9 and 12; corrected: 4 and 12, as the raw check
    # excluded 9
    full = tmp_path / "full"
    raw = a_video(full / "G_e1_raw.avi", frames=9)
    corrected = a_video(full / "G_e1_mcor.avi", frames=6)
    write_frame_map(frame_map_path(raw), [4] * 3 + [9] * 3 + [12] * 3, [0, 1, 2] * 3)
    write_frame_map(frame_map_path(corrected), [4] * 3 + [12] * 3, [0, 1, 2] * 2)
    write_shifts_summary(
        full / "shifts_summary.npz", np.zeros((20, 2)), None, [], [], [4, 12], [10] * 2
    )
    approved = []
    window = McorWindow(
        "e1",
        1,
        tmp_path,
        [],
        print,
        excluded=[9],
        approve=approved.append,
        at=FINAL_STEP,
    )
    window.show()
    grid = window.full_grid
    loaded(grid)

    # Raw | corrected, the frames of the acquisitions corrected in both
    assert window.final_action.isChecked()
    assert [tile.video.name for tile in grid.tiles] == ["raw", "corrected"]
    assert grid.frame_count == 6
    grid.seek(3)
    assert window.full_info.text().startswith("Acquisition 12 (2 of 2)")

    # A note says which by its TIFF, once that was read, and never by its id
    assert window.notes.named == ""
    window.show_tiffs({9: "TIFF 3", 12: "TIFF 4"})
    assert window.full_info.text().startswith("Acquisition 12 (TIFF 4, 2 of 2)")
    assert window.notes.named == "TIFF 4"
    shown = [int(tile.video.frames[3].mean()) for tile in grid.tiles]
    assert abs(shown[0] - 140) < 5 and abs(shown[1] - 80) < 5  # frames 6 and 3
    assert window.full_plots.marker == 10

    # Its exclusions add to those of the raw check; Approve gives both
    window.exclude_action.trigger()
    assert window.excluded_label.text() == "Excluded: 9, 12"
    window.approve_action.trigger()
    assert approved == [[9, 12]]

    # The raw check still shows every raw frame, as often as asked
    for _ in range(2):
        window.raw_action.trigger()
        loaded(grid)
        assert [tile.video.name for tile in grid.tiles] == ["raw"]
        assert grid.frame_count == 9
        assert abs(int(grid.tiles[0].video.frames[3].mean()) - 80) < 5
        window.final_action.trigger()
        loaded(grid)
        assert grid.frame_count == 6

    window.close()


def test_each_check_keeps_a_draft_and_starts_from_it(app, tmp_path):
    from PySide6.QtTest import QTest

    from odyn.app.cache import DRAFT_DELAY_MS
    from odyn.app.mcor_window import FINAL_STEP, RAW_STEP, TESTS_STEP, McorWindow, Run
    from odyn.groups import frame_map_path, write_frame_map

    # Raw: acquisitions 4, 9 and 12; corrected: 4 and 12; two runs
    a_video(tmp_path / "raw" / "e1_raw.avi")
    full = tmp_path / "full"
    raw = a_video(full / "G_e1_raw.avi", frames=9)
    corrected = a_video(full / "G_e1_mcor.avi", frames=6)
    write_frame_map(frame_map_path(raw), [4] * 3 + [9] * 3 + [12] * 3, [0, 1, 2] * 3)
    write_frame_map(frame_map_path(corrected), [4] * 3 + [12] * 3, [0, 1, 2] * 2)
    runs = [Run(name, tmp_path / name) for name in ("rigid", "s128")]

    for run in runs:
        a_video(run.folder / "e1_test.avi")

    kept = []

    def window(**drafts):
        return McorWindow(
            "e1",
            1,
            tmp_path,
            runs,
            print,
            check_raw=print,
            approve=print,
            drafts=drafts.get("drafts"),
            keep=lambda step, draft: kept.append((step, draft)),
        )

    # The raw check: kept a moment after the last change
    mcor = window()
    assert mcor.raw_action.isChecked()
    loaded(mcor.full_grid)
    mcor.full_grid.seek(3)  # acquisition 9
    mcor.exclude_action.trigger()
    assert kept == [] and mcor.saving.isActive()
    mcor.full_grid.seek(0)
    mcor.exclude_action.trigger()
    QTest.qWait(DRAFT_DELAY_MS // 2)
    assert kept == []  # the last change restarts the wait
    deadline = time.monotonic() + 5

    while not kept and time.monotonic() < deadline:
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)

    assert kept == [(RAW_STEP, {"excluded": [9, 4]})]

    # The tests: the runs hidden, in order, and starred, kept on closing
    mcor.tests_action.trigger()
    names = [tile.video.name for tile in mcor.grid.tiles]
    tiles = dict(zip(names, mcor.grid.tiles))
    tiles["s128"].clicked.emit(False)
    mcor.aside_action.trigger()
    tiles["raw"].clicked.emit(False)
    mcor.aside_action.trigger()
    tiles["rigid"].clicked.emit(False)
    mcor.star_action.trigger()
    mcor.close()
    assert kept[1:] == [(TESTS_STEP, {"hidden": ["s128", "raw"], "starred": ["rigid"]})]

    # The final check: only the acquisitions excluded there; undone, kept
    # again
    kept.clear()
    mcor = window()
    mcor.final_action.trigger()
    assert mcor.final_action.isChecked()
    loaded(mcor.full_grid)
    mcor.full_grid.seek(0)  # acquisition 4, left in by the raw check
    mcor.exclude_action.trigger()
    mcor.exclude_action.trigger()
    mcor.full_grid.seek(3)  # acquisition 12
    mcor.exclude_action.trigger()
    mcor.close()
    assert kept == [(FINAL_STEP, {"excluded": [12]})]

    # Opened again from its drafts: as left, and nothing kept until changed
    kept.clear()
    drafts = {
        RAW_STEP: {"excluded": [9, 4]},
        TESTS_STEP: {"hidden": ["s128", "raw", "gone"], "starred": ["rigid"]},
        FINAL_STEP: {"excluded": [12]},
    }
    mcor = window(drafts=drafts)
    assert mcor.excluded == [9, 4, 12]
    assert [video.name for video in mcor.grid.set_aside] == ["s128", "raw"]
    assert [video.name for video in mcor.grid.starred] == ["rigid"]
    mcor.close()
    assert kept == []

    # A final check draft adds to the exclusions recorded
    mcor = McorWindow(
        "e1", 1, tmp_path, runs, print, excluded=[9], drafts={FINAL_STEP: drafts[2]}
    )
    assert mcor.excluded == [9, 12]
    mcor.close()


def test_the_saved_files_open_from_the_window(app, tmp_path, monkeypatch):
    from PySide6.QtGui import QDesktopServices

    from odyn.app.mcor_window import McorWindow
    from odyn.app.qc_rows import saved_folder

    folder = saved_folder(tmp_path, "20260304/m1/e1, 20260304/m1/e2")
    assert folder == tmp_path / "20260304" / "m1" / "e1" / "processed" / "mcor"

    # Not saved yet: greyed
    window = McorWindow("e1", 1, tmp_path, [], print, saved_folder=folder)
    assert not window.saved_action.isEnabled()
    window.close()

    folder.mkdir(parents=True)
    opened = []
    monkeypatch.setattr(
        QDesktopServices, "openUrl", lambda url: opened.append(url) or True
    )
    window = McorWindow("e1", 1, tmp_path, [], print, saved_folder=folder)
    assert window.saved_action.isEnabled()
    assert window.saved_action.shortcut().toString() == "T"
    window.saved_action.trigger()
    assert [url.toLocalFile() for url in opened] == [str(folder)]
    window.close()
