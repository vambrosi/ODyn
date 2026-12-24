"""
`odyn.camera_video`: the camera frames of a recording, saved as TIFF pages,
split into one video per burst of the frame clock by the strobes of the
sync file, and refused when the two cannot be matched. And how a recording
with the camera goes to the share (`recordings.finish_camera`, through
`sync_pending`): the videos copied beside the sync file, the raw frames
deleted after, and the camera files of a replaced recording hidden.
"""

import json

from pathlib import Path

import h5py
import numpy as np
import pytest

from generate_sync import generate_sync

from odyn.app.camera import raw_file
from odyn.camera_video import CameraVideoError, convert, table_name, video_name
from odyn.drafts.draft import Draft
from odyn.drafts.recordings import camera_pending, pending, sync_pending

pytest.importorskip("imageio_ffmpeg")

HEIGHT, WIDTH = 31, 41  # odd, so the videos lose a row and a column


def write_raw(folder, count, bits=12, name="run"):
    """
    `count` frames saved as the camera saves them (`app.camera.raw_file`, a
    TIFF page each), frame `i` all `i % 200` once reduced to 8 bits.
    """
    import tifffile

    folder.mkdir(parents=True, exist_ok=True)
    dtype = np.uint8 if bits == 8 else np.uint16

    with tifffile.TiffWriter(raw_file(folder, name), bigtiff=True) as tiff:
        for i in range(count):
            image = np.full((HEIGHT, WIDTH), (i % 200) << (bits - 8), dtype)
            tiff.write(image, contiguous=False)


def recording(tmp_path, frames_saved=None, bits=12, **options):
    """A sync file with the camera on the frame clock, and its raw frames."""
    truth = generate_sync(
        tmp_path / "m442_e1.h5", locked_camera=True, frames=20, **options
    )

    with h5py.File(truth["path"], "r+") as f:
        f.attrs["camera_bit_depth"] = bits

    raw = tmp_path / "m442_e1_camera"
    count = len(truth["camera"]) if frames_saved is None else frames_saved
    write_raw(raw, count, bits)

    return truth, raw


def video_levels(path):
    """The mean level of each frame of a video, and its size."""
    import cv2

    video = cv2.VideoCapture(str(path))
    levels, size = [], None

    while True:
        read, frame = video.read()

        if not read:
            break

        levels.append(frame[..., 0].mean())
        size = (frame.shape[1], frame.shape[0])

    video.release()

    return np.array(levels), size


def test_each_burst_gets_its_own_frames_as_a_video(tmp_path):
    truth, raw = recording(tmp_path, acquisitions=3, fragments=1)
    out = tmp_path / "camera"
    table = convert(tmp_path / "m442_e1.h5", raw, out)

    # Three acquisitions and the fragment after the first, in file order
    names = [video_name("m442_e1", block) for block in range(4)]
    assert [row["video"] for row in table["bursts"]] == names
    assert [row["fragment"] for row in table["bursts"]] == [False, True, False, False]
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [*names, table_name("m442_e1")]
    )
    assert table["ok"] and table["frames_outside_bursts"] == 0
    assert table["video_size"] == [WIDTH - 1, HEIGHT - 1]

    # Frame k of a video is frame k of its burst: the frames saved in order,
    # the 12-bit levels brought to 8 bits, at the burst frame rate (14 Hz)
    first = 0

    for row, record in zip(table["bursts"], truth["bursts"]):
        levels, size = video_levels(out / row["video"])
        expected = (first + np.arange(record["frames"])) % 200
        assert size == (WIDTH - 1, HEIGHT - 1)
        np.testing.assert_allclose(levels, expected, atol=2)
        assert row["first_camera_frame"] == first
        assert row["video_frames"] == row["camera_frames"] == record["frames"]
        assert row["fps"] == pytest.approx(1000 / truth["period"], rel=1e-3)
        first += record["frames"]

    on_disk = json.loads((out / table_name("m442_e1")).read_text())
    assert on_disk["bursts"] == table["bursts"]


def test_a_frame_the_camera_missed_is_a_problem_of_its_burst_only(tmp_path):
    truth, raw = recording(tmp_path, acquisitions=3, camera_misses=((1, 5),))
    out = tmp_path / "camera"
    table = convert(tmp_path / "m442_e1.h5", raw, out)

    rows = table["bursts"]
    assert not table["ok"]
    assert rows[1]["problem"] == "20 2P frames but 19 camera frames"
    assert "problem" not in rows[0] and "problem" not in rows[2]

    # The burst after it still starts on its own first frame
    levels, _ = video_levels(out / rows[2]["video"])
    assert rows[2]["first_camera_frame"] == 39
    assert levels[0] == pytest.approx(39, abs=2)


def test_frames_that_do_not_match_the_strobes_are_not_converted(tmp_path):
    truth, raw = recording(tmp_path, frames_saved=59, acquisitions=3)
    out = tmp_path / "camera"

    with pytest.raises(CameraVideoError, match="59 camera frames saved but 60"):
        convert(tmp_path / "m442_e1.h5", raw, out)

    assert not out.exists() or not any(out.iterdir())


def test_a_camera_set_to_8_bits_keeps_its_levels(tmp_path):
    _, raw = recording(tmp_path, bits=8, acquisitions=1)
    table = convert(tmp_path / "m442_e1.h5", raw, tmp_path / "camera")
    levels, _ = video_levels(tmp_path / "camera" / table["bursts"][0]["video"])
    assert table["bit_depth"] == 8
    np.testing.assert_allclose(levels, np.arange(20), atol=2)


def recorded(tmp_path, stem="m442_e1_2026-12-18_14-02-11", **options):
    """
    A draft with experiment e1 recorded with the camera: the sync file and
    its raw frames on this computer, nothing on the share yet.
    """
    local = tmp_path / "local" / "20261218" / "m442" / "e1" / f"{stem}.h5"
    truth = generate_sync(local, locked_camera=True, frames=20, **options)
    raw = local.with_name(f"{stem}_camera")
    write_raw(raw, len(truth["camera"]))
    draft = Draft.start(tmp_path / "drafts", mouse_id=442, date="2026-12-18")
    draft.set_part("e1")
    record = {
        "file": local.name,
        "local": str(local),
        "share": f"20261218/m442/e1/sync/{local.name}",
        "camera": {"raw": str(raw), "frames": len(truth["camera"])},
    }
    draft.add_recording("e1", record)

    return draft, record


def test_submit_puts_the_camera_videos_on_the_share_then_deletes_the_raw(
    tmp_path,
):
    draft, record = recorded(tmp_path, acquisitions=2)
    main = tmp_path / "share"
    assert list(camera_pending(draft)) == ["e1"]

    # Left alone while the recorder works on it
    assert sync_pending(main, draft, busy={record["local"]}) == {}
    assert not main.exists()

    assert sync_pending(main, draft) == {}
    camera = draft.recordings("e1")[0]["camera"]
    stem = Path(record["local"]).stem
    videos = [video_name(stem, 0), video_name(stem, 1)]
    assert camera["videos"] == videos and camera["table"] == table_name(stem)
    assert camera["ok"] and camera["problems"] == []
    assert camera["converted"] and camera["copied"] and camera["raw_deleted"]

    folder = main / "20261218" / "m442" / "e1"
    assert sorted(p.name for p in (folder / "camera").iterdir()) == sorted(
        [*videos, table_name(stem)]
    )
    assert (folder / "sync" / record["file"]).is_file()
    assert not Path(record["camera"]["raw"]).exists()
    assert (Path(record["local"]).parent / "camera" / videos[0]).is_file()
    assert camera_pending(draft) == {} and pending(draft) == {}


def test_camera_frames_that_cannot_be_placed_are_kept_and_reported(tmp_path):
    draft, record = recorded(tmp_path, acquisitions=2)
    raw = Path(record["camera"]["raw"])
    write_raw(raw, 3, name="other")  # a second file: which one is it?

    main = tmp_path / "share"
    failed = sync_pending(main, draft)
    assert "camera videos of" in failed["e1"]
    assert "More than one camera recording" in failed["e1"]

    # The sync file went anyway; the raw frames stay, for another try
    assert draft.recordings("e1")[0]["copied"]
    assert raw.is_dir() and list(camera_pending(draft)) == ["e1"]


def test_a_short_video_keeps_the_raw_frames(tmp_path, monkeypatch):
    import odyn.camera_video as camera_video

    write = camera_video._write_video
    monkeypatch.setattr(camera_video, "_write_video", lambda *args: write(*args) - 3)
    draft, record = recorded(tmp_path, acquisitions=2, camera_misses=((1, 5),))

    # The videos go to the share, but the frames they lack are only raw
    failed = sync_pending(tmp_path / "share", draft)
    assert "the videos of bursts [0, 1] are missing frames" in failed["e1"]
    camera = draft.recordings("e1")[0]["camera"]
    assert camera["copied"] and not camera.get("raw_deleted")
    assert Path(record["camera"]["raw"]).is_dir()

    # A burst keeps both of its problems
    assert camera["problems"][1] == (
        "burst 1: 20 2P frames but 19 camera frames; " "the video has 16 frames, not 19"
    )


def test_any_camera_error_is_a_failure_submit_can_pass(tmp_path, monkeypatch):
    import odyn.camera_video as camera_video

    def cut_short(*args):
        raise ValueError("failed to read 2542 bytes, got 2342")

    monkeypatch.setattr(camera_video, "convert", cut_short)
    draft, record = recorded(tmp_path, acquisitions=1)

    failed = sync_pending(tmp_path / "share", draft)
    assert "failed to read" in failed["e1"]
    assert draft.recordings("e1")[0]["copied"]  # the sync file went
    assert Path(record["camera"]["raw"]).is_dir()


def test_a_replaced_recording_hides_its_camera_videos(tmp_path):
    draft, record = recorded(tmp_path, acquisitions=1)
    main = tmp_path / "share"
    sync_pending(main, draft)
    camera = main / "20261218" / "m442" / "e1" / "camera"
    first = sorted(p.name for p in camera.iterdir())

    _, again = recorded(tmp_path / "again", stem="m442_e1_2026-12-18_14-30-00")
    draft.add_recording("e1", again)  # the first is replaced
    assert sync_pending(main, draft) == {}

    names = sorted(p.name for p in camera.iterdir())
    assert all(f".replaced-{name}" in names for name in first)
    assert draft.recordings("e1")[0]["camera"]["hidden"]
    assert video_name("m442_e1_2026-12-18_14-30-00", 0) in names
