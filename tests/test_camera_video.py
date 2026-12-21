"""
`odyn.camera_video`: the camera frames of a recording, saved as NDTiff,
split into one video per burst of the frame clock by the strobes of the
sync file, and refused when the two cannot be matched.
"""

import json

import h5py
import numpy as np
import pytest

from generate_sync import generate_sync

from odyn.camera_video import CameraVideoError, convert, table_name, video_name

pytest.importorskip("ndtiff")
pytest.importorskip("imageio_ffmpeg")

HEIGHT, WIDTH = 31, 41  # odd, so the videos lose a row and a column


def write_raw(folder, count, bits=12):
    """
    `count` frames saved as Pycro-Manager saves them (an NDTiff dataset in
    `folder/run_1`), frame `i` all `i % 200` once reduced to 8 bits. Always
    16-bit images, the only kind the Python writer of NDTiff takes.
    """
    from ndtiff import NDTiffDataset

    dataset = NDTiffDataset(str(folder), name="run", writable=True)
    dataset.initialize({"Prefix": "run"})

    for i in range(count):
        image = np.full((HEIGHT, WIDTH), (i % 200) << (bits - 8), np.uint16)
        dataset.put_image({"time": i}, image, {"ElapsedTime-ms": i})

    dataset.finish()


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
