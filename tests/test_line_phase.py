"""
`odyn.line_phase`: the line phase of bidirectional scanning, measured on the
raw frames and fixed before anything reads them, by Prepare, the tests and
the final correction, with the stand-in for caiman of `conftest`.
"""

import json

import numpy as np
import pytest
import tifffile

from scipy import ndimage

from odyn.groups import frame_map_path, read_frame_map
from odyn.line_phase import fix_lines, line_offset, write_fixed
from test_mcor_prepare import written
from test_mcor_test import a_loop, two_grabs


def an_image(height=64, width=96, seed=0) -> np.ndarray:
    """Round cells on a smooth background, as a mean image has."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width]
    image = 100 + 20 * np.sin(x / 9.0) + 10 * np.cos(y / 7.0)

    for cy, cx in rng.uniform([4, 4], [height - 4, width - 4], (25, 2)):
        image += 400 * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 4.0)

    return image


def combed(frames: np.ndarray, offset: float) -> np.ndarray:
    """`frames` with the odd lines `offset` pixels to the left of the even."""
    frames = np.array(frames, np.float64)
    odd = frames[..., 1::2, :]
    shift = (0,) * (odd.ndim - 1) + (-offset,)
    frames[..., 1::2, :] = ndimage.shift(odd, shift, order=3, mode="nearest")

    return frames


def comb_the_raw_files(tmp_path, offset: float) -> None:
    """Every raw file of the experiments, recorded with a comb."""
    for path in tmp_path.rglob("raw/*.tif"):
        movie = tifffile.imread(path)
        tifffile.imwrite(path, np.rint(combed(movie, offset)).astype(movie.dtype))


def test_the_offset_is_measured_to_the_fraction_of_a_pixel():
    image = an_image()

    # None in a clean image, and nothing gained by moving the lines
    offset, gain = line_offset(image)
    assert abs(offset) < 0.1 and gain < 0.002

    for made in (3.0, -2.5, 1.25, 6.4):
        offset, gain = line_offset(combed(image, made))
        assert offset == pytest.approx(made, abs=0.1)
        assert gain > 0.01

        # Fixed, there is none left
        fixed = fix_lines(combed(image, made), offset)
        assert abs(line_offset(fixed)[0]) < 0.1


def test_fixing_moves_the_odd_lines_only():
    frames = np.stack([combed(an_image(seed=k), 3.0) for k in range(4)])

    fixed = fix_lines(frames, 3.0)

    assert fixed.dtype == np.float32 and fixed.shape == frames.shape
    np.testing.assert_array_equal(fixed[:, 0::2], frames[:, 0::2].astype(np.float32))
    assert not np.allclose(fixed[:, 1::2], frames[:, 1::2])

    # One frame alike, and with no offset the frames as given
    np.testing.assert_array_equal(fix_lines(frames[0], 3.0), fixed[0])
    assert fix_lines(frames, 0.0) is frames


def test_a_fixed_copy_is_written_a_chunk_at_a_time(tmp_path, monkeypatch):
    import odyn.line_phase as line_phase

    monkeypatch.setattr(line_phase, "CHUNK_FRAMES", 7)
    movie = np.stack([combed(an_image(seed=k), 2.0) for k in range(30)])
    movie = np.rint(movie).astype(np.uint16)
    movie[3, 5, 5] = 65535  # cubic interpolation overshoots past the top
    source = tmp_path / "raw.tif"
    tifffile.imwrite(source, movie)

    # Frames 5 to 16, the odd lines moved, in the type of the source
    target = write_fixed(source, tmp_path / "copy.tif", 2.0, first=5, frames=12)

    copy = tifffile.imread(target)
    assert copy.dtype == np.uint16 and copy.shape == (12, 64, 96)
    np.testing.assert_array_equal(copy[:, 0::2], movie[5:17, 0::2])
    expected = np.clip(np.rint(fix_lines(movie[5:17], 2.0)), 0, 65535)
    np.testing.assert_array_equal(copy, expected.astype(np.uint16))
    with tifffile.TiffFile(target) as tif:
        assert len(tif.pages) == 12  # a page a frame, as the raw files

    # Every frame, held to the range of the type; with no offset, a copy
    copy = tifffile.imread(write_fixed(source, tmp_path / "all.tif", 2.0))
    assert copy.shape == movie.shape and copy.max() == 65535
    same = tifffile.imread(write_fixed(source, tmp_path / "same.tif", 0.0, 2, 3))
    np.testing.assert_array_equal(same, movie[2:5])

    # More frames than the file has
    with pytest.raises(ValueError, match="has 30 frames, not the 31 wanted"):
        write_fixed(source, tmp_path / "more.tif", 2.0, first=1, frames=30)


# --------------------------------------------------------------------------- #
# Through motion correction
# --------------------------------------------------------------------------- #


def test_prepare_measures_the_line_phase_and_fixes_the_reference(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    comb_the_raw_files(tmp_path, 3.0)
    group = db.groups[group_id]

    path = group.prepare_mcor(test_acqs=4)

    # Measured on every acquisition, fixed by their median
    line_phase = json.loads(path.read_text())["line_phase"]
    assert line_phase["offset"] == pytest.approx(3.0, abs=0.15)
    assert line_phase["offset"] == line_phase["measured"]
    assert line_phase["gain"] > 0.01 and line_phase["limit"] == 1.0
    every = [str(i) for i in group.acquisitions.index]
    assert list(line_phase["acquisitions"]) == every
    assert (
        group.latest_output("Group.prepare_mcor")["line_offset"] == line_phase["offset"]
    )

    # The reference is of fixed frames, the raw video too
    reference = tifffile.imread(group._reference_path())
    assert abs(line_offset(reference)[0]) < 0.3
    levels = json.loads((path.parent / "raw" / "levels.json").read_text())
    assert levels["line_offset"] == line_phase["offset"]

    # Nothing copied yet; then a test reads a fixed copy of each acquisition
    assert not list((tmp_path / "caiman-temp").iterdir())
    folder = group.test_motion_correction()

    names = caiman["batches"][-1]
    assert len(names) == 4 and all(n.endswith("_f00001-00056.tif") for n in names)
    for name in names:
        copy = tifffile.imread(tmp_path / "caiman-temp" / name)
        assert abs(line_offset(copy.mean(axis=0))[0]) < 0.3

    # Its video still shows the frames of the raw video, of each acquisition
    [video] = folder.glob("*_test.avi")
    shown = read_frame_map(frame_map_path(video))
    raw = path.parent / json.loads(path.read_text())["raw"]["file"]
    assert shown.equals(read_frame_map(frame_map_path(raw)))


def test_the_final_correction_reads_fixed_copies(tmp_path, caiman):
    db, group_id = two_grabs(tmp_path, frames=600)
    comb_the_raw_files(tmp_path, -2.5)
    group = db.groups[group_id]
    offset = json.loads(group.prepare_mcor(test_acqs=4).read_text())["line_phase"]
    assert offset["offset"] == pytest.approx(-2.5, abs=0.15)

    group.final_motion_correction(batch_acqs=1)

    # One copy of each grab, each read in its batch and deleted once saved
    assert caiman["batches"] == [
        ["Baseline_00001_fixed.tif"],
        ["KetXyl_00001_fixed.tif"],
    ]
    assert not list((tmp_path / "caiman-temp").glob("*_fixed.tif"))
    call = db.latest_calls("run_motion_correction").iloc[0]
    assert call["input_line_offset"] == offset["offset"]

    # The corrected files, named for the raw files, have no comb
    files = group.mcor_files["mcor_path"].tolist()
    assert [p.split("/")[-1] for p in files] == [
        "Baseline_00001_mcor.tif",
        "KetXyl_00001_mcor.tif",
    ]
    for relative in files:
        movie = tifffile.imread(tmp_path / relative)
        assert abs(line_offset(movie.mean(axis=0))[0]) < 0.3


def test_an_experiment_without_a_comb_reads_its_raw_files(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]

    path = group.prepare_mcor(test_acqs=4)
    group.test_motion_correction()
    group.final_motion_correction()

    # Measured, nothing fixed: every run reads the raw files themselves
    line_phase = json.loads(path.read_text())["line_phase"]
    assert line_phase["offset"] == 0.0 and abs(line_phase["measured"]) < 0.3
    names = sorted(p.name for p in tmp_path.glob("20260304/m1/e1/raw/*.tif"))
    assert caiman["batches"][-1] == names
    assert all(not name.endswith("_fixed.tif") for name in caiman["batches"][-2])
    assert "line_offset" not in json.loads(
        (path.parent / "raw/levels.json").read_text()
    )


def test_prepare_fixes_an_experiment_prepared_before(tmp_path, caiman):
    from odyn.groups import FULL_FOLDER
    from odyn.qc import latest_raw_checks

    db, group_id = a_loop(tmp_path)
    comb_the_raw_files(tmp_path, 3.0)
    group = db.groups[group_id]
    path = group.prepare_mcor(test_acqs=4)

    # As Prepare left it before measuring the line phase, with a raw check
    prepared = json.loads(path.read_text())
    del prepared["line_phase"]
    path.write_text(json.dumps(prepared))
    levels = json.loads((path.parent / "raw/levels.json").read_text())
    del levels["line_offset"]
    (path.parent / "raw/levels.json").write_text(json.dumps(levels))
    group.line_offset = None
    group.check_raw()
    files = written(group)

    group.prepare_mcor(test_acqs=4)

    # Measured, and the reference and both videos built again
    line_phase = json.loads(path.read_text())["line_phase"]
    assert line_phase["offset"] == pytest.approx(3.0, abs=0.15)
    now = written(group)
    assert now[group._reference_path()] != files[group._reference_path()]
    for folder in ("raw", FULL_FOLDER):
        videos = list((path.parent / folder).glob("*_raw.avi"))
        assert videos and all(now[v] != files[v] for v in videos)
    assert latest_raw_checks(db) == {}  # a check of the video before

    # Prepare again keeps all of it, measured once
    assert group.prepare_mcor(test_acqs=4) == path
    assert written(group) == now


def test_the_limit_decides_what_is_fixed(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    comb_the_raw_files(tmp_path, 3.0)
    group = db.groups[group_id]

    # Under the limit: measured, not fixed
    path = group.prepare_mcor(test_acqs=4, line_phase_limit=5.0)
    line_phase = json.loads(path.read_text())["line_phase"]
    assert line_phase["offset"] == 0.0 and line_phase["limit"] == 5.0
    assert line_phase["measured"] == pytest.approx(3.0, abs=0.15)
    reference = group._reference_path().read_bytes()

    # A lower one fixes it, from what was measured
    group.prepare_mcor(test_acqs=4, line_phase_limit=1.0)
    again = json.loads(path.read_text())["line_phase"]
    assert again["offset"] == line_phase["measured"]
    assert again["acquisitions"] == line_phase["acquisitions"]
    assert group._reference_path().read_bytes() != reference
