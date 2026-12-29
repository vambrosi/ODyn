"""
`Group.test_motion_correction`: a test on the acquisitions of Prepare, and
the report it leaves, `run_motion_correction` and the files it saves, and
the jobs on the cluster (the sweep of tests), with the stand-in for caiman
of `conftest` (which copies each TIFF as its "corrected" movie).
"""

import json
import sys

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from odyn import Database
from odyn.cluster import (
    cluster_folder,
    run_mcor_sweep,
    submit_mcor_sweep,
    submit_prepare,
    sweep_runs,
)
from odyn.registration import spread_acquisitions
from generate_data import generate


def reference_of(folder: Path) -> np.ndarray:
    """
    The reference a test named in its `metrics.json`, checked against its
    SHA-1.
    """
    import hashlib

    named = json.loads((folder / "metrics.json").read_text())["reference"]
    main = next(p for p in folder.parents if (p / ".odyn").is_dir())
    path = main / named["file"]
    assert hashlib.sha1(path.read_bytes()).hexdigest() == named["sha1"]
    assert path.parent.name == "mcor" and path.parent.parent.name == "processed"

    return tifffile.imread(path)


def a_loop(tmp_path, user="alice") -> tuple[Database, int]:
    """Eight acquisitions of loop e1, added by `user`, and its group."""
    generate(
        tmp_path,
        acquisitions=8,
        frames=56,
        height=48,
        width=40,
        start=datetime(2026, 3, 4, 9),
    )
    db = Database(tmp_path, can_create=True, user=user)
    db.set_mouse(mouse_id=1)
    session_id = db.add_session(mouse_id=1, session_date="2026-03-04")
    exp_id = db.add_experiment(
        session_id=session_id, exp_path="20260304/m1/e1", objective=20
    )

    return db, int(
        db.group_experiments.index[db.group_experiments["exp_id"] == exp_id][0]
    )


def prepared(db, group_id) -> Path:
    """
    A `prepare.json` for `group_id`, and its reference, as
    `Group.prepare_mcor` leaves them, for a submission (which only checks
    that they are there and match).
    """
    import hashlib

    group = db.groups[group_id]
    reference = group._reference_path()
    reference.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(reference, np.zeros((48, 40), np.float32))
    path = group.mcor_test_folder() / "prepare.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    named = {
        "file": reference.relative_to(db.main_folder).as_posix(),
        "sha1": hashlib.sha1(reference.read_bytes()).hexdigest(),
    }
    path.write_text(json.dumps({"group_id": group_id, "reference": named}))

    return path


def test_a_final_correction_goes_in_batches_with_one_reference(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]

    group.run_motion_correction(
        use_gui_parameters=False, is_test=False, pw_rigid=False, batch_acqs=3
    )

    # Eight acquisitions, three at a time, all to the same reference
    assert [len(names) for names in caiman["batches"]] == [3, 3, 2]
    assert sum(caiman["batches"], []) == sorted(sum(caiman["batches"], []))
    first = caiman["templates"][0]
    assert first is not None
    assert all(t is first for t in caiman["templates"])

    # Every acquisition saved and recorded, caiman's copies gone
    files = db.groups[group_id].mcor_files
    assert len(files) == 8
    assert all((tmp_path / path).is_file() for path in files["mcor_path"])
    assert not list((tmp_path / "caiman-temp").glob("*.npy"))
    saved = tifffile.imread(tmp_path / files["mcor_path"].iloc[0])
    assert saved.shape == (56, 48, 40)

    with db._locked() as con:
        used = con.execute(
            "SELECT parameters_used FROM method_calls"
            " WHERE method_name = 'Group.run_motion_correction'"
        ).fetchone()[0]
    assert json.loads(used)["batch_acqs"] == 3


def test_a_final_correction_is_saved_as_the_raw_files_are(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)

    # Overshoot as FFT shifts do: past each frame's raw range, and not whole
    stand_in = sys.modules["caiman"]
    stand_in.load = lambda path: np.load(path) * 1.5 - 100.3

    db.groups[group_id].run_motion_correction(
        use_gui_parameters=False, is_test=False, pw_rigid=False
    )

    files = db.groups[group_id].mcor_files.sort_index()
    raw_paths = db.groups[group_id].acquisitions.sort_index()["raw_path"]
    saved = tifffile.imread(tmp_path / files["mcor_path"].iloc[0])
    raw = tifffile.imread(tmp_path / raw_paths.iloc[0])

    assert saved.dtype == raw.dtype == np.int16
    # Every frame within its raw frame's range, as NoRMCorre clips
    assert (saved.min(axis=(1, 2)) >= raw.min(axis=(1, 2))).all()
    assert (saved.max(axis=(1, 2)) <= raw.max(axis=(1, 2))).all()
    expected = np.rint(
        np.clip(
            raw * 1.5 - 100.3,
            raw.min(axis=(1, 2))[:, None, None],
            raw.max(axis=(1, 2))[:, None, None],
        )
    )
    np.testing.assert_array_equal(saved, expected)

    output = db.latest_calls("run_motion_correction").iloc[0]
    assert output["output_saved_dtype"] == "int16"
    assert output["output_clipped_values"] > 0


def test_as_raw_rounds_and_counts_what_it_clips():
    from odyn.groups import as_raw

    raw = np.array([[[0, 10], [20, 30]], [[-5, 0], [5, 100]]], np.int16)
    movie = np.array(
        [[[-1.0, 10.4], [20.6, 31.0]], [[-5.0, 0.49], [4.5, 100.0]]], np.float32
    )

    saved, clipped = as_raw(movie, raw)

    assert saved.dtype == np.int16
    assert saved.tolist() == [[[0, 10], [21, 30]], [[-5, 0], [4, 100]]]
    assert clipped == 2

    with pytest.raises(ValueError, match="is"):
        as_raw(movie[:1], raw)


def test_a_final_correction_leaves_every_frames_match_to_check(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    group.run_motion_correction(
        use_gui_parameters=False, is_test=False, pw_rigid=False, batch_acqs=3
    )

    # Every frame of every acquisition, in order, raw and corrected
    folder = group.mcor_test_folder()
    full = np.load(folder / "full" / "shifts_summary.npz")
    assert full["acq_ids"].tolist() == sorted(group.acquisitions.index)
    assert len(full["corr"]) == len(full["raw_corr"]) == 8 * 56
    assert np.all(np.abs(full["corr"]) <= 1)
    # The stand-in leaves the movies as they were
    np.testing.assert_allclose(full["corr"], full["raw_corr"], atol=1e-5)

    # No means any more: the full run's videos show motion within each one
    assert not (folder / "final").exists()


def test_without_a_reference_a_final_correction_is_one_batch(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)

    # caiman then carries its template from file to file: no batches
    db.groups[group_id].run_motion_correction(
        use_gui_parameters=False,
        is_test=False,
        pw_rigid=False,
        reference_acqs=0,
        batch_acqs=3,
    )

    assert [len(names) for names in caiman["batches"]] == [8]
    assert caiman["templates"] == [None]


def test_a_test_leaves_the_files_to_judge_it_by(tmp_path, caiman, monkeypatch):
    import odyn.mcor_report as report

    db, group_id = a_loop(tmp_path)
    titles = []
    plot = report.plot_shifts
    monkeypatch.setattr(
        report,
        "plot_shifts",
        lambda *args, **kwargs: titles.append(args[-1]) or plot(*args, **kwargs),
    )

    db.groups[group_id].prepare_mcor(test_acqs=4)
    folder = db.groups[group_id].test_motion_correction(movie=False, side_by_side=True)

    name = f"20260304_m1_e1_g{group_id}"
    assert folder == db.files_folder / "cache" / "mcor-tests" / name

    # Rigid, and every acquisition aligned to the loop's own reference
    assert caiman["settings"]["pw_rigid"] is False
    assert caiman["template"].shape == (48, 40)

    summary = pd.read_csv(folder / "summary.csv")
    assert summary["position"].tolist() == spread_acquisitions(8, 4)
    assert summary["dy_median"].tolist() == [0.5] * 4
    assert tifffile.imread(folder / "side_by_side.tif").shape == (4, 48, 88)
    with tifffile.TiffFile(folder / "side_by_side.tif") as tif:
        assert len(tif.pages) == 4  # pages, not one RGB image
    # The reference: one file for the experiment, named, not copied here
    assert not (folder / "reference.tif").exists()
    assert reference_of(folder).shape == (48, 40)
    assert (folder / "shifts.png").stat().st_size > 0

    # The per-frame numbers the app plots, every frame of the test
    summary_npz = np.load(folder / "shifts_summary.npz")
    counts = summary_npz["frame_counts"]
    assert len(summary_npz["dy"]) == counts.sum() == len(summary_npz["corr"])
    assert summary_npz["acq_ids"].tolist() == summary["acq_id"].tolist()
    assert "dy_p10" not in summary_npz  # rigid: no patches
    assert titles == [f"20260304/m1/e1 — group {group_id} — test"]

    # The stand-in leaves the movie as it was: the frames are compared with
    # the reference, and the motion left is measured, for every acquisition
    assert summary["test_frame_corr_with_ref_median"].notna().all()
    assert (
        summary["test_frame_corr_with_ref_p10"]
        <= summary["test_frame_corr_with_ref_median"]
    ).all()
    assert (
        summary["test_frame_corr_with_ref_median"]
        <= summary["test_frame_corr_with_ref_p90"]
    ).all()
    assert not (folder / "means_test.tif").exists()  # side_by_side has them
    assert (summary["test_flow_median_px"] <= summary["test_flow_p90_px"]).all()
    assert tifffile.imread(folder / "flow_average.tif").shape == (48, 40)
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["flow_worst_acq_id"] in summary["acq_id"].tolist()
    assert metrics["settings"]["pw_rigid"] is False
    assert "patch_jitter_median_px" not in metrics
    assert "test_patch_jitter_median_px" not in summary
    assert tifffile.imread(folder / "flow_worst.tif").shape == (48, 40)

    call = db.latest_calls("test_motion_correction").iloc[0]
    assert call["call_flag"] == 0
    assert call["output_folder"] == folder.relative_to(tmp_path).as_posix()
    assert call["output_acq_ids"] == summary["acq_id"].tolist()
    assert db.outputs["file_path"].str.endswith(f"{name}/summary.csv").any()


def test_a_piecewise_run_has_its_own_folder_and_measures_the_patches(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    group.prepare_mcor(test_acqs=4)
    base = group.test_motion_correction(movie=False)
    reference = reference_of(base)
    caiman["template"] = None

    folder = group.test_motion_correction(
        pw_rigid=True,
        strides_um=[24, 24],
        overlap_um=[12, 12],
        max_deviation_um=3,
        run="s24_o12_d3",
        movie=False,
        keep_patch_shifts=True,
    )

    assert folder == base / "s24_o12_d3"
    assert caiman["settings"]["pw_rigid"] is True
    # The saved reference, not a new one
    np.testing.assert_array_equal(caiman["template"], reference)
    assert not (folder / "side_by_side.tif").exists()  # not by default

    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["settings"]["run"] == "s24_o12_d3"
    assert metrics["settings"]["strides_um"] == [24, 24]
    # Two patches of four move 1 px every frame: 0.5 px over the patches
    assert metrics["patch_jitter_median_px"] == 0.5
    summary = pd.read_csv(folder / "summary.csv")
    assert (summary["test_patch_jitter_p90_px"] == 0.5).all()
    # Without caiman's rigid pass, a frame's shift is its patches' median
    assert summary["dy_median"].tolist() == [0.75] * 4

    shifts = np.load(folder / "shifts.npz")
    assert shifts["patch_dy"].shape == (4 * 56, 4)

    # Without asking, the patches are measured but not kept
    folder = group.test_motion_correction(
        pw_rigid=True,
        strides_um=[24, 24],
        overlap_um=[12, 12],
        max_deviation_um=3,
        run="lean",
        movie=False,
    )
    shifts = np.load(folder / "shifts.npz")
    assert "patch_dy" not in shifts and shifts["shifts"].shape == (4 * 56, 2)
    assert "patch_jitter_median_px" in json.loads((folder / "metrics.json").read_text())


def test_a_filtered_run_filters_the_reference_too(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    group.prepare_mcor(test_acqs=4)
    base = group.test_motion_correction(movie=False)
    reference = reference_of(base)

    folder = group.test_motion_correction(
        pw_rigid=True,
        strides_um=[24, 24],
        overlap_um=[12, 12],
        max_deviation_um=3,
        gsig_filt_um=4,
        run="s24_o12_d3_g4",
        movie=False,
        side_by_side=False,
    )

    # caiman filters the frames itself; the reference it gets is filtered
    # here, and its shifts are OpenCV's (it refuses the filter otherwise)
    settings = caiman["settings"]
    assert settings["shifts_opencv"] is True
    assert settings["gSig_filt"][0] == settings["gSig_filt"][1] >= 1
    np.testing.assert_allclose(caiman["template"], reference - reference.mean())

    recorded = json.loads((folder / "metrics.json").read_text())["settings"]
    assert recorded["gsig_filt_um"] == 4 and recorded["shifts_opencv"] is True
    assert recorded["gsig_filt_px"] == settings["gSig_filt"]

    # The report compares with the reference itself, not the filtered one:
    # the same file as the run before, unchanged
    np.testing.assert_array_equal(reference_of(folder), reference)
    assert (
        json.loads((folder / "metrics.json").read_text())["reference"]
        == json.loads((base / "metrics.json").read_text())["reference"]
    )


def test_every_test_video_shares_the_raw_videos_frames_and_levels(
    tmp_path, caiman, monkeypatch
):
    from odyn.groups import Group

    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    asked = []

    def save_preview_movie(self, **kwargs):
        asked.append(kwargs)
        self.preview_levels = kwargs.get("levels") or (100.0, 900.0)
        path = Path(kwargs["save_folder"]) / f"G_{'_'.join(kwargs['grid'])}.avi"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        return path

    monkeypatch.setattr(Group, "save_preview_movie", save_preview_movie)

    # The raw video once, by Prepare, in raw/ of the tests of the experiment
    group.prepare_mcor(test_acqs=2)
    raw = group.mcor_test_folder() / "raw"
    assert asked[0]["grid"] == ["raw"] and asked[0]["save_folder"] == str(raw)
    assert asked[0]["levels"] is None
    del asked[:]

    # Each test its own, of the same frames, in its black and white
    first = group.test_motion_correction(run="r1")
    group.test_motion_correction(run="r2")
    assert [a["grid"] for a in asked] == [["test"], ["test"]]
    assert [a["levels"] for a in asked] == [[100.0, 900.0]] * 2
    assert all(a["raw_of_test"] for a in asked)
    assert [a["title"] for a in asked] == ["r1", "r2"]
    saved = json.loads((raw / "levels.json").read_text())
    assert saved["movie_levels"] == [100.0, 900.0] and len(saved["acq_ids"]) == 2
    metrics = json.loads((first / "metrics.json").read_text())
    assert metrics["movie_levels"] == [100.0, 900.0]


def test_a_video_takes_the_levels_and_the_title_it_is_given(tmp_path):
    from odyn.groups import _write_preview_movie

    movie = np.random.default_rng(0).uniform(0, 1000, (6, 64, 96)).astype(np.float32)

    levels = _write_preview_movie(
        tmp_path / "a.avi", movie, frame_rate=10, levels=(10, 20), title="s128_o64_d6"
    )
    assert levels == (10, 20)

    levels = _write_preview_movie(tmp_path / "b.avi", movie, frame_rate=10)
    assert 0 < levels[0] < levels[1] < 1000
    assert (tmp_path / "b.avi").stat().st_size > 0

    # Half the size, from the same frames and levels
    import cv2

    halved = _write_preview_movie(
        tmp_path / "c.avi", movie, frame_rate=10, um_per_px=2.0, size=0.5
    )
    assert halved == levels
    video = cv2.VideoCapture(str(tmp_path / "c.avi"))
    assert (
        video.get(cv2.CAP_PROP_FRAME_WIDTH),
        video.get(cv2.CAP_PROP_FRAME_HEIGHT),
    ) == (
        48,
        32,
    )
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == 6
    video.release()


def two_grabs(tmp_path, frames=3000) -> tuple[Database, int]:
    """
    A field of view in two grabs of `frames` frames, before and after
    anesthesia (the acquisition annotation `condition`), each its own
    experiment and named for its condition (as another lab records them),
    and their group.
    """
    for exp, name, hour in (("e1", "Baseline", 9), ("e2", "KetXyl", 10)):
        generate(
            tmp_path,
            acquisitions=1,
            frames=frames,
            height=32,
            width=40,
            motion=0,
            exp=exp,
            acq_state="grab",
            start=datetime(2026, 3, 4, hour),
        )
        raw = tmp_path / f"20260304/m1/{exp}/raw"
        [tiff] = raw.glob("*.tif")
        tiff.rename(raw / f"{name}_00001.tif")

    db = Database(tmp_path, can_create=True, user="alice")
    db.set_mouse(mouse_id=1)
    session_id = db.add_session(mouse_id=1, session_date="2026-03-04")
    exp_ids = [
        db.add_experiment(
            session_id=session_id,
            exp_path=f"20260304/m1/{exp}",
            objective=20,
            exp_type="grab",
        )
        for exp in ("e1", "e2")
    ]
    group = db.add_group(exp_ids)

    for acq_id, condition in zip(group.acquisitions.index, ("baseline", "ket/xyl")):
        db.add_annotations(
            target_type="acquisition",
            target_id=int(acq_id),
            values={"condition": condition},
        )

    return db, group.group_id


def test_a_test_on_long_acquisitions_runs_on_segments_of_them(
    tmp_path, caiman, monkeypatch
):
    import odyn.groups as groups

    db, group_id = two_grabs(tmp_path)
    group = db.groups[group_id]
    baseline, ket = (int(i) for i in group.acquisitions.index)
    labels = []
    write = groups._write_preview_movie
    monkeypatch.setattr(
        groups,
        "_write_preview_movie",
        lambda *args, **kwargs: labels.append(kwargs["frame_labels"])
        or write(*args, **kwargs),
    )

    group.prepare_mcor(test_acqs=4)
    raw_labels = labels[0]  # of the raw video of Prepare
    del labels[:]
    folder = group.test_motion_correction()

    # Six segments of 500 frames in each grab, and the test runs on two of
    # each, spread over it, read from copies of their frames
    copies = [
        "Baseline_00001_f00501-01000.tif",
        "Baseline_00001_f02001-02500.tif",
        "KetXyl_00001_f00501-01000.tif",
        "KetXyl_00001_f02001-02500.tif",
    ]
    assert caiman["batches"] == [copies]
    temp = tmp_path / "caiman-temp"
    raw = tifffile.imread(tmp_path / "20260304/m1/e1/raw/Baseline_00001.tif")
    np.testing.assert_array_equal(tifffile.imread(temp / copies[1]), raw[2000:2500])

    # A row each in the report, named for its frames, and where each starts
    # for the plots of the app
    summary = pd.read_csv(folder / "summary.csv")
    assert summary["file"].tolist() == copies
    assert summary["acq_id"].tolist() == [baseline, baseline, ket, ket]
    assert summary["position"].tolist() == [1, 4, 7, 10]
    plotted = np.load(folder / "shifts_summary.npz")
    assert plotted["first_frames"].tolist() == [500, 2000] * 2
    assert plotted["frame_counts"].tolist() == [500] * 4
    assert np.load(folder / "shifts.npz")["first_frames"].tolist() == [500, 2000] * 2
    segments = [
        [baseline, 500, 500],
        [baseline, 2000, 500],
        [ket, 500, 500],
        [ket, 2000, 500],
    ]
    assert db.latest_calls("test_motion_correction").iloc[0]["output_segments"] == (
        segments
    )

    call = db.latest_calls("run_motion_correction").iloc[0]
    assert call["input_segments"] == segments

    # The reference, by Prepare: from the middle third of each grab
    call = db.latest_calls("prepare_mcor").iloc[0]
    assert call["input_reference_segments"] == [
        [baseline, 1000, 500],
        [baseline, 1500, 500],
        [ket, 1000, 500],
        [ket, 1500, 500],
    ]
    assert call["input_reference_conditions"] == ["baseline", "ket/xyl"]

    # The videos, raw and test: the same frames of each segment, which they
    # name, and the frame maps say where they are in the grabs
    parts = [
        f"acq {baseline}  frames 501-1000",
        f"acq {baseline}  frames 2001-2500",
        f"acq {ket}  frames 501-1000",
        f"acq {ket}  frames 2001-2500",
    ]
    assert raw_labels == labels[0] == [part for part in parts for _ in range(15)]
    [video] = folder.glob("*_test.avi")
    frames = groups.read_frame_map(groups.frame_map_path(video))
    assert frames["acq_id"].tolist() == [baseline] * 30 + [ket] * 30
    assert frames["frame_in_acq"].iloc[[0, 14, 15, 29]].tolist() == [
        500,
        999,
        2000,
        2499,
    ]
    rate = float(group.experiments["frame_rate"].iloc[0])
    speed = db.latest_calls("save_preview_movie").iloc[0]["output_speed"]
    assert speed == round(30 * 2000 / (rate * 60), 1)  # 2000 frames read

    # After a restart, the names say which segments the .mmap files are
    again = Database(tmp_path, user="alice").groups[group_id]
    acq_ids, sources, _, first_frames = again._latest_test_movies()
    assert acq_ids == [baseline, baseline, ket, ket]
    assert [path.name for path in sources] == copies
    assert first_frames == [500, 2000] * 2

    # The copies go with the temporary files
    group.delete_temp_files()
    assert not list(temp.glob("*.tif"))

    # The final correction is on acquisitions still, one file each
    caiman["batches"].clear()
    full = group.final_motion_correction(batch_acqs=1)
    assert caiman["batches"] == [["Baseline_00001.tif"], ["KetXyl_00001.tif"]]
    assert pd.read_csv(full / "summary.csv")["position"].tolist() == [0, 1]
    assert "first_frames" not in np.load(full / "shifts_summary.npz")


def test_a_segment_copy_is_named_for_its_frames():
    from odyn.groups import segment_file_name, segment_in_name

    name = segment_file_name("Baseline_00001", 500, 500)
    assert name == "Baseline_00001_f00501-01000.tif"
    assert segment_in_name(name, "Baseline_00001") == (500, 500)

    # And the .mmap caiman makes of it; not that of the raw file
    mmap = "Baseline_00001_f00501-01000_rig__d1_32_d2_40_d3_1_order_F_frames_500.mmap"
    assert segment_in_name(mmap, "Baseline_00001") == (500, 500)
    assert segment_in_name("Baseline_00001_rig__d1_32.mmap", "Baseline_00001") is None
    assert segment_in_name(name, "Baseline") is None


def test_a_grab_stopped_early_is_told_apart(tmp_path, caiman):
    db, group_id = two_grabs(tmp_path)
    db.groups[group_id].prepare_mcor(test_acqs=4)
    path = tmp_path / "20260304/m1/e2/raw/KetXyl_00001.tif"
    tifffile.imwrite(path, tifffile.imread(path)[:2400])

    with pytest.raises(ValueError, match="has 2400 frames, not the 3000 its header"):
        db.groups[group_id].test_motion_correction(movie=False)


# --------------------------------------------------------------------------- #
# As a job on the cluster
# --------------------------------------------------------------------------- #


def test_jobs_keep_off_the_nodes_excluded(tmp_path, slurm):
    _, group_id = a_loop(tmp_path)
    slow = "cnode-07-[21-29],cnode-08-[24-27,29-35]"
    (tmp_path / ".odyn" / "cluster.json").write_text(
        json.dumps({"exclude_nodes": slow})
    )

    submit_prepare(tmp_path, None, group_id)

    script = (cluster_folder(tmp_path) / "jobs" / f"prepare-g{group_id}.sh").read_text()
    lines = script.splitlines()
    assert f"#SBATCH --exclude={slow}" in lines
    # With the other options, before the first command
    assert lines.index(f"#SBATCH --exclude={slow}") < lines.index("set -euo pipefail")


def test_jobs_are_charged_to_the_account_set(tmp_path, slurm):
    from odyn.cluster import ClusterConfig, tick_script

    _, group_id = a_loop(tmp_path)
    script_of = cluster_folder(tmp_path) / "jobs" / f"prepare-g{group_id}.sh"

    # Left to Slurm by default
    submit_prepare(tmp_path, None, group_id)
    assert "--account" not in script_of.read_text()
    assert "--qos" not in script_of.read_text()

    (tmp_path / ".odyn" / "cluster.json").write_text(
        json.dumps({"partition": "basic", "account": "basic", "qos": "basic"})
    )
    submit_prepare(tmp_path, None, group_id)
    chained = tick_script(tmp_path, None, ClusterConfig.read(tmp_path))

    # Every job, ticks too, with the other options before the first command
    for script in (script_of.read_text(), chained):
        lines = script.splitlines()
        assert "#SBATCH --partition=basic" in lines
        assert lines.index("#SBATCH --account=basic") < lines.index("set -euo pipefail")
        assert lines.index("#SBATCH --qos=basic") < lines.index("set -euo pipefail")


def test_a_group_that_does_not_exist_is_refused_before_anything_is_written(
    tmp_path, slurm
):
    a_loop(tmp_path)

    with pytest.raises(ValueError, match="no group 999"):
        submit_prepare(tmp_path, None, 999)

    assert not (cluster_folder(tmp_path) / "jobs").exists()
    assert "sbatch" not in (slurm.read_text() if slurm.exists() else "")


# --------------------------------------------------------------------------- #
# A sweep
# --------------------------------------------------------------------------- #

GRID = {
    "max_shift_um": [20, 20],
    "runs": [
        {"strides_um": [128, 128], "overlap_um": [64, 64], "max_deviation_um": 6},
        {"strides_um": [128, 96], "overlap_um": [32, 32], "max_deviation_um": 2.5},
        {
            "strides_um": [64, 64],
            "overlap_um": [32, 32],
            "max_deviation_um": 3,
            "run": "small",
        },
    ],
}


def test_runs_are_named_from_their_settings():
    assert [run["run"] for run in sweep_runs(GRID)] == [
        "s128_o64_d6",
        "s128x96_o32_d2.5",
        "small",
    ]

    patches = GRID["runs"][0]
    filtered = sweep_runs(
        {
            "runs": [
                {**patches, "gsig_filt_um": 4},
                {**patches, "shifts_opencv": True},
                {**patches, "gsig_filt_um": 2.5, "shifts_opencv": True},
            ]
        }
    )
    assert [run["run"] for run in filtered] == [
        "s128_o64_d6_g4",
        "s128_o64_d6_cv",
        "s128_o64_d6_g2.5",  # the filter implies OpenCV shifts
    ]
    assert filtered[0]["gsig_filt_um"] == 4 and "shifts_opencv" not in filtered[0]


@pytest.mark.parametrize(
    "runs, message",
    [
        ([], "no runs"),
        ([{**GRID["runs"][0], "gSig_filt": 3}], "Unknown run settings gSig_filt"),
        ([{"strides_um": [64, 64], "overlap_um": [32, 32]}], "no max_deviation_um"),
        ([GRID["runs"][0], GRID["runs"][0]], "s128_o64_d6"),
        ([{**GRID["runs"][0], "run": "rigid"}], "be none of 'rigid'.*: rigid"),
        ([{**GRID["runs"][0], "run": "final"}], "be none of .*'final': final"),
        ([{**GRID["runs"][0], "run": "prepare"}], "'prepare', .*: prepare"),
    ],
)
def test_a_grid_that_cannot_run_is_refused(runs, message):
    with pytest.raises(ValueError, match=message):
        sweep_runs({"runs": runs})


def numbered_jobs(tmp_path) -> None:
    """Make the stand-in `sbatch` number its jobs, from 100."""
    count = tmp_path / "job-count.txt"
    count.write_text("100")
    sbatch = tmp_path / "bin" / "sbatch"
    sbatch.write_text(
        sbatch.read_text().replace(
            "echo 4242",
            f'n=$(cat "{count}"); echo $((n + 1)) > "{count}"; echo "$n"',
        )
    )


def test_a_sweep_is_every_run_at_once_rigid_first(tmp_path, slurm):
    db, group_id = a_loop(tmp_path, user="alice")
    records = cluster_folder(tmp_path) / "mcor" / str(group_id)

    # Refused before Prepare
    with pytest.raises(FileNotFoundError, match="not prepared"):
        submit_mcor_sweep(tmp_path, None, group_id, GRID)
    assert not slurm.exists() and not records.exists()

    prepared(db, group_id)
    assert submit_mcor_sweep(tmp_path, None, group_id, GRID) == "4242"

    [array] = [
        line for line in slurm.read_text().splitlines() if line.startswith("sbatch")
    ]
    assert "--array=0-3 --output=" in array and "dependency" not in array
    assert "%x-%A_%a.out" in array
    assert "%" not in array.replace("%x-%A_%a", "")  # no throttle

    folder = cluster_folder(tmp_path)
    script = (folder / "jobs" / f"sweep-g{group_id}.sh").read_text()
    assert 'CAIMAN_TEMP="/mnt/scratch/${SLURM_JOB_ID}"' in script
    assert (
        f'run-mcor-sweep --group {group_id} --sweep 1 --task "${{SLURM_ARRAY_TASK_ID}}"'
        in script
    )
    assert "#SBATCH --time=4:00:00" in script

    sweep = json.loads((records / "sweep-1.json").read_text())
    assert (sweep["step"], sweep["user"], sweep["job_id"]) == ("sweep", "alice", "4242")
    assert sweep["job_name"] == f"odyn-sweep-main-g{group_id}"
    assert [(run["run"], run["job_id"], run["state"]) for run in sweep["runs"]] == [
        ("rigid", "4242_0", "pending"),
        ("s128_o64_d6", "4242_1", "pending"),
        ("s128x96_o32_d2.5", "4242_2", "pending"),
        ("small", "4242_3", "pending"),
    ]
    assert sweep["runs"][0]["settings"] == {
        "pw_rigid": False,
        "max_shift_um": [20, 20],
        "keep_patch_shifts": False,
    }
    assert sweep["runs"][1]["settings"]["strides_um"] == [128, 128]

    # Without a grid, the rigid run alone (the one before not finished)
    assert submit_mcor_sweep(tmp_path, None, group_id, None) == "4242"
    assert "--array=0-0 " in slurm.read_text().splitlines()[-1]
    assert sorted(p.name for p in records.iterdir()) == ["sweep-1.json", "sweep-2.json"]

    # Not submitted: not recorded
    (tmp_path / "bin" / "sbatch").write_text("#!/bin/sh\nexit 1\n")
    with pytest.raises(RuntimeError, match="sbatch failed"):
        submit_mcor_sweep(tmp_path, None, group_id, None)
    assert sorted(p.name for p in records.iterdir()) == ["sweep-1.json", "sweep-2.json"]


def test_every_run_of_a_sweep_is_a_test_on_what_prepare_left(
    tmp_path, slurm, monkeypatch
):
    from odyn.cluster import main
    from odyn.groups import Group

    db, group_id = a_loop(tmp_path, user="alice")
    prepared(db, group_id)
    submit_mcor_sweep(tmp_path, None, group_id, GRID)
    asked = []
    monkeypatch.setattr(
        Group,
        "test_motion_correction",
        lambda self, **kwargs: asked.append((self.db.user, kwargs)) or tmp_path,
    )

    # As its job runs it
    command = [str(tmp_path), "run-mcor-sweep", "--group", str(group_id)]
    assert main([*command, "--sweep", "1", "--task", "0"]) == 0
    run_mcor_sweep(tmp_path, None, group_id, 1, 2)

    # The rigid run as any other, its settings and nothing else
    (user, first), (_, second) = asked
    assert user == "alice"
    assert first == {
        "run": "rigid",
        "pw_rigid": False,
        "max_shift_um": [20, 20],
        "keep_patch_shifts": False,
    }
    assert second == {
        "run": "s128x96_o32_d2.5",
        "pw_rigid": True,
        "strides_um": [128, 96],
        "overlap_um": [32, 32],
        "max_deviation_um": 2.5,
        "max_shift_um": [20, 20],
        "keep_patch_shifts": False,
    }


def test_several_sweeps_of_a_group_are_several_records(tmp_path, slurm):
    from odyn.cluster import SWEEP_STEP, last_runs, step_jobs

    db, group_id = a_loop(tmp_path, user="alice")
    prepared(db, group_id)
    numbered_jobs(tmp_path)
    records = cluster_folder(tmp_path) / "mcor" / str(group_id)
    logs = cluster_folder(tmp_path) / "jobs"
    name = f"odyn-sweep-main-g{group_id}"

    def runs():
        return {
            run["run"]: (run["job_id"], run["state"])
            for run in last_runs(step_jobs(tmp_path, None, SWEEP_STEP)[group_id])
        }

    # The rigid run alone, then the grid while it has not finished: its
    # rigid run again
    assert submit_mcor_sweep(tmp_path, None, group_id, None) == "100"
    assert submit_mcor_sweep(tmp_path, None, group_id, GRID) == "101"
    assert "--array=0-3 " in slurm.read_text().splitlines()[-1]
    assert runs()["rigid"] == ("101_0", "stopped")  # gone, with no log

    # Finished: only the others, a record of their own, the rigid run kept
    # where it is (not copied)
    (logs / f"{name}-101_0.out").write_text("started\nfinished now\n")
    (tmp_path / "queue.txt").write_text("")
    assert submit_mcor_sweep(tmp_path, None, group_id, GRID) == "102"
    assert "--array=0-2 " in slurm.read_text().splitlines()[-1]
    third = json.loads((records / "sweep-3.json").read_text())
    assert [run["run"] for run in third["runs"]] == [
        "s128_o64_d6",
        "s128x96_o32_d2.5",
        "small",
    ]
    assert runs() == {
        "rigid": ("101_0", "finished"),
        "s128_o64_d6": ("102_0", "stopped"),  # gone from the queue, no log
        "s128x96_o32_d2.5": ("102_1", "stopped"),
        "small": ("102_2", "stopped"),
    }

    # Every sweep in its record, as it was sent
    first, second = (
        json.loads((records / f"sweep-{n}.json").read_text()) for n in (1, 2)
    )
    assert [run["job_id"] for run in first["runs"]] == ["100_0"]
    assert [run["job_id"] for run in second["runs"]] == [f"101_{n}" for n in range(4)]
    jobs = step_jobs(tmp_path, None, SWEEP_STEP)[group_id]
    assert [job["job_id"] for job in jobs] == [
        "100_0",
        *(f"101_{n}" for n in range(4)),
        *(f"102_{n}" for n in range(3)),
    ]

    # Nothing to run without other runs; a dry run records nothing
    with pytest.raises(ValueError, match="has a finished rigid run"):
        submit_mcor_sweep(tmp_path, None, group_id, None)
    assert submit_mcor_sweep(tmp_path, None, group_id, GRID, dry_run=True) is None
    assert sorted(p.name for p in records.iterdir()) == [
        "sweep-1.json",
        "sweep-2.json",
        "sweep-3.json",
    ]


def test_a_video_frame_map_says_where_each_frame_is_from(tmp_path):
    from odyn.groups import frame_map_path, read_frame_map, write_frame_map

    video = tmp_path / "e1_test.avi"
    assert frame_map_path(video) == tmp_path / "e1_test.frames.csv"
    write_frame_map(frame_map_path(video), [5, 5, 9], [0, 50, 0])
    frames = read_frame_map(frame_map_path(video))
    assert frames.values.tolist() == [[0, 5, 0], [1, 5, 50], [2, 9, 0]]
    assert read_frame_map(tmp_path / "missing.frames.csv") is None


def test_the_shifts_summary_has_the_patches_spread(tmp_path):
    from odyn.mcor_report import write_shifts_summary

    shifts = np.array([[1.0, 2.0], [1.5, 2.5], [2.0, 3.0]])
    patches = (
        np.array([[0, 1, 2, 10]] * 3, float),
        np.array([[2, 2, 2, 2]] * 3, float),
    )
    path = tmp_path / "shifts_summary.npz"
    write_shifts_summary(path, shifts, patches, [0.2] * 3, [0.5] * 3, [7], [3])
    data = np.load(path)
    assert data["dy"].tolist() == [1.0, 1.5, 2.0]
    assert data["dy_p90"][0] > data["dy_p10"][0] and data["dx_p10"][0] == 2
    assert data["raw_corr"].tolist() == pytest.approx([0.2] * 3)


def test_frame_correlations_match_the_reports(tmp_path):
    from odyn.mcor_report import _summarize, frame_correlations

    rng = np.random.default_rng(0)
    reference = rng.random((30, 40))
    movie = reference + rng.normal(0, 0.5, (150, 30, 40))
    _, expected = _summarize(movie, reference, 3)
    assert frame_correlations(movie, reference, 3, chunk=64) == pytest.approx(
        expected, abs=1e-5
    )


def test_the_full_previews_share_the_raw_levels(tmp_path, monkeypatch):
    from odyn.groups import Group

    db, group_id = a_loop(tmp_path)
    asked = []

    def save_preview_movie(self, **kwargs):
        asked.append(kwargs)
        self.preview_levels = kwargs.get("levels") or (100.0, 900.0)
        return Path(kwargs["save_folder"]) / f"G_{kwargs['grid'][0]}.avi"

    monkeypatch.setattr(Group, "save_preview_movie", save_preview_movie)
    paths = db.groups[group_id].save_full_previews(label="s128 (all)")

    assert [a["grid"] for a in asked] == [["raw"], ["mcor"]]
    assert [a["size"] for a in asked] == [0.5, 0.5]
    assert asked[1]["levels"] == (100.0, 900.0) and asked[1]["title"] == "s128 (all)"
    assert all(Path(a["save_folder"]).name == "full" for a in asked)
    assert [p.name for p in paths] == ["G_raw.avi", "G_mcor.avi"]


def test_the_raw_check_records_what_is_left_out(tmp_path):
    from odyn.app.pane_qc import _raw_check_line
    from odyn.qc import latest_raw_checks

    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    acq_ids = [int(i) for i in group.acquisitions.index]
    assert group.raw_exclusions() is None
    assert latest_raw_checks(db) == {}

    assert group.check_raw(exclude_acq_ids=[acq_ids[3], acq_ids[1]]) == sorted(
        [acq_ids[1], acq_ids[3]]
    )
    assert group.raw_exclusions() == sorted([acq_ids[1], acq_ids[3]])

    # The latest counts; one that failed does not
    group.check_raw()
    with pytest.raises(ValueError, match="not acquisitions"):
        group.check_raw(exclude_acq_ids=[9999])

    assert group.raw_exclusions() == []
    checks = db.calls[db.calls["method_name"] == "Group.check_raw"]
    standing = {"call_id": int(checks.index[1]), "excluded": []}  # the second
    assert latest_raw_checks(db) == {group_id: standing}
    assert [_raw_check_line(x) for x in (None, [], [3, 5])] == [
        "not yet",
        "done",
        "done, 2 excluded",
    ]


def test_an_approval_is_found_for_the_qc_page(tmp_path, caiman):
    from odyn.cluster import latest_approvals

    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    assert latest_approvals(db) == {}
    group.approve_mcor_files()  # nothing saved yet: not an approval
    assert latest_approvals(db) == {}

    group.run_motion_correction(use_gui_parameters=False, is_test=False, pw_rigid=False)
    acq_ids = [int(i) for i in group.acquisitions.index]
    group.approve_mcor_files(exclude_acq_ids=[acq_ids[0]])
    calls = db.latest_calls("approve_mcor_files")
    approval = latest_approvals(db)[group_id]
    assert approval["call_id"] == int(calls.index[0])
    assert approval["user"] == "alice" and approval["excluded"] == [acq_ids[0]]
    assert len(db.groups[group_id].approved_mcor_files) == len(acq_ids) - 1


def test_the_mean_images_are_each_acquisitions_mean_and_their_average(tmp_path, caiman):
    from odyn.cluster import groups_without_mean_images

    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    group.run_motion_correction(use_gui_parameters=False, is_test=False, pw_rigid=False)
    acq_ids = [int(i) for i in group.acquisitions.index]
    assert groups_without_mean_images(db) == [(group_id, "20260304/m1/e1", False)]

    # Before the approval only when asked for, and without what the raw
    # check left out
    with pytest.raises(ValueError, match="only_approved=False"):
        db.groups[group_id].save_mean_images()
    group.check_raw(exclude_acq_ids=[acq_ids[2]])
    mean_path, means_path = db.groups[group_id].save_mean_images(only_approved=False)
    assert tifffile.imread(means_path).shape == (7, 48, 40)
    output = db.groups[group_id].latest_output("Group.save_mean_images")
    assert output["acq_ids"] == acq_ids[:2] + acq_ids[3:]
    assert groups_without_mean_images(db) == []

    # Then the approved ones, in acquisition order, beside the reference
    # (the approval leaves out what the raw check left out too)
    group.approve_mcor_files(exclude_acq_ids=[acq_ids[0]])
    approved = acq_ids[1:2] + acq_ids[3:]
    group = db.groups[group_id]
    assert group.save_mean_images() == [mean_path, means_path]
    assert mean_path.parent == group._reference_path().parent
    files = group.mcor_files
    expected = np.stack(
        [
            tifffile.imread(tmp_path / str(files.loc[a, "mcor_path"])).mean(axis=0)
            for a in approved
        ]
    )
    means = tifffile.imread(means_path)
    assert means.dtype == np.float32 and means.shape == (6, 48, 40)
    np.testing.assert_allclose(means, expected, rtol=1e-6)
    average = tifffile.imread(mean_path)
    np.testing.assert_allclose(average, expected.mean(axis=0), rtol=1e-6)
    output = group.latest_output("Group.save_mean_images")
    assert output["acq_ids"] == approved
    assert output["mean"] == mean_path.relative_to(tmp_path).as_posix()
    assert not list(mean_path.parent.glob(".*.partial"))


def test_the_cellpose_candidates_come_from_the_mean_image(
    tmp_path, caiman, monkeypatch
):
    pytest.importorskip("cellpose")
    from odyn import segmentation
    from odyn.cluster import groups_without_cellpose_candidates
    from test_segmentation import known_cells

    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]

    # No mean image yet
    with pytest.raises(ValueError, match="save_mean_images"):
        group.save_cellpose_candidates()

    group.run_motion_correction(use_gui_parameters=False, is_test=False, pw_rigid=False)
    group.save_mean_images(only_approved=False)
    group = db.groups[group_id]
    assert groups_without_cellpose_candidates(db) == [(group_id, "20260304/m1/e1")]

    with pytest.raises(ValueError, match="cpdino"):
        group.save_cellpose_candidates(model="cyto3")

    with pytest.raises(FileNotFoundError, match="Cellpose weights"):
        group.save_cellpose_candidates()

    # The network, as known cells; it gets the mean image and the weights
    weights = tmp_path / ".odyn" / "segmentation" / "cpdino"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"")
    seen = {}

    def network(image, path, *, tile_px=None):
        seen.update(shape=image.shape, path=path, tile_px=tile_px)
        _, flows, prob = known_cells(*image.shape)

        return flows, prob, {"model": path.name, "tile_px": tile_px}

    monkeypatch.setattr(segmentation, "run_network", network)
    path = group.save_cellpose_candidates(tile_um=20.0)

    assert seen["shape"] == (48, 40) and seen["path"] == weights
    assert seen["tile_px"] > 0
    assert path == group._candidates_path()
    assert path.parent.name == "segmentation"
    assert path.parent.parent == group._reference_path().parent.parent
    output = group.latest_output("Group.save_cellpose_candidates")
    assert output == {
        "candidates": path.relative_to(tmp_path).as_posix(),
        "cells": 3,
        "basins": 3,
    }
    found = segmentation.read_candidates(path)
    assert found.settings["model"] == "cpdino" and found.settings["tile_um"] == 20.0
    assert not list(path.parent.glob(".*.partial"))
    assert groups_without_cellpose_candidates(db) == []
    calls = group.latest_calls("save_cellpose_candidates")
    assert calls.iloc[0]["input_model"] == "cpdino"

    # A group of deep experiments gets cpsam, and the call says so
    exp_id = int(group.experiments.index[0])
    db.add_annotations(
        target_type="experiment", target_id=exp_id, values={"depth_goal": "deep"}
    )
    weights.with_name("cpsam").write_bytes(b"")
    group = db.groups[group_id]
    group.save_cellpose_candidates()
    assert seen["path"] == weights.with_name("cpsam")
    calls = group.latest_calls("save_cellpose_candidates")
    assert calls.iloc[0]["input_model"] == "cpsam"


def test_old_experiments_are_prepared_in_batches(tmp_path, slurm, monkeypatch):
    from odyn.cluster import ClusterConfig, mcor_backfill, sweep_grid_for, tick

    # Three experiments never tested, by two people, through two objectives
    for seed, (mouse, objective, user) in enumerate(
        ((1, 20, "alice"), (2, 10, "bob"), (3, 20, "bob"))
    ):
        generate(
            tmp_path,
            acquisitions=2,
            frames=56,
            height=32,
            width=40,
            mouse=f"m{mouse}",
            seed=seed,
            start=datetime(2026, 7, mouse, 9),
        )
        db = Database(tmp_path, can_create=True, user=user)
        db.set_mouse(mouse_id=mouse)
        session_id = db.add_session(mouse_id=mouse, session_date=f"2026-07-0{mouse}")
        db.add_experiment(
            session_id=session_id,
            exp_path=f"2026070{mouse}/m{mouse}/e1",
            objective=objective,
        )

    run = {"strides_um": [96, 96], "overlap_um": [48, 48], "max_deviation_um": 6}
    grid = {"runs": [run]}

    # One grid for all, or one per objective
    assert sweep_grid_for(ClusterConfig(sweep_grid=grid), 10) == grid
    assert sweep_grid_for(ClusterConfig(sweep_grid={"20": grid}), 10) is None
    assert sweep_grid_for(ClusterConfig(), 20) is None

    # Said first; the 20x ones, oldest first, one at a time
    assert mcor_backfill(tmp_path, None, batch=1, objective=20, dry_run=True) == [
        "20260701/m1/e1 (20x, group 1): would submit Prepare",
        "1 more waiting for the next batch",
    ]
    assert not slurm.exists()  # nothing submitted

    assert mcor_backfill(tmp_path, None, batch=1, objective=20) == [
        "20260701/m1/e1 (20x, group 1): Prepare job 4242",
        "1 more waiting for the next batch",
    ]
    sent = json.loads(
        (cluster_folder(tmp_path) / "mcor" / "1" / "prepare-1.json").read_text()
    )
    assert sent["step"] == "prepare" and sent["user"] == "alice"

    # The next batch: what was sent is not again, nor an approved experiment
    monkeypatch.setattr(
        "odyn.cluster.mcor.latest_approvals", lambda db: {2: {"call_id": 1}}
    )
    assert mcor_backfill(tmp_path, None, batch=4) == [
        "20260703/m3/e1 (20x, group 3): Prepare job 4242",
    ]
    sent = json.loads(
        (cluster_folder(tmp_path) / "mcor" / "3" / "prepare-1.json").read_text()
    )
    assert sent["user"] == "bob"
    assert slurm.read_text().count("sbatch") == 2
    assert mcor_backfill(tmp_path, None, batch=4) == []

    # Once Prepare finished, the tick sweeps it, as a new experiment
    log = cluster_folder(tmp_path) / "jobs" / "odyn-prepare-main-g1-4242.out"
    log.write_text("started\nfinished now\n")
    prepared(db, 1)
    assert tick(tmp_path).tests == [
        "20260701/m1/e1: sweep submitted (group 1, job 4242)"
    ]
