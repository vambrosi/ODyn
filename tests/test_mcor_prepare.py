"""
`Group.prepare_mcor`: the test acquisitions, the reference and the raw
videos every motion correction of an experiment starts from, and its job
on the cluster, with the stand-in for caiman of `conftest`.
"""

import hashlib
import importlib
import json
import sys

import numpy as np
import pandas as pd
import pytest
import tifffile

from odyn.cluster import cluster_folder, main, submit_prepare
from odyn.groups import frame_map_path, read_frame_map
from test_mcor_test import a_loop, two_grabs


def written(group) -> dict:
    """When each file of the test folder, and the reference, was written."""
    files = [p for p in group.mcor_test_folder().rglob("*") if p.is_file()]

    return {p: p.stat().st_mtime_ns for p in [*files, group._reference_path()]}


def acquisitions_of(video) -> list[int]:
    """The acquisitions a video shows, in order, from its frame map."""
    return list(dict.fromkeys(read_frame_map(frame_map_path(video))["acq_id"]))


def test_prepare_writes_what_every_correction_starts_from(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]

    path = group.prepare_mcor(test_acqs=4)

    folder = group.mcor_test_folder()
    assert path == folder / "prepare.json"
    prepared = json.loads(path.read_text())
    every = [int(i) for i in group.acquisitions.index]
    cut = [group._segments()[i] for i in group._test_segments(4)]
    tested = [every[position] for position, _, _ in cut]
    assert prepared["group_id"] == group_id
    assert prepared["acq_ids"] == tested and "segments" not in prepared

    # The reference, named with its SHA-1
    reference = tmp_path / prepared["reference"]["file"]
    assert reference == group._reference_path()
    sha1 = hashlib.sha1(reference.read_bytes()).hexdigest()
    assert prepared["reference"]["sha1"] == sha1

    # The raw video of the test acquisitions, with its black and white
    raw = folder / prepared["raw"]["file"]
    levels = json.loads((folder / "raw" / "levels.json").read_text())
    assert levels["acq_ids"] == tested
    assert prepared["raw"]["levels"] == levels["movie_levels"]
    assert acquisitions_of(raw) == tested

    # And of every acquisition, with its frame map
    full = folder / prepared["full"]["file"]
    assert full.parent.name == "full" and full.is_file()
    assert prepared["full"]["frame_map"] == f"full/{frame_map_path(full).name}"
    assert acquisitions_of(full) == every
    assert prepared["full"]["size"] == 0.5 and len(prepared["full"]["levels"]) == 2

    # Nothing corrected, nothing copied for caiman
    assert "batches" not in caiman
    assert not list((tmp_path / "caiman-temp").iterdir())

    # A test then shows the same frames, in the same black and white, and
    # keeps the raw video
    before = raw.stat().st_mtime_ns
    test = group.test_motion_correction()
    assert raw.stat().st_mtime_ns == before
    [video] = test.glob("*_test.avi")
    shown = read_frame_map(frame_map_path(video))
    assert shown.equals(read_frame_map(frame_map_path(raw)))
    metrics = json.loads((test / "metrics.json").read_text())
    assert metrics["movie_levels"] == prepared["raw"]["levels"]


def test_a_test_refuses_without_prepare(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]

    with pytest.raises(FileNotFoundError, match="not prepared for motion correction"):
        group.test_motion_correction()

    # Nothing run, nothing written
    assert "batches" not in caiman
    assert not group.mcor_test_folder().exists()
    assert not group._reference_path().exists()

    # Nor when the reference Prepare named is gone
    group.prepare_mcor(test_acqs=4)
    group._reference_path().unlink()
    with pytest.raises(FileNotFoundError, match="The reference of .* is gone"):
        group.test_motion_correction()

    # Nor when it changed since
    tifffile.imwrite(group._reference_path(), np.ones((48, 40), np.float32))
    with pytest.raises(ValueError, match="is not the one 'prepare_mcor' saved"):
        group.test_motion_correction()


def test_a_test_runs_on_what_prepare_left(tmp_path, caiman, monkeypatch):
    from odyn.groups import Group

    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    path = group.prepare_mcor(test_acqs=4)

    # Other acquisitions, reference and levels than a test would choose
    every = [int(i) for i in group.acquisitions.index]
    chosen = [every[1], every[2], every[6]]
    reference = np.full((48, 40), 7, np.float32)
    tifffile.imwrite(group._reference_path(), reference)
    sha1 = hashlib.sha1(group._reference_path().read_bytes()).hexdigest()
    prepared = json.loads(path.read_text())
    path.write_text(
        json.dumps(
            prepared
            | {
                "acq_ids": chosen,
                "raw": {**prepared["raw"], "levels": [3, 9]},
                "reference": {**prepared["reference"], "sha1": sha1},
            }
        )
    )
    files = written(group)
    asked = []
    save = Group.save_preview_movie
    monkeypatch.setattr(
        Group,
        "save_preview_movie",
        lambda self, **kwargs: asked.append(kwargs) or save(self, **kwargs),
    )

    folder = group.test_motion_correction(run="r1")

    # Those acquisitions, aligned to that reference, nothing built again
    names = [p.name for p in tmp_path.glob("20260304/m1/e1/raw/*.tif")]
    assert caiman["batches"] == [[sorted(names)[i] for i in (1, 2, 6)]]
    np.testing.assert_array_equal(caiman["template"], reference)
    assert "input_reference_acq_ids" not in db.latest_calls("run_motion_correction")
    summary = pd.read_csv(folder / "summary.csv")
    assert summary["acq_id"].tolist() == chosen
    assert summary["position"].tolist() == [1, 2, 6]

    # Its video alone, in the black and white of Prepare; raw/ as it was
    assert [a["grid"] for a in asked] == [["test"]]
    assert asked[0]["levels"] == [3, 9]
    assert json.loads((folder / "metrics.json").read_text())["movie_levels"] == [3, 9]
    assert {p: t for p, t in written(group).items() if folder not in p.parents} == files


def test_prepare_again_keeps_what_is_there_and_writes_what_is_not(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    path = group.prepare_mcor(test_acqs=4)
    files = written(group)
    videos = len(db.latest_calls("save_preview_movie"))

    # Nothing written again
    assert group.prepare_mcor(test_acqs=4) == path
    assert written(group) == files
    assert len(db.latest_calls("save_preview_movie")) == videos

    # A video missing (a stopped run): only that one, the same again
    full = group.mcor_test_folder() / json.loads(path.read_text())["full"]["file"]
    full.unlink()
    group.prepare_mcor(test_acqs=4)
    assert full.is_file()
    assert len(db.latest_calls("save_preview_movie")) == videos + 1
    assert {p: t for p, t in written(group).items() if p.parent != full.parent} == {
        p: t for p, t in files.items() if p.parent != full.parent
    }


def test_a_raw_check_stands_while_its_raw_video_does(tmp_path, caiman):
    from odyn.groups import FULL_FOLDER
    from odyn.qc import latest_raw_checks

    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    first = int(group.acquisitions.index[0])

    # One from before Prepare, which then writes the raw video it checks
    group.check_raw()
    assert latest_raw_checks(db)[group_id]["excluded"] == []
    group.prepare_mcor(test_acqs=4)
    assert latest_raw_checks(db) == {} and group.raw_exclusions() is None

    # Prepare again, keeping that video: the check stands
    group.check_raw(exclude_acq_ids=[first])
    group.prepare_mcor(test_acqs=4)
    assert latest_raw_checks(db)[group_id]["excluded"] == [first]
    assert group.raw_exclusions() == [first]

    # Its video written again: a check of the earlier one no longer stands
    for video in (group.mcor_test_folder() / FULL_FOLDER).glob("*_raw.*"):
        video.unlink()

    group.prepare_mcor(test_acqs=4)
    assert latest_raw_checks(db) == {} and group.raw_exclusions() is None


def test_prepare_takes_the_test_acquisitions_of_the_tests_before(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    earlier = [int(i) for i in group.acquisitions.index[[0, 3, 7]]]
    raw = group.mcor_test_folder() / "raw"
    raw.mkdir(parents=True)
    (raw / "levels.json").write_text(
        json.dumps({"movie_levels": [10.0, 200.0], "acq_ids": earlier})
    )
    video = raw / group._output_name("raw", "avi")
    video.write_bytes(b"avi")

    path = group.prepare_mcor()

    # Every test of the experiment used them: the video and its levels stay
    prepared = json.loads(path.read_text())
    assert prepared["acq_ids"] == earlier
    assert prepared["raw"]["levels"] == [10.0, 200.0]
    assert video.read_bytes() == b"avi"

    # Without the video, it is written for them
    video.unlink()
    group.prepare_mcor()
    assert acquisitions_of(video) == earlier
    assert json.loads(path.read_text())["acq_ids"] == earlier


def test_prepare_keeps_the_reference_there(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    reference = group._reference_path()
    reference.parent.mkdir(parents=True)
    tifffile.imwrite(reference, np.full((48, 40), 7, np.float32))
    before = reference.read_bytes()

    prepared = json.loads(group.prepare_mcor().read_text())

    assert reference.read_bytes() == before
    assert prepared["reference"]["sha1"] == hashlib.sha1(before).hexdigest()
    assert "input_reference_acq_ids" not in db.latest_calls("prepare_mcor").columns


def test_prepare_after_an_old_whole_correction_keeps_its_files(
    tmp_path, caiman, monkeypatch
):
    from odyn.groups import Group
    from odyn.utils import record_call

    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]

    # What a whole correction left before Prepare: the reference, the raw
    # video of its test acquisitions, and the raw video of every acquisition
    # with its black and white in the output of the call that wrote it
    @record_call
    def save_full_previews(self):
        full = str(self.mcor_test_folder() / "full")
        self.save_preview_movie(grid=["raw"], save_folder=full, size=0.5, title="raw")
        self.set_output({"levels": list(self.preview_levels)})

    monkeypatch.setattr(Group, "save_full_previews", save_full_previews, raising=False)
    group.run_motion_correction(is_test=False, pw_rigid=False)
    tested = [int(i) for i in group.acquisitions.index[[1, 5]]]
    raw = group.mcor_test_folder() / "raw"
    group.save_preview_movie(
        grid=["raw"], parts=[[i, 0, 56] for i in tested], save_folder=str(raw)
    )
    (raw / "levels.json").write_text(
        json.dumps({"acq_ids": tested, "movie_levels": list(group.preview_levels)})
    )
    group.save_full_previews()
    files = written(group)

    path = group.prepare_mcor(test_acqs=4)

    # Its reference and raw videos stay; their levels are those it wrote
    assert {p: t for p, t in written(group).items() if p != path} == files
    prepared = json.loads(path.read_text())
    levels = json.loads((path.parent / "raw" / "levels.json").read_text())
    assert prepared["acq_ids"] == levels["acq_ids"] == tested
    assert prepared["raw"]["levels"] == levels["movie_levels"]
    full = group.latest_output("Group.save_full_previews")
    assert prepared["full"]["levels"] == full["levels"]


def test_prepare_needs_no_caiman(tmp_path, monkeypatch):
    # Where caiman is not installed, importing any of it fails
    for name in ("caiman", "caiman.base", "caiman.base.movies", "caiman.paths"):
        monkeypatch.setitem(sys.modules, name, None)

    db, group_id = a_loop(tmp_path, user="alice")
    command = [str(tmp_path), "run-prepare", "--group", str(group_id)]
    assert main([*command, "--user", "alice"]) == 0

    # Every file written: the reference and both raw videos
    folder = db.groups[group_id].mcor_test_folder()
    prepared = json.loads((folder / "prepare.json").read_text())
    assert (tmp_path / prepared["reference"]["file"]).is_file()
    assert acquisitions_of(folder / prepared["raw"]["file"]) == prepared["acq_ids"]
    assert len(acquisitions_of(folder / prepared["full"]["file"])) == 8

    with pytest.raises(ImportError):  # the stand-in held
        importlib.import_module("caiman")


def test_prepare_on_long_acquisitions_reads_segments_of_them(tmp_path, caiman):
    db, group_id = two_grabs(tmp_path)
    group = db.groups[group_id]
    baseline, ket = (int(i) for i in group.acquisitions.index)

    prepared = json.loads(group.prepare_mcor(test_acqs=4).read_text())

    # The segments a test runs on, read from the raw files, with no copies
    assert prepared["segments"] == [
        [baseline, 500, 500],
        [baseline, 2000, 500],
        [ket, 500, 500],
        [ket, 2000, 500],
    ]
    assert not list((tmp_path / "caiman-temp").iterdir())
    folder = group.mcor_test_folder()
    frames = read_frame_map(frame_map_path(folder / prepared["raw"]["file"]))
    assert frames["acq_id"].tolist() == [baseline] * 30 + [ket] * 30
    assert frames["frame_in_acq"].iloc[[0, 14, 15, 29]].tolist() == [
        500,
        999,
        2000,
        2499,
    ]
    assert acquisitions_of(folder / prepared["full"]["file"]) == [baseline, ket]


# --------------------------------------------------------------------------- #
# As a job on the cluster
# --------------------------------------------------------------------------- #


def test_prepare_is_a_job_of_its_own_with_no_scratch_disk(tmp_path, slurm, capsys):
    _, group_id = a_loop(tmp_path, user="alice")
    records = cluster_folder(tmp_path) / "mcor" / str(group_id)

    # A dry run shows the job and sends nothing
    command = [str(tmp_path), "prepare", "--group", str(group_id), "--dry-run"]
    assert main(command) == 0
    script = capsys.readouterr().out
    assert f"run-prepare --group {group_id} --user alice" in script
    assert "#SBATCH --cpus-per-task=2" in script and "#SBATCH --mem=64G" in script
    assert "--gres" not in script and "CAIMAN_TEMP" not in script
    assert not slurm.exists() and not records.exists()

    # Each job sent has a record of its own
    for n in (1, 2):
        assert submit_prepare(tmp_path, None, group_id) == "4242"
        sent = json.loads((records / f"prepare-{n}.json").read_text())
        assert sent["submitted_at"]
        assert {k: sent[k] for k in ("step", "job_id", "user", "state")} == {
            "step": "prepare",
            "job_id": "4242",
            "user": "alice",
            "state": "pending",
        }

    # Not a test
    from odyn.cluster import SWEEP_STEP, step_jobs

    assert step_jobs(tmp_path, None, SWEEP_STEP) == {}
    assert [
        job["job_id"] for job in step_jobs(tmp_path, None, "prepare")[group_id]
    ] == [
        "4242",
        "4242",
    ]


def test_the_prepare_job_runs_it_for_the_user_given(tmp_path, monkeypatch):
    from odyn.groups import Group

    _, group_id = a_loop(tmp_path, user="alice")
    seen = []
    monkeypatch.setattr(
        Group,
        "prepare_mcor",
        lambda self, **given: seen.append((self.group_id, self.db.user, given))
        or tmp_path,
    )
    (tmp_path / ".odyn" / "cluster.json").write_text(
        json.dumps({"by_condition": False})
    )

    command = [str(tmp_path), "run-prepare", "--group", str(group_id)]
    assert main([*command, "--user", "alice"]) == 0
    assert seen == [
        (group_id, "alice", {"by_condition": False, "line_phase_limit": 1.0})
    ]
