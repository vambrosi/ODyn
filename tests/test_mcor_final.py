"""
`Group.final_motion_correction`: the correction of the acquisitions the raw
check kept after a pick, what it writes, its job on the cluster, and how
the tick sends it, runs it again and archives it once approved, with the
stand-in for caiman of `conftest` (which copies each TIFF as its
"corrected" movie).
"""

import json
import sys

import numpy as np
import pandas as pd
import pytest
import tifffile

from odyn import Database
from odyn.cluster import (
    FINAL_STEP,
    TickReport,
    cluster_folder,
    main,
    pick_candidate,
    step_jobs,
    submit_final,
    submit_reruns,
    tick,
)
from odyn.groups import frame_map_path, read_frame_map
from test_mcor_test import a_loop, prepared

RIGID = {"pw_rigid": False, "max_shift_um": [80.0, 80.0], "shifts_opencv": False}
PIECEWISE = {
    **RIGID,
    "pw_rigid": True,
    "strides_um": [128.0, 128.0],
    "overlap_um": [64.0, 64.0],
    "max_deviation_um": 6.0,
}


def a_pick(group_id, call_id=7, run="s128", settings=PIECEWISE, user="bob") -> dict:
    """A pick as `latest_picks` has it."""
    return {"call_id": call_id, "user": user, "run": run, "settings": settings}


def test_the_final_correction_saves_what_the_raw_check_kept(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    path = group.prepare_mcor(test_acqs=4)
    folder = path.parent
    before = {p: p.stat().st_mtime_ns for p in folder.rglob("*") if p.is_file()}
    every = [int(i) for i in group.acquisitions.index]
    group.check_raw(exclude_acq_ids=[every[2], every[5]])
    kept = [a for a in every if a not in (every[2], every[5])]

    full = db.groups[group_id].final_motion_correction(
        batch_acqs=4, label="rigid (all)"
    )

    # The acquisitions kept, four at a time, all to the reference of Prepare
    assert full == folder / "full"
    assert [len(names) for names in caiman["batches"]] == [4, 2]
    reference = tifffile.imread(group._reference_path())
    assert all(np.array_equal(t, reference) for t in caiman["templates"])

    # Saved and recorded, those alone; caiman's copies gone
    files = db.groups[group_id].mcor_files
    assert sorted(files.index) == kept
    assert all((tmp_path / p).is_file() for p in files["mcor_path"])
    assert not list((tmp_path / "caiman-temp").glob("*.npy"))

    # The report and the shifts of every frame, of those alone
    summary = pd.read_csv(full / "summary.csv")
    assert summary["acq_id"].tolist() == kept
    assert summary["position"].tolist() == [every.index(a) for a in kept]
    shifts = np.load(full / "shifts_summary.npz")
    assert shifts["acq_ids"].tolist() == kept
    assert len(shifts["dy"]) == len(shifts["corr"]) == 6 * 56
    assert json.loads((full / "metrics.json").read_text())["acquisitions"] == 6

    # The corrected video: the frames of the raw one of the acquisitions
    # kept, in its black and white
    prepared = json.loads(path.read_text())
    raw = read_frame_map(folder / prepared["full"]["frame_map"])
    [video] = full.glob("*_mcor.avi")
    corrected = read_frame_map(frame_map_path(video))
    expected = raw[raw["acq_id"].isin(kept)]
    assert corrected[["acq_id", "frame_in_acq"]].values.tolist() == (
        expected[["acq_id", "frame_in_acq"]].values.tolist()
    )
    shown = db.latest_calls("save_preview_movie").iloc[0]
    assert shown["output_levels"] == prepared["full"]["levels"]
    output = db.groups[group_id].latest_output("Group.final_motion_correction")
    assert output == {
        "folder": full.relative_to(tmp_path).as_posix(),
        "excluded": [every[2], every[5]],
    }

    # Nothing else in the test folder: Prepare's files as they were, and
    # nothing at the top but prepare.json
    for p, written in before.items():
        assert p.stat().st_mtime_ns == written, p
    assert [p.name for p in folder.iterdir() if p.is_file()] == ["prepare.json"]
    assert sorted(p.name for p in folder.iterdir() if p.is_dir()) == ["full", "raw"]


def test_a_piecewise_final_correction_keeps_the_spread_of_its_patches(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    group.prepare_mcor(test_acqs=4)

    full = group.final_motion_correction(
        pw_rigid=True, strides_um=[24, 24], overlap_um=[12, 12], max_deviation_um=3
    )

    shifts = np.load(full / "shifts_summary.npz")
    assert len(shifts["dy_p10"]) == len(shifts["dy"]) == 8 * 56
    assert pd.read_csv(full / "summary.csv")["dy_median"].tolist() == [0.75] * 8


def test_the_final_correction_refuses_before_prepare_or_another_reference(
    tmp_path, caiman
):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]

    with pytest.raises(FileNotFoundError, match="not prepared for motion correction"):
        group.final_motion_correction()

    group.prepare_mcor(test_acqs=4)
    tifffile.imwrite(group._reference_path(), np.ones((48, 40), np.float32))

    with pytest.raises(ValueError, match="is not the one 'prepare_mcor' saved"):
        group.final_motion_correction()

    # Nothing corrected
    assert "batches" not in caiman
    assert group.mcor_files.empty


def test_a_final_correction_stopped_partway_goes_on_from_there(tmp_path, caiman):
    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    group.prepare_mcor(test_acqs=4)
    motion = sys.modules["caiman.motion_correction"].MotionCorrect
    correct = motion.motion_correct
    calls = []

    def stopped_at_the_second(self, **kwargs):
        calls.append(1)

        if len(calls) == 2:  # the job's time limit, say
            raise RuntimeError("time limit")

        return correct(self, **kwargs)

    motion.motion_correct = stopped_at_the_second

    with pytest.raises(RuntimeError, match="time limit"):
        group.final_motion_correction(batch_acqs=3)

    # The first batch saved and written down, by the reference
    progress_file = group._progress_path()
    assert progress_file.parent == group._reference_path().parent
    progress = json.loads(progress_file.read_text())
    assert [b["batch"] for b in progress["done"]] == [1]
    assert not progress["finished"] and progress["batches"] == 3
    assert len(db.groups[group_id].mcor_files) == 3

    # Again, the same: only the batches left, and every number as if whole
    motion.motion_correct = correct
    caiman["batches"].clear()
    full = db.groups[group_id].final_motion_correction(batch_acqs=3)

    assert [len(names) for names in caiman["batches"]] == [3, 2]
    assert len(db.groups[group_id].mcor_files) == 8
    shifts = np.load(full / "shifts_summary.npz")
    assert shifts["frame_counts"].tolist() == [56] * 8
    assert len(shifts["dy"]) == len(shifts["corr"]) == 8 * 56
    every = pd.read_csv(full / "summary.csv")
    assert every["position"].tolist() == list(range(8))
    progress = json.loads(progress_file.read_text())
    assert [b["batch"] for b in progress["done"]] == [1, 2, 3]
    assert progress["finished"] and len(progress["call_ids"]) == 2
    [video] = full.glob("*_mcor.avi")
    assert len(read_frame_map(frame_map_path(video))) == 8

    # Finished: a run again (a job stopped while writing the video, say)
    # corrects nothing again, and writes the same report
    caiman["batches"].clear()
    (full / "summary.csv").unlink()
    db.groups[group_id].final_motion_correction(batch_acqs=3)
    assert caiman["batches"] == []
    assert pd.read_csv(full / "summary.csv").equals(every)

    # Another raw check, other acquisitions: it starts over
    db.groups[group_id].check_raw(
        exclude_acq_ids=[int(db.groups[group_id].acquisitions.index[0])]
    )
    db.groups[group_id].final_motion_correction(batch_acqs=3)
    assert [len(names) for names in caiman["batches"]] == [3, 3, 1]

    # And asked to: resume=False
    caiman["batches"].clear()
    db.groups[group_id].final_motion_correction(batch_acqs=3, resume=False)
    assert [len(names) for names in caiman["batches"]] == [3, 3, 1]


# --------------------------------------------------------------------------- #
# The pick, and the job on the cluster
# --------------------------------------------------------------------------- #


def test_a_picked_test_is_recorded_for_the_final_correction(tmp_path):
    from odyn.groups import candidate_settings
    from odyn.cluster import latest_picks

    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]

    # A test's report has more than the settings picked; a rigid one's
    # patches do not count
    assert (
        candidate_settings(
            {**RIGID, "run": "rigid", "max_shifts_px": [9, 9], "strides_um": [1, 1]}
        )
        == RIGID
    )

    # Every pick takes a final correction
    group.pick_mcor_candidate(run="rigid", settings=RIGID)
    group.pick_mcor_candidate(run="rigid", settings=RIGID)
    pick = latest_picks(db)[group_id]
    assert (pick["run"], pick["settings"]) == ("rigid", RIGID)
    calls = db.latest_calls("pick_mcor_candidate")
    assert calls["user"].tolist() == ["alice"] * 2
    assert "output_correct" not in calls

    with pytest.raises(ValueError, match="Unknown settings run"):
        group.pick_mcor_candidate(run="x", settings={"run": "x"})


def test_the_final_correction_is_a_job_of_its_own_for_who_picked(
    tmp_path, slurm, capsys
):
    db, group_id = a_loop(tmp_path, user="alice")
    records = cluster_folder(tmp_path) / "mcor" / str(group_id)

    # Refused before Prepare: nothing written
    with pytest.raises(FileNotFoundError, match="not prepared"):
        submit_final(tmp_path, None, group_id, a_pick(group_id))
    assert not slurm.exists() and not records.exists()

    # A dry run shows the job and records nothing
    prepared(db, group_id)
    assert (
        submit_final(tmp_path, None, group_id, a_pick(group_id), dry_run=True) is None
    )
    assert f"run-final --group {group_id} --user bob" in capsys.readouterr().out
    assert not records.exists()

    assert submit_final(tmp_path, None, group_id, a_pick(group_id)) == "4242"
    script = (cluster_folder(tmp_path) / "jobs" / f"final-g{group_id}.sh").read_text()
    # Every acquisition: a longer job (piecewise, longer still), more scratch
    assert "#SBATCH --gres=disk:200" in script
    assert "#SBATCH --time=12:00:00" in script
    assert 'CAIMAN_TEMP="/mnt/scratch/${SLURM_JOB_ID}"' in script
    assert f"run-final --group {group_id} --user bob" in script
    assert (
        f"\necho 'Final motion correction with s128 of group {group_id} "
        "(20260304/m1/e1) for bob'\n" in script
    )
    sent = json.loads((records / "final-1.json").read_text())
    assert {k: sent[k] for k in ("step", "job_id", "user", "state")} == {
        "step": "final",
        "job_id": "4242",
        "user": "bob",
        "state": "pending",
    }
    assert (sent["run"], sent["settings"], sent["pick_call_id"]) == (
        "s128",
        PIECEWISE,
        7,
    )
    assert "rerun_call_id" not in sent

    # Rigid: the shorter time
    submit_final(tmp_path, None, group_id, a_pick(group_id, settings=RIGID))
    script = (cluster_folder(tmp_path) / "jobs" / f"final-g{group_id}.sh").read_text()
    assert "#SBATCH --time=6:00:00" in script
    assert step_jobs(tmp_path, None, FINAL_STEP)[group_id][-1]["settings"] == RIGID


def test_the_final_job_runs_the_pick_of_its_record(tmp_path, slurm, monkeypatch):
    from odyn.groups import Group

    db, group_id = a_loop(tmp_path, user="alice")
    prepared(db, group_id)
    submit_final(tmp_path, None, group_id, a_pick(group_id))
    seen = []
    monkeypatch.setattr(
        Group,
        "final_motion_correction",
        lambda self, **given: seen.append((self.db.user, given)) or tmp_path,
    )
    command = [str(tmp_path), "run-final", "--group", str(group_id), "--user", "bob"]

    assert main(command) == 0
    assert seen == [("bob", {**PIECEWISE, "label": "s128 (all)"})]

    # In the batches set
    (tmp_path / ".odyn" / "cluster.json").write_text(
        json.dumps({"whole_batch_acqs": 1})
    )
    assert main(command) == 0
    assert seen[-1][1]["batch_acqs"] == 1


def test_the_tick_corrects_with_each_test_picked_once(tmp_path, slurm, monkeypatch):
    db, group_id = a_loop(tmp_path)
    prepared(db, group_id)
    run = db.groups[group_id].mcor_test_folder("s128_o64_d6")
    run.mkdir()
    (run / "metrics.json").write_text(
        json.dumps({"settings": {"run": "s128_o64_d6", **PIECEWISE}})
    )
    picker = Database(tmp_path, user="bob")
    pick_candidate(picker, group_id, "s128_o64_d6", run)
    what = "final correction with s128_o64_d6"

    # Said first, nothing sent
    assert tick(tmp_path, dry_run=True).tests == [
        f"20260304/m1/e1: would submit {what} (group {group_id})"
    ]
    assert not slurm.exists()

    # Then sent as who picked it, once
    sent = f"20260304/m1/e1: {what} submitted (group {group_id}, job 4242)"
    assert tick(tmp_path).tests == [sent]
    final = step_jobs(tmp_path, None, FINAL_STEP)[group_id][-1]
    assert final["user"] == "bob" and final["settings"] == PIECEWISE
    assert tick(tmp_path).tests == []
    assert slurm.read_text().count("sbatch") == 1

    # Refused while it runs: both would write the same files
    (tmp_path / "queue.txt").write_text("4242 RUNNING\n")
    with pytest.raises(ValueError, match="has not finished yet"):
        pick_candidate(picker, group_id, "s128_o64_d6", run)

    # Once it ended, picked again: corrected again, even with the same settings
    (tmp_path / "queue.txt").write_text("")
    log = cluster_folder(tmp_path) / "jobs" / f"odyn-final-main-g{group_id}-4242.out"
    log.write_text("started  ...\nfinished now\n")
    pick_candidate(picker, group_id, "s128_o64_d6", run)
    assert tick(tmp_path).tests == [sent]
    assert tick(tmp_path).tests == []

    # Approved after its latest pick: nothing more; picked after the
    # approval, it is checked again
    pick_candidate(picker, group_id, "s128_o64_d6", run)
    pick_id = int(db.latest_calls("pick_mcor_candidate").index[0])

    for approval, said in [(pick_id + 1, []), (pick_id - 1, [sent])]:
        monkeypatch.setattr(
            sys.modules["odyn.cluster.tick"],
            "latest_approvals",
            lambda db, approval=approval: {group_id: {"call_id": approval}},
        )
        assert tick(tmp_path).tests == said


def test_the_tick_records_which_jobs_stopped_for_the_app(tmp_path, slurm, monkeypatch):
    from odyn.cluster import (
        PREPARE_STEP,
        SWEEP_STEP,
        record_job_states,
        submit_mcor_sweep,
        submit_prepare,
    )

    db, group_id = a_loop(tmp_path)
    prepared(db, group_id)
    submit_final(tmp_path, None, group_id, a_pick(group_id))
    submit_prepare(tmp_path, None, group_id)
    submit_mcor_sweep(tmp_path, None, group_id, None)
    logs = cluster_folder(tmp_path) / "jobs"
    (logs / f"odyn-final-main-g{group_id}-4242.out").write_text("started\nKilled\n")
    (logs / f"odyn-prepare-main-g{group_id}-4242.out").write_text("started\n")
    (logs / f"odyn-sweep-main-g{group_id}-4242_0.out").write_text("started\n")

    def states():
        return [
            step_jobs(tmp_path, None, step)[group_id][-1]["state"]
            for step in (PREPARE_STEP, SWEEP_STEP, FINAL_STEP)
        ]

    # Running, then ended without finishing, as squeue says on the cluster
    (tmp_path / "queue.txt").write_text("4242 RUNNING\n4242_0 RUNNING\n")
    assert record_job_states(tmp_path, None) == 3
    assert record_job_states(tmp_path, None) == 0  # nothing new
    (tmp_path / "queue.txt").write_text("")
    assert record_job_states(tmp_path, None) == 3
    assert states() == ["stopped"] * 3

    # Every record, not only the last of a step (both Prepare jobs are 4242)
    submit_prepare(tmp_path, None, group_id)
    (logs / f"odyn-prepare-main-g{group_id}-4242.out").write_text("finished now\n")
    assert record_job_states(tmp_path, None) == 2
    records = cluster_folder(tmp_path) / "mcor" / str(group_id)
    first, second = (
        json.loads((records / f"prepare-{n}.json").read_text()) for n in (1, 2)
    )
    assert (first["state"], second["state"]) == ("finished", "finished")
    sweep = json.loads((records / "sweep-1.json").read_text())
    assert sweep["runs"][0]["state"] == "stopped"

    # Off the cluster (no squeue), the state recorded stands in
    monkeypatch.setenv("PATH", "")
    assert states() == ["finished", "stopped", "stopped"]
    assert record_job_states(tmp_path, None) == 0


def test_stopped_jobs_run_again_once_with_their_settings(tmp_path, slurm):
    from test_mcor_test import numbered_jobs

    from odyn.cluster import (
        PREPARE_STEP,
        SWEEP_STEP,
        last_runs,
        submit_mcor_sweep,
        submit_prepare,
        sweep_runs,
    )

    db, group_id = a_loop(tmp_path)
    prepared(db, group_id)
    numbered_jobs(tmp_path)
    grid = {
        "runs": [
            {"strides_um": [128, 128], "overlap_um": [64, 64], "max_deviation_um": 6},
            {"strides_um": [64, 64], "overlap_um": [32, 32], "max_deviation_um": 3},
        ]
    }
    submit_prepare(tmp_path, None, group_id, user="carol")  # job 100
    submit_mcor_sweep(tmp_path, None, group_id, grid, user="alice", time="8:00:00")
    names = [run["run"] for run in sweep_runs(grid)]
    records = cluster_folder(tmp_path) / "mcor" / str(group_id)

    def submit(dry_run=False):
        report = TickReport(started_at="now", dry_run=dry_run)
        submit_reruns(Database(tmp_path), None, report, dry_run=dry_run)
        assert report.errors == []
        return report.tests

    def sbatched():
        return slurm.read_text().count("sbatch")

    # Nothing asked, or nothing of the names asked: nothing submitted
    assert submit() == []
    db.groups[group_id].run_again(runs=["final", "s1"])
    assert submit() == [] and sbatched() == 2

    # Each step by its name, said first in a dry run
    submit_final(tmp_path, None, group_id, a_pick(group_id))  # job 102
    db.groups[group_id].run_again(runs=["prepare", "rigid", names[1], "final"])
    call_id = int(db.latest_calls("run_again").index[0])
    assert submit(dry_run=True) == [
        f"would submit group {group_id}: Prepare again",
        f"would submit group {group_id}: sweep runs rigid, {names[1]} again",
        f"would submit group {group_id}: final correction with s128 again",
    ]
    assert sbatched() == 3
    assert submit() == [
        f"group {group_id}: Prepare again submitted (job 103)",
        f"group {group_id}: sweep runs rigid, {names[1]} again submitted (job 104)",
        f"group {group_id}: final correction with s128 again submitted (job 105)",
    ]

    # Prepare, as the job of whoever it was for
    prepare = step_jobs(tmp_path, None, PREPARE_STEP)[group_id]
    assert [job["job_id"] for job in prepare] == ["100", "103"]
    assert (prepare[-1]["user"], prepare[-1]["rerun_call_id"]) == ("carol", call_id)

    # The runs, one array of their own, with their settings and time
    arrays = [line for line in slurm.read_text().splitlines() if "--array=" in line]
    assert "--array=0-1 " in arrays[-1]
    first, again = (
        json.loads((records / f"sweep-{n}.json").read_text()) for n in (1, 2)
    )
    assert [run["run"] for run in again["runs"]] == ["rigid", names[1]]
    assert again["runs"][1]["settings"] == first["runs"][2]["settings"]
    assert (again["user"], again["time"], again["rerun_call_id"]) == (
        "alice",
        "8:00:00",
        call_id,
    )
    runs = last_runs(step_jobs(tmp_path, None, SWEEP_STEP)[group_id])
    assert [(run["run"], run["job_id"]) for run in runs] == [
        ("rigid", "104_0"),
        (names[0], "101_1"),
        (names[1], "104_1"),
    ]

    # The final correction, with its pick, goes on from where it stopped
    final = step_jobs(tmp_path, None, FINAL_STEP)[group_id][-1]
    assert final["settings"] == PIECEWISE and final["pick_call_id"] == 7
    assert (final["user"], final["rerun_call_id"]) == ("bob", call_id)
    assert sorted(p.name for p in records.glob("final-*.json")) == [
        "final-1.json",
        "final-2.json",
    ]

    # Once; asked again, again
    assert submit() == []
    db.groups[group_id].run_again(runs=["final"])
    assert submit() == [
        f"group {group_id}: final correction with s128 again submitted (job 106)"
    ]

    with pytest.raises(ValueError, match="Name the runs"):
        db.groups[group_id].run_again(runs=[])


# --------------------------------------------------------------------------- #
# The approval
# --------------------------------------------------------------------------- #


def test_an_approval_leaves_out_what_the_raw_check_left_out(tmp_path, caiman):
    from odyn.cluster import latest_approvals

    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    group.prepare_mcor(test_acqs=4)
    every = [int(i) for i in group.acquisitions.index]
    group.check_raw(exclude_acq_ids=[every[0]])
    group.final_motion_correction()

    # Excluded by the raw check (no corrected file) and by the final check;
    # the raw check exclusions are left out even when not named
    db.groups[group_id].approve_mcor_files(exclude_acq_ids=[every[0], every[3]])
    approved = db.groups[group_id].approved_mcor_files
    assert sorted(approved.index) == [a for a in every if a not in (every[0], every[3])]
    assert latest_approvals(db)[group_id]["excluded"] == [every[0], every[3]]

    db.groups[group_id].approve_mcor_files(exclude_acq_ids=[every[3]])
    assert latest_approvals(db)[group_id]["excluded"] == [every[0], every[3]]

    with pytest.raises(ValueError, match="are not acquisitions of"):
        db.groups[group_id].approve_mcor_files(exclude_acq_ids=[9999])


def test_an_approved_experiment_keeps_its_tests_numbers_only(tmp_path, caiman):
    from odyn.cluster import archive_approved

    db, group_id = a_loop(tmp_path)
    group = db.groups[group_id]
    group.prepare_mcor(test_acqs=4)
    tests = group.mcor_test_folder()
    group.test_motion_correction(
        movie=False,
        pw_rigid=True,
        strides_um=[24, 24],
        overlap_um=[12, 12],
        max_deviation_um=3,
        run="s24_o12_d3",
    )
    group.final_motion_correction(batch_acqs=4)
    (tests / "big_video.avi").write_bytes(b"x" * 1000)
    db.groups[group_id].approve_mcor_files(exclude_acq_ids=[])

    def archive(days):
        report = TickReport(started_at="now", dry_run=False)
        archive_approved(Database(tmp_path), report, False, days)
        return report

    # Kept a week after the approval, in case it was a mistake
    assert archive(7).tests == [] and tests.is_dir()

    # Picked again since: being checked again, kept, until approved again
    db.groups[group_id].pick_mcor_candidate(run="rigid", settings=RIGID)
    assert archive(0).tests == [] and tests.is_dir()
    db.groups[group_id].approve_mcor_files(exclude_acq_ids=[])

    report = archive(0)
    assert report.errors == []
    assert report.tests[0].startswith(f"group {group_id} (20260304/m1/e1)")
    assert not tests.exists()

    # Beside the reference: the full run's numbers, each test's, the approval
    kept = group._reference_path().parent / "report"
    assert sorted(p.name for p in kept.iterdir()) == [
        "approval.json",
        "flow_average.tif",
        "flow_worst.tif",
        "metrics.json",
        "shifts_summary.npz",
        "summary.csv",
        "tests",
    ]
    assert sorted(p.name for p in (kept / "tests").iterdir()) == ["s24_o12_d3"]
    assert len(pd.read_csv(kept / "summary.csv")) == 8
    approval = json.loads((kept / "approval.json").read_text())
    assert approval["approved_by"] == "alice" and approval["excluded_acq_ids"] == []
    assert len(approval["reference_sha1"]) == 40
    assert group._progress_path().is_file()  # the record of the batches stays

    # Nothing left to do
    assert archive(0).tests == []
