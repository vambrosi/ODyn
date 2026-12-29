"""
The queue of submitted drafts: what the cluster's tick waits for, adds, and
refuses (`odyn.drafts.submissions`).
"""

import json

import pytest

from datetime import datetime, timedelta
from pathlib import Path

from odyn import Database
from odyn.database import SyncFlag
from odyn.drafts.draft import Draft
from odyn.drafts.submissions import (
    add_now,
    enqueue,
    process_submissions,
    queue_folder,
    queued,
    submit_again,
    take_back,
)
from odyn.cluster import cluster_folder, status, tick
from generate_data import generate
from generate_sync import generate_sync

SYNC = "20260101/m1/e1/sync/m1_e1.h5"
RAW = "20260101/m1/e1/raw"
T0 = datetime(2026, 1, 1, 20, 0, 0)
SETTLED = T0 + timedelta(minutes=11)


def a_day(tmp_path, *, acqs_per_loop=3, bursts=3, objective=20):
    """
    Three TIFFs of loop e1 (ScanImage set to `acqs_per_loop`), a sync file
    with `bursts`, and the draft of that day, queued as Alice's.
    """
    generate(
        tmp_path,
        acquisitions=3,
        frames=56,
        height=32,
        width=40,
        acqs_per_loop=acqs_per_loop,
    )
    generate_sync(tmp_path / SYNC, acquisitions=bursts, frames=56)

    db = Database(tmp_path, can_create=True, user="alice")
    db.add_user(user_name="alice")
    db.set_mouse(mouse_id=1)

    draft = Draft.start(tmp_path / "drafts", mouse_id=1, date="2026-01-01")
    draft.set_part("e1", objective=objective)
    path = enqueue(draft, tmp_path, user="alice")

    return db, draft, path


def state_of(tmp_path):
    [(_, state)] = queued(tmp_path)
    return state


def test_a_complete_draft_is_added_once_the_copy_settles(tmp_path):
    db, draft, path = a_day(tmp_path)

    assert process_submissions(tmp_path, now=T0) == [
        "20260101/m1: waiting for the copy to finish"
    ]
    assert len(db.experiments) == 0

    [line] = process_submissions(tmp_path, now=SETTLED)
    assert line == "20260101/m1: added as session 1"

    # Added as the person who submitted it, and moved out of the queue
    assert len(db.experiments) == 1
    assert db.latest_calls("add_experiment").iloc[0]["user"] == "alice"
    assert queued(tmp_path) == []
    done = queue_folder(tmp_path) / "done"
    assert (done / path.name).exists()
    assert path.name == f"{draft.path.stem}-alice.json"  # two people's never clash
    assert '"state": "done"' in (done / f"{path.stem}.state.json").read_text()

    # The queued copy kept what ingest made of it
    assert Draft.load(done / path.name).part("e1")["submitted_id"] == 1


def test_a_loop_waits_for_all_its_tiffs(tmp_path):
    db, _, _ = a_day(tmp_path, acqs_per_loop=5, bursts=5)

    assert process_submissions(tmp_path, now=SETTLED) == [
        "20260101/m1: waiting: e1: 3 of 5 TIFFs"
    ]
    assert state_of(tmp_path).parts == {"e1": "3 of 5 TIFFs"}
    assert len(db.experiments) == 0


def test_a_loop_stopped_early_is_complete_with_its_bursts(tmp_path):
    db, _, _ = a_day(tmp_path, acqs_per_loop=5, bursts=3)

    process_submissions(tmp_path, now=T0)
    [line] = process_submissions(tmp_path, now=SETTLED)

    assert line.endswith("added as session 1")
    assert len(db.acquisitions) == 3


def test_nothing_new_for_12_hours_fails_until_the_files_change(tmp_path):
    a_day(tmp_path, acqs_per_loop=5, bursts=5)

    process_submissions(tmp_path, now=T0)
    [line] = process_submissions(tmp_path, now=T0 + timedelta(hours=13))

    assert line == "20260101/m1: failed: no new files for 12 h (e1: 3 of 5 TIFFs)"
    state = state_of(tmp_path)
    assert state.state == "failed" and state.retry_on_change

    # Left alone while nothing changes...
    assert process_submissions(tmp_path, now=T0 + timedelta(hours=14)) == []

    # ...and waiting again once the copy goes on
    (tmp_path / RAW / "20260101_m1_e1_00004.tif").write_bytes(b"")
    assert process_submissions(tmp_path, now=T0 + timedelta(hours=15)) == [
        "20260101/m1: waiting: e1: 4 of 5 TIFFs"
    ]


def test_a_typed_problem_waits_for_the_draft_to_come_again(tmp_path):
    db, draft, _ = a_day(tmp_path, objective=None)

    process_submissions(tmp_path, now=T0)
    [line] = process_submissions(tmp_path, now=SETTLED)

    assert line == "20260101/m1: failed: e1: didn't pick an objective"
    assert not state_of(tmp_path).retry_on_change

    # Changing the files does not help...
    (tmp_path / SYNC).touch()
    assert process_submissions(tmp_path, now=SETTLED + timedelta(hours=1)) == []

    # ...submitting the draft again, fixed, does
    draft.set_part("e1", objective=20)
    enqueue(draft, tmp_path, user="alice")
    process_submissions(tmp_path, now=SETTLED + timedelta(hours=2))
    [line] = process_submissions(tmp_path, now=SETTLED + timedelta(hours=3))
    assert line.endswith("added as session 1")


def test_a_dry_run_changes_nothing(tmp_path):
    db, _, path = a_day(tmp_path)

    process_submissions(tmp_path, now=T0, dry_run=True)

    assert not path.with_name(f"{path.stem}.state.json").exists()
    assert state_of(tmp_path).state == "waiting"
    assert len(db.experiments) == 0


def test_the_tick_looks_at_the_queue(tmp_path):
    a_day(tmp_path, acqs_per_loop=5, bursts=5)

    report = tick(tmp_path)

    assert report.submissions == ["20260101/m1: waiting: e1: 3 of 5 TIFFs"]
    assert "Submitted:  1 waiting, 0 failed" in status(tmp_path)


def test_add_now_does_not_wait_for_the_tiffs(tmp_path):
    db, _, path = a_day(tmp_path, acqs_per_loop=5, bursts=5)
    process_submissions(tmp_path, now=T0)

    # The loop stopped at 3 and the sync file says 5: the user knows better.
    # The loop is added, and the two bursts with no TIFF are left out.
    add_now(path)
    [line] = process_submissions(tmp_path, now=T0 + timedelta(minutes=1))

    assert line == "20260101/m1: added as session 1"
    assert len(db.acquisitions) == 3
    call = db.latest_calls("process_sync").iloc[0]
    assert call["call_flag"] & SyncFlag.UNMATCHED_BURSTS
    assert call["output_unpaired_blocks"] == [3, 4]
    assert not (queue_folder(tmp_path) / f"{path.stem}.now").exists()


def test_the_zstacks_wait_for_a_tiff_per_zstack_listed(tmp_path):
    stack = dict(slices=3, step_um=5, top_um=-10, power=30, length_um=-300)
    generate(
        tmp_path,
        acquisitions=1,
        exp="zstacks",
        acq_state="grab",
        frames=56,
        height=32,
        width=40,
        start=datetime(2026, 1, 1, 12),
        zstack={**stack, "reference_um": -15},
    )
    db, draft, path = a_day(tmp_path)
    draft = Draft.load(path)
    draft.set_part("zstacks", objective=20)
    draft.add_stack("zstacks").add_stack("zstacks")
    draft.set_stack("zstacks", 0, z_landmark="surface")
    draft.set_stack("zstacks", 1, z_landmark="deeper")

    assert process_submissions(tmp_path, now=SETTLED) == [
        "20260101/m1: waiting: e1: 3 of 3 TIFFs, zstacks: 1 of 2 TIFFs"
    ]

    # Added now, the first z-stack gets the one TIFF and its notes
    add_now(path)
    [line] = process_submissions(tmp_path, now=SETTLED + timedelta(minutes=1))
    assert line.endswith("added as session 1")
    assert len(db.zstacks) == 1
    notes = db.annotations_for("zstack")
    assert notes["z_landmark"].tolist() == ["surface"]


def test_submit_again_starts_a_failed_draft_over(tmp_path):
    db, _, path = a_day(tmp_path)
    (tmp_path / "20260101/m1/e1/sync/extra.h5").write_bytes(b"")

    process_submissions(tmp_path, now=T0)
    [line] = process_submissions(tmp_path, now=SETTLED)
    assert line == "20260101/m1: failed: e1: 2 sync files in 'e1/sync'"

    # Fixed by hand, then submitted again from the QC page
    (tmp_path / "20260101/m1/e1/sync/extra.h5").rename(
        tmp_path / "20260101/m1/e1/sync/.extra.h5"
    )
    submit_again(path)
    later = SETTLED + timedelta(hours=1)

    assert process_submissions(tmp_path, now=later) == [
        "20260101/m1: waiting for the copy to finish"
    ]
    [line] = process_submissions(tmp_path, now=later + timedelta(minutes=11))
    assert line == "20260101/m1: added as session 1"


def test_take_back_puts_the_draft_among_this_computers_again(tmp_path):
    db, draft, path = a_day(tmp_path, objective=None)
    process_submissions(tmp_path, now=T0)
    process_submissions(tmp_path, now=SETTLED)

    local = take_back(path, tmp_path / "drafts")

    assert queued(tmp_path) == []
    assert (queue_folder(tmp_path) / "withdrawn" / path.name).exists()
    [back] = Draft.pending(tmp_path / "drafts")
    assert back.path == local and back.part("e1").get("objective") is None
    assert "submitted_by" not in back.data


def test_the_tick_prepares_each_loop_it_adds_once(tmp_path, slurm):
    a_day(tmp_path)
    add_now(next(iter(queued(tmp_path)))[0])
    assert process_submissions(tmp_path) == ["20260101/m1: added as session 1"]

    # Said first: a dry run submits nothing
    assert tick(tmp_path, dry_run=True).tests == [
        "20260101/m1/e1: would submit prepare (group 1)"
    ]
    assert not slurm.exists()

    # Not for an experiment with a job of another step (of the earlier flow)
    final = cluster_folder(tmp_path) / "mcor" / "1" / "final-1.json"
    final.parent.mkdir(parents=True)
    final.write_text(
        json.dumps(
            {
                "step": "final",
                "group_id": 1,
                "job_name": "odyn-mcor-main-g1",
                "job_id": "7",
                "user": "alice",
                "submitted_at": "2026-01-01 09:00:00",
                "state": "finished",
                "run": "rigid",
                "settings": {},
                "pick_call_id": None,
            }
        )
    )
    assert tick(tmp_path, dry_run=True).tests == []
    final.unlink()

    report = tick(tmp_path)

    assert report.tests == ["20260101/m1/e1: prepare submitted (group 1, job 4242)"]
    script = (cluster_folder(tmp_path) / "jobs" / "prepare-g1.sh").read_text()
    assert "run-prepare --group 1 --user alice" in script
    # The log says which experiment, first
    assert (
        "\necho 'Preparation for motion correction of group 1 (20260101/m1/e1) for "
        "alice'\n" in script
    )
    assert "umask 0007" in script  # the lab's group can write what it makes
    scripts = (cluster_folder(tmp_path) / "jobs").glob("*.sh")
    assert all("umask 0007" in path.read_text() for path in scripts)

    # Never twice, and no sweep before it finished
    assert tick(tmp_path).tests == []
    assert slurm.read_text().count("sbatch") == 1

    # status says where it is
    (tmp_path / "queue.txt").write_text("4242 RUNNING\n")
    assert "Prepare:    1 submitted, 1 running" in status(tmp_path)
    assert "  running   group 1 prepare for alice, job 4242" in status(tmp_path)

    (tmp_path / "queue.txt").write_text("")
    log = cluster_folder(tmp_path) / "jobs" / "odyn-prepare-main-g1-4242.out"
    log.write_text("started  ...\nTraceback ...\n")
    assert ": see odyn-prepare-main-g1-4242.out" in status(tmp_path)
    assert tick(tmp_path).tests == []

    sent = cluster_folder(tmp_path) / "mcor" / "1" / "prepare-1.json"
    assert json.loads(sent.read_text())["path"] == "20260101/m1/e1"

    log.write_text("started  ...\nfinished 2026-01-01T21:00:00\n")
    assert "Prepare:    1 submitted, 1 finished" in status(tmp_path)


@pytest.mark.parametrize(
    "objective, runs", [(20, ["rigid", "s96_o48_d6"]), (10, ["rigid"])]
)
def test_the_tick_sweeps_each_loop_once_prepared(tmp_path, slurm, objective, runs):
    from test_mcor_test import prepared

    a_day(tmp_path, objective=objective)
    add_now(next(iter(queued(tmp_path)))[0])
    grid = {
        "runs": [
            {"strides_um": [96, 96], "overlap_um": [48, 48], "max_deviation_um": 6}
        ],
    }
    (tmp_path / ".odyn" / "cluster.json").write_text(
        json.dumps({"sweep_grid": {"20": grid}, "sweep_time": "8:00:00"})
    )
    assert tick(tmp_path).tests == [
        "20260101/m1/e1: prepare submitted (group 1, job 4242)"
    ]

    # Prepare finished: the sweep, with the grid of the objective (the rigid
    # run alone without one); said first in a dry run
    log = cluster_folder(tmp_path) / "jobs" / "odyn-prepare-main-g1-4242.out"
    log.write_text("started  ...\nfinished now\n")
    prepared(Database(tmp_path), 1)
    assert tick(tmp_path, dry_run=True).tests == [
        "20260101/m1/e1: would submit sweep (group 1)"
    ]
    assert slurm.read_text().count("sbatch") == 1

    assert tick(tmp_path).tests == [
        "20260101/m1/e1: sweep submitted (group 1, job 4242)"
    ]
    records = cluster_folder(tmp_path) / "mcor" / "1"
    sweep = json.loads((records / "sweep-1.json").read_text())
    assert [run["run"] for run in sweep["runs"]] == runs
    script = (cluster_folder(tmp_path) / "jobs" / "sweep-g1.sh").read_text()
    assert "#SBATCH --time=8:00:00" in script

    # Never twice: one Prepare and one array
    assert tick(tmp_path).tests == []
    assert slurm.read_text().count("sbatch") == 2

    # status lists the sweep's runs by name
    (tmp_path / "queue.txt").write_text(f"4242_[0-{len(runs) - 1}] PENDING\n")
    said = status(tmp_path)
    assert f"Sweeps:     {len(runs)} runs" in said
    assert f"  pending   group 1 {runs[-1]} for alice, job 4242_{len(runs) - 1}" in said


def test_what_the_cluster_writes_stays_writable_by_the_lab(
    tmp_path, monkeypatch, slurm
):
    import os

    from odyn.cluster import ClusterConfig, SHARE_UMASK, main, tick_script

    assert SHARE_UMASK == 0o007
    assert "\numask 0007\n" in tick_script(tmp_path, None, ClusterConfig())

    # Run as a command, whatever the login's umask (0027 is common)
    set_to = []
    monkeypatch.setattr(os, "umask", lambda mask: set_to.append(mask) or 0o027)
    main([str(tmp_path), "stop"])
    assert set_to[0] == 0o007


def test_a_burst_cut_short_is_not_waited_for(monkeypatch):
    # As on 2026-11-04: the disk filled during a burst, whose partial TIFF
    # was deleted; the loop is complete with the TIFFs of the full bursts
    from odyn.drafts import submissions
    from odyn.sync import DecodedSync, SyncBlock

    blocks = [SyncBlock(n, 0, 455, 0.04, 1) for n in range(4)]
    blocks.insert(2, SyncBlock(9, 0, 448, 0.04, 1))
    monkeypatch.setattr(
        submissions, "decode", lambda _: DecodedSync(header=None, blocks=blocks)
    )

    assert submissions._bursts(Path("sync.h5")) == 4
