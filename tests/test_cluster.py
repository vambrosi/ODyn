"""
The cluster side: requests, the tick that applies them and processes the sync
files that arrived late, its heartbeat, and the chain of ticks (with stand-ins
for `sbatch`, `squeue` and `scancel`).
"""

import json
import os
import shutil
import sys
import time

import pytest

from odyn.cluster import (
    ClusterConfig,
    cluster_folder,
    heartbeat,
    main,
    pending_requests,
    send_request,
    start_chain,
    status,
    stop_chain,
    tick,
)
from generate_sync import generate_sync
from test_decode_sync import build

SYNC = "20260101/m001/e1/sync/m001_e1.h5"
HOUR_AGO = time.time() - 3600


def a_loop(tmp_path, **options):
    """A database with loop 1 and its sync file, an hour old."""
    truth = generate_sync(tmp_path / SYNC, acquisitions=4)
    os.utime(tmp_path / SYNC, (HOUR_AGO, HOUR_AGO))

    return build(tmp_path, truth, **options)


def test_a_request_runs_as_the_person_who_sent_it(tmp_path):
    db = a_loop(tmp_path)
    path = send_request(tmp_path, "process_sync", user="alice", exp_id=1)
    assert pending_requests(tmp_path) == [path]

    report = tick(tmp_path)

    assert report.applied == ["process_sync(exp_id=1) for alice"]
    assert report.processed == []  # processed by the request, not again
    assert pending_requests(tmp_path) == []
    done = json.loads((path.parent / "done" / path.name).read_text())
    assert done["error"] is None and done["user"] == "alice"

    call = db.latest_calls("process_sync").iloc[0]
    assert call["user"] == "alice" and call["call_flag"] == 0


def test_requests_for_anything_else_are_refused(tmp_path):
    a_loop(tmp_path)

    with pytest.raises(ValueError, match="cannot be requested"):
        send_request(tmp_path, "add_user", user_name="x")

    with pytest.raises(ValueError, match="Wrong arguments"):
        send_request(tmp_path, "process_sync", loop=1)

    # A request written by hand is checked again at the tick
    folder = cluster_folder(tmp_path) / "requests"
    folder.mkdir(parents=True)
    (folder / "by-hand.json").write_text(
        json.dumps({"method": "unlock", "kwargs": {}, "user": "x"})
    )
    report = tick(tmp_path)

    assert report.rejected and "cannot be requested" in report.rejected[0]
    rejected = json.loads((folder / "failed" / "by-hand.json").read_text())
    assert "cannot be requested" in rejected["reason"]


def test_a_sync_file_copied_late_is_processed_once(tmp_path):
    db = a_loop(tmp_path)

    # Submitted before the file was there...
    shutil.move(tmp_path / SYNC, tmp_path / "away.h5")

    with pytest.raises(RuntimeError, match="No sync file"):
        db.process_sync(exp_id=1)

    # ...then copied in, keeping its old modification time (as Windows does)
    shutil.move(tmp_path / "away.h5", tmp_path / SYNC)

    assert tick(tmp_path).processed == [SYNC]
    assert len(db.streams) == 1
    assert tick(tmp_path).processed == []


def test_a_sync_file_still_arriving_waits(tmp_path):
    db = a_loop(tmp_path)
    os.utime(tmp_path / SYNC)  # modified just now

    assert tick(tmp_path).processed == []
    assert db.streams.empty

    os.utime(tmp_path / SYNC, (HOUR_AGO, HOUR_AGO))
    assert tick(tmp_path).processed == [SYNC]


def test_a_file_that_does_not_match_is_tried_once(tmp_path):
    db = a_loop(tmp_path, late_acquisitions=1)  # a TIFF with no burst

    report = tick(tmp_path)
    assert report.processed == [SYNC]
    assert "no corresponding frame bursts" in report.errors[0]

    assert tick(tmp_path).processed == []
    assert len(db.latest_calls("process_sync")) == 1


def test_a_dry_run_changes_nothing(tmp_path):
    db = a_loop(tmp_path)
    send_request(tmp_path, "process_sync", exp_id=1)

    report = tick(tmp_path, dry_run=True)

    assert report.applied[0].startswith("would apply")
    assert report.processed == [f"would process {SYNC}"]
    assert len(pending_requests(tmp_path)) == 1
    assert db.streams.empty and heartbeat(tmp_path) is None


def test_the_heartbeat_says_what_the_last_tick_did(tmp_path):
    a_loop(tmp_path)
    tick(tmp_path)

    beat = heartbeat(tmp_path)
    assert beat["processed"] == [SYNC] and beat["errors"] == []
    assert beat["user"] and beat["host"]

    log = (cluster_folder(tmp_path) / "tick.log").read_text().splitlines()
    assert len(log) == 1 and "1 sync files processed" in log[0]

    text = status(tmp_path)
    assert "Requests:   0 waiting" in text and "Stopped:    no" in text


def test_the_config_file_overrides_the_defaults(tmp_path):
    (tmp_path / ".odyn").mkdir()
    (tmp_path / ".odyn" / "cluster.json").write_text('{"partition": "short"}')
    config = ClusterConfig.read(tmp_path)
    assert config.partition == "short" and config.conda_env == "caiman"

    (tmp_path / ".odyn" / "cluster.json").write_text('{"partishun": "short"}')

    with pytest.raises(ValueError, match="Unknown settings"):
        ClusterConfig.read(tmp_path)


def test_settings_no_longer_used_are_ignored(tmp_path, monkeypatch):
    from odyn.cluster import config

    said = []
    monkeypatch.setattr(config.logger, "info", said.append)
    (tmp_path / ".odyn").mkdir()
    (tmp_path / ".odyn" / "cluster.json").write_text(
        '{"whole_new_experiments": false, "partition": "short",'
        ' "test_new_experiments": true}'
    )

    found = ClusterConfig.read(tmp_path)

    assert found.partition == "short"
    assert not hasattr(found, "whole_new_experiments")
    assert said[0].endswith(
        "no longer used, ignored: test_new_experiments, whole_new_experiments"
    )


def test_a_chained_tick_submits_the_next_one(tmp_path, slurm):
    a_loop(tmp_path)

    report = tick(tmp_path, chain=True)

    assert report.next_tick is not None
    sbatch = last_sbatch(slurm)
    assert "--dependency=singleton" in sbatch and "--begin=now+30minutes" in sbatch
    assert "--export=NONE" in sbatch  # the environment would grow every tick

    script = (cluster_folder(tmp_path) / "jobs" / "tick.sh").read_text()
    assert "--job-name=odyn-tick-main" in script
    assert "conda activate caiman" in script
    assert f"odyn.cluster {tmp_path.resolve()} tick --chain" in script

    # Stopped: the running tick does not submit another
    stop_chain(tmp_path)
    assert "scancel --name=odyn-tick-main --state=PENDING" in slurm.read_text()
    assert tick(tmp_path, chain=True).next_tick is None
    assert slurm.read_text().count("sbatch") == 1


def test_starting_the_chain_once(tmp_path, slurm):
    a_loop(tmp_path)
    stop_chain(tmp_path)

    assert start_chain(tmp_path) == "4242"
    assert not (cluster_folder(tmp_path) / "STOP").exists()
    assert "--begin" not in last_sbatch(slurm)  # starts now

    # A tick already in the queue: nothing more
    (tmp_path / "queue.txt").write_text("4242 PENDING 2026-10-08T23:00:00\n")
    assert start_chain(tmp_path) is None
    assert slurm.read_text().count("sbatch") == 1
    assert "4242 PENDING" in status(tmp_path)


def test_the_command_line(tmp_path, capsys):
    db = a_loop(tmp_path)

    assert main([str(tmp_path), "request", "process_sync", "exp_id=1"]) == 0
    assert "Left" in capsys.readouterr().out

    assert main([str(tmp_path), "tick"]) == 0
    assert "process_sync(exp_id=1)" in capsys.readouterr().out
    assert len(db.streams) == 1


def test_a_tick_that_crashes_says_so(tmp_path, monkeypatch, slurm):
    from odyn.qc import cluster_line, read_qc_summary

    a_loop(tmp_path)
    tick(tmp_path)
    before = heartbeat(tmp_path)

    def crash(*_):
        raise OSError(7, "Argument list too long", "squeue")

    # The module (`odyn.cluster.tick` is the function the package exports)
    monkeypatch.setattr(sys.modules["odyn.cluster.tick"], "record_job_states", crash)

    with pytest.raises(OSError):
        main([str(tmp_path), "tick", "--chain"])

    # The last good tick is kept, with the crash
    beat = heartbeat(tmp_path)
    assert beat["started_at"] == before["started_at"]
    assert beat["crash"]["error"] == (
        "OSError: [Errno 7] Argument list too long: 'squeue'"
    )
    log = (cluster_folder(tmp_path) / "tick.log").read_text().splitlines()
    assert "CRASHED: OSError" in log[-1]
    assert "sbatch" not in slurm.read_text()  # the chain stops

    text = status(tmp_path)
    assert "crashed" in text and "Argument list too long" in text
    assert "Queued:     none" in text

    # The QC page says so without a new build
    line, kind = cluster_line(read_qc_summary(tmp_path))
    assert line.startswith("The last tick failed at") and kind == "warning"

    # A dry run records nothing
    (cluster_folder(tmp_path) / "tick.log").write_text("")
    monkeypatch.setattr(sys.modules["odyn.cluster.tick"], "_submit_mcor", crash)
    with pytest.raises(OSError):
        main([str(tmp_path), "tick", "--dry-run"])
    assert (cluster_folder(tmp_path) / "tick.log").read_text() == ""

    # The next good tick clears it
    monkeypatch.undo()
    tick(tmp_path)
    assert "crash" not in heartbeat(tmp_path)
    assert "crashed" not in status(tmp_path)


def test_status_shows_problems_in_red(tmp_path, slurm):
    red = "\033[1;31m"
    a_loop(tmp_path)
    tick(tmp_path)

    # Nothing queued while the chain runs
    text = status(tmp_path, color=True)
    assert f"{red}Queued:     none" in text
    assert f"{red}Last tick" not in text
    assert red not in status(tmp_path)  # not without color

    # Stopped on purpose: an empty queue is expected
    stop_chain(tmp_path)
    assert red not in status(tmp_path, color=True)

    # A late tick (no tick for twice the interval)
    beat = heartbeat(tmp_path)
    beat["started_at"] = "2026-01-01 00:00:00"
    (cluster_folder(tmp_path) / "heartbeat.json").write_text(json.dumps(beat))
    assert f"{red}Last tick:  2026-01-01 00:00:00" in status(tmp_path, color=True)


def test_an_arrays_waiting_tasks_are_found_in_squeues_list():
    from odyn.cluster.slurm import _queued

    queue = {"21_1": "RUNNING", "21_[2-5,9%4]": "PENDING", "30": "RUNNING"}

    assert _queued("21_1", queue) == "RUNNING"
    assert _queued("21_3", queue) == "PENDING"
    assert _queued("21_9", queue) == "PENDING"
    assert _queued("21_7", queue) is None
    assert _queued("30", queue) == "RUNNING"
    assert _queued("31", queue) is None


def test_a_jobs_state_off_the_cluster_reads_little(tmp_path, monkeypatch):
    from odyn.cluster.slurm import _job_state, _last_line

    # Only the end of a long log is read
    log = tmp_path / "odyn-mcor-main-g1-7.out"
    log.write_text("caiman: Saving file as ...\n" * 50_000 + "finished now\n")
    assert _last_line(log) == "finished now"

    # A job the last tick saw end is over: its log is not read again
    def no(*_):
        raise AssertionError("read the log")

    monkeypatch.setattr("odyn.cluster.slurm._last_line", no)
    assert _job_state("7", log, None, recorded="stopped") == "stopped"
    assert _job_state("7", log, None, recorded="finished") == "finished"


def last_sbatch(slurm) -> str:
    """The last `sbatch` call (the QC view asks `squeue` after it)."""
    return [line for line in slurm.read_text().splitlines() if "sbatch" in line][-1]
