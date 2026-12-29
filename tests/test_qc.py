"""
The QC view: built where the share is quick to list, read by the app as one
file, and the same wherever the main folder is mounted.
"""

import json
import os

from generate_data import a_tested_experiment

from odyn.cluster.slurm import _job_state
from odyn.qc import (
    QC_VERSION,
    qc_path,
    qc_summary,
    read_qc_summary,
    write_qc_summary,
)


def test_the_view_holds_paths_inside_the_main_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")  # no squeue: off the cluster
    db, group_id = a_tested_experiment(tmp_path / "data")
    path = write_qc_summary(db)
    summary = read_qc_summary(db.main_folder)

    assert path == qc_path(db.main_folder) and summary["version"] == QC_VERSION
    top = db.groups[group_id].mcor_test_folder().relative_to(db.main_folder)

    # Each machine mounts the share elsewhere: nothing absolute in it
    assert {row["experiment_folder"] for row in summary["tests"]} == {top.as_posix()}
    assert top.as_posix() in summary["files"]
    assert str(db.main_folder) not in path.read_text()

    # Every user's rows, each saying whose
    assert {row["user"] for row in summary["recordings"]} == {"tester"}


def test_a_view_of_another_version_is_not_read(tmp_path):
    db = a_database(tmp_path)
    assert read_qc_summary(tmp_path) is None  # none yet

    summary = qc_summary(db)
    qc_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    qc_path(tmp_path).write_text(json.dumps({**summary, "version": QC_VERSION + 1}))

    assert read_qc_summary(tmp_path) is None


def test_a_finished_job_is_finished_while_still_in_squeue(tmp_path):
    log = tmp_path / "job.out"
    log.write_text("started\nfinished 2026-11-03T12:00:00\n")

    # Past its work, updating the view at its end: `squeue` still lists it
    assert _job_state("11", log, {"11": "RUNNING"}) == "finished"
    assert _job_state("11", None, {"11": "RUNNING"}) == "running"


def a_database(main):
    from odyn import Database

    return Database(main, can_create=True, user="alice")


def test_the_page_reads_the_view_not_the_share(tmp_path, monkeypatch):
    """The test folders can be gone from the share: the view still has them."""
    import shutil

    import pytest

    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    monkeypatch.setenv("PATH", "")
    db, group_id = a_tested_experiment(tmp_path / "data")
    write_qc_summary(db)
    top = db.groups[group_id].mcor_test_folder()
    shutil.rmtree(top)  # what the page shows comes from the view alone

    from odyn.app.pane_qc import qc_view

    summary = read_qc_summary(db.main_folder)
    name, mine, missing, experiments, segmentation, cluster = qc_view(
        summary, db.main_folder, "tester", base=tmp_path / "base"
    )
    assert segmentation.empty  # not approved

    assert experiments["path"].tolist() == ["20260304/m1/e1"]
    assert experiments["bytes"].iloc[0] > 0  # sizes from the file lists
    assert [run.name for run in experiments.iloc[0]["finished"]] == [
        "rigid",
        "s96_o48_d6",
    ]
    assert not os.path.exists(top)


def test_a_decision_shows_until_the_cluster_records_it():
    import pandas as pd
    import pytest

    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from odyn.app.pane_qc import with_claims

    experiments = pd.DataFrame(
        {
            "group_id": [1, 2, 3, 4],
            "status": ["ready to pick"] * 3 + ["ready for raw check"],
            "checked": [False] * 4,
            "excluded": [[]] * 4,
        }
    )
    claimed = {
        (1, "raw"): {"user": "bob", "excluded": [4]},
        (1, "pick"): {"user": "bob", "run": "rigid"},
        (2, "approve"): {"user": "alice"},
        (3, "pick"): {"user": "carol", "run": "s64", "failed": "still correcting"},
        (4, "raw"): {"user": "dan", "excluded": []},
    }

    shown = with_claims(experiments, claimed)

    assert shown["status"].tolist() == [
        "rigid picked by bob, waiting for the cluster",
        "approved by alice, waiting for the cluster",
        "pick by carol refused: still correcting",
        "ready for raw check",  # a raw check claimed: its exclusions only
    ]
    assert shown["checked"].tolist() == [True, False, False, True]
    assert shown["excluded"].tolist()[0] == [4]


def test_the_segmentation_of_an_approved_experiment_goes_step_by_step():
    import pytest

    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from odyn.app.pane_qc import segmentation_status

    approval = {"call_id": 10, "called_at": "2026-11-17 10:00:00"}

    def call(call_id, state="done", at="2026-11-17 11:00:00"):
        return {"call_id": call_id, "state": state, "called_at": at, "user": "bob"}

    def job(state, since="2026-11-17 12:00:00"):
        return {"state": state, "since": since}

    steps = {}
    assert segmentation_status(approval, None, steps) == ("finding candidates", False)

    # Candidates of an earlier approval do not count; a failed call, or a
    # job that ended unfinished since the approval, stops them
    steps["candidates"] = call(9)
    assert segmentation_status(approval, None, steps)[0] == "finding candidates"
    steps["means"] = call(11, "failed")
    assert segmentation_status(approval, None, steps)[0] == "candidates stopped"
    steps["means"] = call(11)
    steps["jobs"] = {"cellpose": job("timeout")}
    assert segmentation_status(approval, None, steps)[0] == "candidates stopped"
    steps["jobs"] = {"cellpose": job("timeout", since="2026-11-16 09:00:00")}
    assert segmentation_status(approval, None, steps)[0] == "finding candidates"

    steps["candidates"] = call(12)
    assert segmentation_status(approval, None, steps) == ("ready to curate", True)

    # ROIs recorded: their traces, a check of them, then done
    steps["rois"] = call(13)
    assert segmentation_status(approval, None, steps) == ("extracting traces", True)
    steps["jobs"] = {"traces": job("out_of_memory")}
    assert segmentation_status(approval, None, steps)[0] == "traces stopped"
    steps["traces"] = call(14, "failed")
    assert segmentation_status(approval, None, steps)[0] == "traces stopped"
    steps["traces"] = call(15)
    assert segmentation_status(approval, None, steps) == ("ready to check traces", True)
    steps["checked"] = call(16)
    assert segmentation_status(approval, None, steps) == ("done", True)

    # Traces saved again: checked again
    steps["traces"] = call(17)
    assert segmentation_status(approval, None, steps)[0] == "ready to check traces"

    # Candidates made again since the ROIs: curated again
    steps["candidates"] = call(18)
    assert segmentation_status(approval, None, steps) == ("ready to curate", True)

    # A test picked after the approval: nothing to curate until approved again
    pick = {"call_id": 19}
    assert segmentation_status(approval, pick, steps) == (
        "motion correction checked again",
        False,
    )


def test_the_segmentation_tab_has_the_approved_experiments_and_their_claims(
    tmp_path,
):
    import pandas as pd
    import pytest

    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from odyn.app import cache
    from odyn.app.curation_window import draft_name
    from odyn.app.pane_qc import segmentation_rows, with_claims
    from odyn.segmentation import group_files

    experiments = pd.DataFrame(
        {
            "group_id": [1, 2, 3],
            "path": ["a/e1", "b/e1", "c/e1"],
            "user": ["ana", "ana", "bob"],
            "status": ["approved", "approved", "ready to pick"],
            "checked": [True] * 3,
            "excluded": [[], [], []],
        }
    )
    done = {"state": "done", "user": "ana", "called_at": "2026-11-17 11:00:00"}
    summary = {
        "approvals": {"1": {"call_id": 10}, "2": {"call_id": 20}},
        "picks": {},
        "segmentation": {
            "1": {
                "candidates": {**done, "call_id": 11},
                "rois": {**done, "call_id": 12, "count": 540},
                "traces": {**done, "call_id": 13},
                "checked": {**done, "call_id": 14},
            },
            "2": {"candidates": {**done, "call_id": 21}},
        },
    }
    claimed = {(2, "rois"): {"user": "bob", "rois": 7}}

    # A draft of ana here, for the second
    _, candidates = group_files(tmp_path, "b/e1", 2)
    here = cache.local_folder(tmp_path, candidates.parent, tmp_path / "base")
    here.mkdir(parents=True)
    (here / draft_name(2, "ana")).write_text("{}")

    rows = segmentation_rows(
        experiments, summary, tmp_path, "ana", tmp_path / "base", claimed
    )

    assert rows["path"].tolist() == ["a/e1", "b/e1"]  # the approved ones
    assert rows["status"].tolist() == [
        "done",
        "submitted by bob (waiting for cluster)",
    ]
    assert rows["ROIs"].tolist() == [540, 7]
    assert rows["curated by"].tolist() == ["ana", ""]
    assert rows["curated at"].tolist() == ["2026-11-17 11:00", ""]
    assert rows["draft here"].tolist() == ["", "yes"]
    assert rows["curatable"].tolist() == [True, True]
    assert rows["traced"].tolist() == [True, False]  # opened on the traces
    assert rows["checkable"].tolist() == [False, False]  # checked already

    # The motion correction rows are not about ROIs, even refused ones
    refused = {(1, "rois"): {"user": "bob", "failed": "new Cellpose candidates"}}
    assert with_claims(experiments, refused)["status"].tolist() == [
        "approved",
        "approved",
        "ready to pick",
    ]
    assert segmentation_rows(experiments, summary, tmp_path, "ana", None, refused)[
        "status"
    ].tolist() == ["refused submission: new Cellpose candidates", "ready to curate"]

    # Traces not checked yet; then a check of them claimed, or refused, and
    # new ROIs, which say more
    del summary["segmentation"]["1"]["checked"]

    def first(claimed):
        rows = segmentation_rows(experiments, summary, tmp_path, "ana", None, claimed)
        columns = ["status", "ROIs", "traced", "checkable"]

        return tuple(rows[column].tolist()[0] for column in columns)

    assert first({}) == ("ready to check traces", 540, True, True)
    checked = {(1, "traces"): {"user": "bob", "path": "outputs/t.h5"}}
    assert first(checked) == (
        "traces checked by bob (waiting for cluster)",
        540,
        True,
        False,
    )
    late = {(1, "traces"): {"user": "bob", "failed": "newer traces saved since"}}
    assert first(late) == (
        "refused traces check: newer traces saved since",
        540,
        True,
        True,  # checked again, on the newer ones
    )
    assert first({**checked, (1, "rois"): {"user": "ana", "rois": 3}}) == (
        "submitted by ana (waiting for cluster)",
        3,
        True,
        False,
    )
    assert with_claims(experiments, late)["status"].tolist() == [
        "approved",
        "approved",
        "ready to pick",
    ]


def test_the_view_says_how_far_each_segmentation_is(tmp_path, monkeypatch):
    from test_claims import recorded

    from odyn.cluster import cluster_folder, segmentation_states

    monkeypatch.setenv("PATH", "")  # no squeue: off the cluster
    db, group_id = a_tested_experiment(tmp_path / "data")
    recorded(db, group_id, "Group.save_cellpose_candidates", {"candidates": "x.h5"})
    recorded(db, group_id, "Group.import_mask", {"mask_path": "r.h5", "labels": [1, 2]})

    # Two jobs of the traces: the newer one counts, from its log
    jobs = cluster_folder(db.main_folder) / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    (jobs / f"odyn-traces-main-g{group_id}-7.out").write_text("started\n")
    (jobs / f"odyn-traces-main-g{group_id}-8.out").write_text("finished now\n")
    (jobs / f"odyn-traces-other-g{group_id}-9.out").write_text("started\n")

    states = segmentation_states(db)[group_id]

    assert states["candidates"]["state"] == "done"
    assert (states["rois"]["count"], states["rois"]["path"]) == (2, "r.h5")
    assert states["jobs"]["traces"]["state"] == "finished"
    assert "means" not in states and "cellpose" not in states["jobs"]
    assert qc_summary(db)["segmentation"][str(group_id)] == states  # JSON keys


def test_each_experiment_has_the_status_of_the_step_it_is_at():
    import pandas as pd
    import pytest

    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from odyn.app.pane_qc import _progress

    def jobs(prepare=None, runs=(), final=None, pick_call_id=5):
        rows = [] if prepare is None else [("prepare", prepare, None)]
        rows += [("sweep", state, None) for state in runs]
        rows += [] if final is None else [("final", final, pick_call_id)]

        return pd.DataFrame(rows, columns=["step", "state", "pick_call_id"])

    pick = {"call_id": 5, "run": "rigid"}
    raw_first, no_pick = "Finish the raw check first", "Pick a candidate first"

    # Prepare: running, stopped, then done with the raw check open
    assert _progress(jobs("running"), False, None, False) == (
        "preparing",
        ["Prepare is still running", raw_first, no_pick],
        0,
    )
    assert _progress(jobs("stopped"), False, None, False)[:2] == (
        "prepare stopped",
        ["Prepare stopped", raw_first, no_pick],
    )
    assert _progress(jobs("finished"), False, None, False) == (
        "ready for raw check",
        [None, raw_first, no_pick],
        0,
    )

    # The sweep done, the raw check not: the tests wait for it
    swept = jobs("finished", ["finished", "running"])
    assert _progress(swept, False, None, False)[:2] == (
        "ready for raw check",
        [None, raw_first, no_pick],
    )

    # The raw check done: the sweep running, stopped, then a run finished
    assert _progress(jobs("finished", ["waiting"]), True, None, False) == (
        "testing",
        [None, "The sweep is still running", no_pick],
        0,
    )
    assert _progress(jobs("finished"), True, None, False)[0] == "testing"
    ended = jobs("finished", ["stopped", "timeout"])
    assert _progress(ended, True, None, False)[:2] == (
        "sweep stopped",
        [None, "The sweep stopped", no_pick],
    )
    assert _progress(swept, True, None, False) == (
        "ready to pick",
        [None, None, no_pick],
        1,
    )

    # Picked: the final correction, sent, stopped, then done; approved
    assert _progress(swept, True, pick, False) == (
        "correcting with rigid",
        [None, None, "The final correction is still running"],
        1,
    )
    running = jobs("finished", ["finished"], "running")
    assert _progress(running, True, pick, False)[0] == "correcting with rigid"
    stopped = jobs("finished", ["finished"], "stopped")
    assert _progress(stopped, True, pick, False)[:2] == (
        "correction with rigid stopped",
        [None, None, "The final correction stopped"],
    )
    corrected = jobs("finished", ["finished"], "finished")
    assert _progress(corrected, True, pick, False) == (
        "ready for final check",
        [None, None, None],
        2,
    )
    assert _progress(corrected, True, pick, True) == ("approved", [None] * 3, 2)

    # The final correction of an earlier pick is not that of the latest
    earlier = jobs("finished", ["finished"], "finished", pick_call_id=3)
    assert _progress(earlier, True, pick, False)[0] == "correcting with rigid"

    # With no Prepare job (from before it was one), the raw check is open
    assert _progress(jobs(None, ["finished"]), False, None, False)[1][0] is None


def test_an_experiment_with_only_prepare_has_its_row(tmp_path, monkeypatch):
    import pytest

    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from odyn.app.pane_qc import my_experiments
    from odyn.cluster import cluster_folder
    from odyn.qc import my_recordings, my_tests

    monkeypatch.setenv("PATH", "")  # off the cluster: the recorded states
    db, group_id = a_tested_experiment(tmp_path)
    records = cluster_folder(tmp_path) / "mcor" / str(group_id)

    for sweep in records.glob("sweep-*.json"):
        sweep.unlink()

    def prepared(state):
        record = {
            "step": "prepare",
            "group_id": group_id,
            "job_name": f"odyn-prepare-main-g{group_id}",
            "job_id": "40",
            "user": "tester",
            "submitted_at": "2026-10-13 08:00:00",
            "state": state,
        }
        (records / "prepare-1.json").write_text(json.dumps(record))
        tests = my_tests(db, "tester", my_recordings(db, "tester"))

        return tests, my_experiments(tests, db.main_folder, tmp_path / "base")

    tests, experiments = prepared("running")
    assert tests[["run", "state", "job", "step"]].values.tolist() == [
        ["prepare", "running", "prepare", "prepare"]
    ]
    row = experiments.iloc[0]
    assert (row["status"], row["runs"], row["stopped"]) == ("preparing", "", [])
    assert row["finished"] == [] and row["at"] == 0

    # Finished: the raw check opens at once, before any sweep
    row = prepared("finished")[1].iloc[0]
    assert row["status"] == "ready for raw check" and row["closed"][0] is None

    # Stopped: run again by name
    row = prepared("timeout")[1].iloc[0]
    assert row["status"] == "prepare stopped"
    assert (row["runs"], row["stopped"]) == ("1 stopped", [("prepare", "prepare")])
