"""
The QC view: built where the share is quick to list, read by the app as one
file, and the same wherever the main folder is mounted.
"""

import json
import os

from generate_data import a_tested_experiment, some_recordings

from odyn.browse import pipelines
from odyn.cluster.slurm import _job_state
from odyn.qc import (
    QC_VERSION,
    qc_path,
    qc_summary,
    read_qc_summary,
    recording_links,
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


def test_the_view_has_what_goes_with_each_experiment(tmp_path):
    db = some_recordings(tmp_path)

    # Five acquisitions, in two runs of a program, one condition after another,
    # and one with no trial. Vials made on two days, and two videos
    with db._writing() as cur:
        cur.execute("DELETE FROM acquisitions;")
        cur.executescript("""
            INSERT INTO odors (odor_id, odor_name) VALUES (901, 'lemon');
            INSERT INTO panels (panel_id, panel_name) VALUES (9, 'Two odors');
            INSERT INTO panel_positions (panel_id, vial_position, odor_id)
                VALUES (9, 1, 901), (9, 2, 901);
            INSERT INTO vials ( vial_id, panel_id, vial_position, vial_sccm
                              , total_sccm, total_volume_ml, made_on )
                VALUES (1, 9, 1, 100, 1000, 5, '2025-12-30')
                     , (2, 9, 2, 100, 1000, 5, '2025-12-27');
            INSERT INTO experiment_vials VALUES (1, 1), (1, 2);
            INSERT INTO programs ( program_id, exp_id, program_name, program_type
                                 , program_start, program_path )
                VALUES (1, 1, 'passive', 'passive', '2026-01-01 10:00:00', 'a')
                     , (2, 1, 'passive', 'passive', '2026-01-01 11:00:00', 'b');
            """)

        for n, program_id in enumerate((1, 1, 2, 2, None), start=2):
            when = f"2026-01-01 1{n}:00:00"
            cur.execute(
                "INSERT INTO acquisitions VALUES (?, 1, ?, ?, 400);",
                (n, when, f"20260101/m1/e1/raw/m1_e1_0000{n}.tif"),
            )

            if program_id is not None:
                cur.execute(
                    "INSERT INTO trials VALUES (?, ?, ?, ?, 901, 'na', ?, ?, 1);",
                    (n, when, when, when, n, program_id),
                )

        for name in ("one.mp4", "two.mp4"):
            cur.execute(
                "INSERT INTO streams (exp_id, stream_type, file_path, method_call_id)"
                " VALUES (1, 'pupil_video', ?, 1);",
                (name,),
            )

    for acq_id, condition in ((2, "ket/xyl"), (2, "baseline"), (3, "baseline")):
        db.add_annotations(
            target_type="acquisition", target_id=acq_id, values={"condition": condition}
        )

    db.add_annotations(
        target_type="acquisition", target_id=5, values={"condition": "ket/xyl"}
    )

    # By TIFF number. The last condition counts, and the oldest vial
    assert recording_links(db) == {
        1: {
            "conditions": {"baseline": "2-3", "ket/xyl": "5"},
            "programs": {"passive": "2-3, 4-5"},
            "panel": "Two odors",
            "made_on": "2025-12-27",
            "videos": 2,
        }
    }
    assert qc_summary(db)["links"]["1"]["videos"] == 2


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

    from odyn.app.qc_rows import qc_view

    summary = read_qc_summary(db.main_folder)
    experiments, segmentation = qc_view(
        summary, pipelines(summary), db.main_folder, "tester", tmp_path / "base"
    )
    assert segmentation.empty  # not approved

    assert experiments["path"].tolist() == ["20260304/m1/e1"]
    assert experiments["bytes"].iloc[0] > 0  # sizes from the file lists
    assert [run.name for run in experiments.iloc[0]["finished"]] == [
        "rigid",
        "s96_o48_d6",
    ]
    assert not os.path.exists(top)


def test_the_approved_experiments_have_their_segmentation_and_its_claims(tmp_path):
    import pandas as pd
    import pytest

    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from odyn.app import cache
    from odyn.app.curation_window import draft_name
    from odyn.app.qc_rows import segmentation_rows
    from odyn.segmentation import group_files

    done = {"state": "done", "user": "ana", "called_at": "2026-11-17 11:00:00"}
    tests = [
        {"group_id": n, "path": path, "step": "sweep", "state": "finished"}
        for n, path in enumerate(("a/e1", "b/e1", "c/e1"), start=1)
    ]
    summary = {
        "recordings": [],
        "tests": tests,
        "approvals": {"1": {"call_id": 10}, "2": {"call_id": 20}},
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

    def shown(claimed=None, base=None):
        """The rows, with the status of each segmentation."""
        found = pipelines(summary, claimed)
        rows = segmentation_rows(pd.DataFrame(tests), found, tmp_path, "ana", base)

        return rows.assign(
            status=[found[path].parts["segmentation"] for path in rows["path"]]
        )

    # A draft of ana here, for the second
    _, candidates = group_files(tmp_path, "b/e1", 2)
    here = cache.local_folder(tmp_path, candidates.parent, tmp_path / "base")
    here.mkdir(parents=True)
    (here / draft_name(2, "ana")).write_text("{}")
    rows = shown({(2, "rois"): {"user": "bob", "rois": 7}}, tmp_path / "base")

    assert rows["path"].tolist() == ["a/e1", "b/e1"]  # the approved ones
    assert rows["status"].tolist() == [
        "done",
        "submitted by bob (waiting for cluster)",
    ]
    assert rows["draft here"].tolist() == [False, True]
    assert rows["curatable"].tolist() == [True, True]
    assert rows["traced"].tolist() == [True, False]  # opened on the traces
    assert rows["checkable"].tolist() == [False, False]  # checked already
    assert rows["since"].tolist() == [[12], [None]]  # the ROIs a draft follows

    refused = {(1, "rois"): {"user": "bob", "failed": "new Cellpose candidates"}}
    assert shown(refused)["status"].tolist() == [
        "refused submission: new Cellpose candidates",
        "ready to curate",
    ]

    # Traces not checked yet; then a check of them claimed, or refused, and
    # new ROIs, which say more
    del summary["segmentation"]["1"]["checked"]

    def first(claimed):
        return tuple(shown(claimed)[["status", "traced", "checkable"]].iloc[0])

    assert first({}) == ("ready to check traces", True, True)
    checked = {(1, "traces"): {"user": "bob", "path": "outputs/t.h5"}}
    assert first(checked) == (
        "traces checked by bob (waiting for cluster)",
        True,
        False,
    )
    late = {(1, "traces"): {"user": "bob", "failed": "newer traces saved since"}}
    assert first(late) == (
        "refused traces check: newer traces saved since",
        True,
        True,  # checked again, on the newer ones
    )
    assert first({**checked, (1, "rois"): {"user": "ana", "rois": 3}}) == (
        "submitted by ana (waiting for cluster)",
        True,
        False,
    )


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


def test_the_list_has_what_waits_at_each_step(tmp_path):
    import pandas as pd
    import pytest

    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from odyn.app.qc_rows import QUEUE_COLUMNS, qc_view, submitted, to_do
    from odyn.qc import TEST_COLUMNS, TEST_HIDDEN

    first, second = "20260304/m1/e1", "20260304/m1/e2"
    both, last = f"{first}, {second}", "20260412/m208/e1"
    stack, alone = "20260412/m208/zstacks/z_00001.tif", "20260412/m208/e2"

    def recording(kind, row_id, path, day, sync=""):
        about = {"kind": kind, "id": row_id, "path": path, "sync": sync}

        return {**about, "submitted_at": f"{day} 09:00:00", "user": "ana"}

    def job(group_id, path, step, state, day=""):
        about = {"group_id": group_id, "path": path, "step": step, "state": state}
        top = str(group_id)
        about |= {"folder": f"{top}/rigid", "experiment_folder": top, "run": "rigid"}

        return (
            dict.fromkeys((*TEST_COLUMNS, *TEST_HIDDEN)) | about | {"finished_at": day}
        )

    called = {"user": "ana", "state": "done"}
    summary = {
        "recordings": [
            recording("experiment", 3, last, "2026-04-12", "FAILED, NO_SYNC_FILE"),
            recording("experiment", 4, alone, "2026-04-12", "not processed"),
            recording("zstack", 1, stack, "2026-04-12"),
            recording("experiment", 1, first, "2026-03-04", "succeeded"),
            recording("experiment", 2, second, "2026-03-04", "succeeded"),
        ],
        "missing": [
            {"target_type": "zstack", "target_id": 1, "key": key, "label": label}
            for key, label in (("goal", "Goal"), ("depth", "Depth"))
        ],
        "tests": [
            job(7, both, "sweep", "finished", "2026-03-05 10:00:00"),
            job(8, first, "sweep", "finished", "2026-03-05 11:00:00"),
            {**job(8, first, "final", "timeout"), "pick_call_id": 7},
            job(9, last, "sweep", "finished", "2026-04-13 10:00:00"),
            job(9, last, "sweep", "running"),
        ],
        "raw_checks": {
            "7": {**called, "call_id": 5, "called_at": "2026-03-06 09:00:00"}
        }
        | {"8": {**called, "call_id": 6}},
        "picks": {"8": {**called, "call_id": 7, "run": "rigid"}},
        "files": {"9": {}, "9/full": {"raw.avi": [96, 5.0]}},
    }
    queue = {"path": "queue/1.json", "kind": "experiment", "id": "queue/1.json"}
    queue |= {"user": "ana", "session": "20260501/m9", "day": "2026-05-01"}
    queue |= {"mouse_id": 9, "name": "e1", "submitted_at": "2026-05-01 18:00:00"}
    queue |= {"state": "failed", "progress": "No TIFF files"}

    def listed(claimed=None, **changed) -> list[tuple]:
        sent = pd.DataFrame([{**queue, **changed}], columns=QUEUE_COLUMNS)
        steps = pipelines(summary, claimed)
        steps |= {row["path"]: submitted(row) for row in sent.to_dict("records")}
        view = qc_view(summary, steps, tmp_path, "ana", tmp_path / "base")
        rows = [some.set_axis(list(some["group_id"])) for some in view]

        return to_do(summary, steps, *rows, sent)

    # In the order of the steps, the newest first at each, and since when the
    # last of those before was done. An experiment is there for each step it is
    # at, and a group of several once
    def said(rows) -> list[tuple]:
        return [(one.under, one.path, one.what, str(one.since)) for one in rows]

    rows = listed()
    assert said(rows) == [
        ("fill in", stack, "Goal, Depth", "2026-04-12"),
        ("added", "queue/1.json", "No TIFF files", "2026-05-01"),
        ("sync", last, "failed: no sync file", "2026-04-12"),
        ("raw", last, "raw video, 1 of 2 tests", "2026-04-12"),
        ("pick", both, "1 test to compare", "2026-03-06"),
        ("final", first, "stopped, with rigid", "2026-03-05"),
        ("cluster", alone, "preparing", "2026-04-12"),
    ]

    # Whether its files are here, where that matters. And what is known of each
    # before the database is read
    assert [one.files for one in rows if one.files] == ["no, 96 B"]
    known = {one.path: one.known for one in rows}
    assert known["queue/1.json"] == queue
    assert known[stack]["name"] == "z-stack" and known[stack]["id"] == 1
    assert known[last] == {
        "path": last,
        "kind": "experiment",
        "id": 3,
        "group_id": 9,
        "mouse_id": 208,
        "day": "2026-04-12",
        "name": "e1",
    }

    # A decision waits for the cluster to record it, unless it was refused
    picked = {"user": "ana", "run": "rigid"}
    assert said(listed({(7, "pick"): picked}, state="waiting", progress="12 of 40"))[
        4:
    ] == [
        ("cluster", "queue/1.json", "12 of 40", "2026-05-01"),
        ("cluster", alone, "preparing", "2026-04-12"),
        ("cluster", both, "rigid picked by ana", "2026-03-06"),
    ]
    refused = said(listed({(7, "pick"): {**picked, "failed": "no such run"}}))
    assert refused[4] == ("pick", both, "refused pick: no such run", "2026-03-06")

    # Nothing left to do, once approved and with its traces checked
    summary["approvals"] = {"8": {**called, "call_id": 8}}
    done = {name: {**called, "call_id": 9} for name in ("candidates", "rois", "traces")}
    summary["segmentation"] = {
        "8": {**done, "checked": {**called, "call_id": 10, "called_at": "2026-03-07"}}
    }
    assert said(listed())[-1] == ("finished", first, "", "2026-03-07")


def test_the_window_of_an_experiment_opens_on_the_step_to_do(tmp_path):
    import pandas as pd
    import pytest

    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from odyn.app.qc_rows import my_experiments
    from odyn.qc import TEST_COLUMNS, TEST_HIDDEN

    def row(prepare, runs=(), final=None, claimed=None, **found):
        rows = [("prepare", prepare, None), *(("sweep", state, None) for state in runs)]
        rows += [] if final is None else [("final", final, 5)]
        jobs = pd.DataFrame(rows, columns=["step", "state", "pick_call_id"]).assign(
            group_id=1,
            path="a/e1",
            run="rigid",
            folder="t",
            experiment_folder=str(tmp_path),
        )
        jobs = jobs.reindex(columns=[*TEST_COLUMNS, *TEST_HIDDEN])
        summary = {name: {"1": one} for name, one in found.items()}
        summary |= {"recordings": [], "tests": jobs.to_dict("records")}
        claimed = {(1, name): one for name, one in (claimed or {}).items()}
        steps = pipelines(summary, claimed)

        return my_experiments(jobs, steps, tmp_path, tmp_path).iloc[0]

    def pages(*args, **found):
        found = row(*args, **found)

        return found["closed"], found["at"]

    raw_first, no_pick = "Finish the raw check first", "Pick a candidate first"
    raw = {"raw_checks": {"call_id": 4, "excluded": [9]}}
    picked = {**raw, "picks": {"call_id": 5, "run": "rigid"}}
    swept = "finished", ["finished", "running"]

    # Nothing open yet, then each step once those before it are done
    closed = ["Prepare is still running", raw_first, no_pick]
    assert pages("running") == (closed, 0)
    assert pages(*swept) == ([None, raw_first, no_pick], 0)
    waits = "The sweep is still running"
    assert pages("finished", ["waiting"], **raw) == ([None, waits, no_pick], 0)
    assert pages(*swept, **raw) == ([None, None, no_pick], 1)

    # Picked: the tests until the final correction is done
    correcting = "The final correction is still running"
    assert pages(*swept, **picked) == ([None, None, correcting], 1)
    stopped = "The final correction stopped"
    assert pages(*swept, "stopped", **picked) == ([None, None, stopped], 1)
    assert pages(*swept, "finished", **picked) == ([None] * 3, 2)

    # A raw check opens the tests once claimed, with its exclusions, and a
    # draft of it still follows the one recorded. A refused one does not
    claimed = {"raw": {"user": "bob", "excluded": [4]}}
    found = row(*swept, claimed=claimed)
    assert (found["checked"], found["excluded"], found["at"]) == (True, [4], 1)
    assert found["since"][0] == [None, None]
    found = row(*swept, claimed=claimed, **raw)
    assert (found["excluded"], found["since"][0]) == ([4], [4, None])
    refused = {"raw": {**claimed["raw"], "failed": "no such acquisition"}}
    found = row(*swept, claimed=refused)
    assert (found["checked"], found["excluded"], found["at"]) == (False, [], 0)
    assert found["status"] == "refused raw check: no such acquisition"


def test_an_experiment_with_only_prepare_has_its_row(tmp_path, monkeypatch):
    import pytest

    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from odyn.app.qc_rows import my_experiments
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
        steps = pipelines({"recordings": [], "tests": tests.to_dict("records")})

        return tests, my_experiments(tests, steps, db.main_folder, tmp_path / "base")

    tests, experiments = prepared("running")
    assert tests[["run", "state", "job", "step"]].values.tolist() == [
        ["prepare", "running", "prepare", "prepare"]
    ]
    row = experiments.iloc[0]
    assert (row["status"], row["stopped"]) == ("preparing", [])
    assert row["finished"] == [] and row["at"] == 0

    # Finished: the raw check opens at once, before any sweep
    row = prepared("finished")[1].iloc[0]
    assert row["status"] == "ready for raw check" and row["closed"][0] is None

    # Stopped: run again by name
    row = prepared("timeout")[1].iloc[0]
    assert row["status"] == "prepare stopped"
    assert row["stopped"] == [("prepare", "prepare")]
