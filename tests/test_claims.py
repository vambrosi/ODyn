"""
QC decisions as claim files: one per experiment and step, the first one
taken stands until the cluster records it as its author.
"""

import json
import os

import pytest

from generate_data import a_tested_experiment
from test_add_mcor_files import build, write_mcor

from odyn.claims import ClaimTaken, claim, claims, pending_claims
from odyn.cluster import TickReport, apply_claims


def test_the_first_claim_stands_until_the_cluster_records_it(tmp_path):
    path = claim(tmp_path, None, 42, "approve", "alice", excluded=[3])

    with pytest.raises(ClaimTaken, match="alice did it already"):
        claim(tmp_path, None, 42, "approve", "bob")

    # Its author can change it; another step or experiment is free
    claim(tmp_path, None, 42, "approve", "alice", excluded=[3, 7])
    claim(tmp_path, None, 42, "raw", "bob", excluded=[])
    claim(tmp_path, None, 7, "approve", "bob")

    found = pending_claims(tmp_path)
    assert found[(42, "approve")]["excluded"] == [3, 7]
    assert found[(42, "approve")]["at"] == os.stat(path).st_mtime  # the server's
    assert set(found) == {(42, "approve"), (42, "raw"), (7, "approve")}

    with pytest.raises(ValueError, match="Unknown QC step"):
        claim(tmp_path, None, 42, "delete", "alice")


def test_a_refused_claim_stays_with_why_and_can_be_made_again(tmp_path):
    path = claim(tmp_path, None, 42, "pick", "alice", run="rigid", folder="x")
    path.write_text(json.dumps({**json.loads(path.read_text()), "failed": "no"}))

    assert pending_claims(tmp_path)[(42, "pick")]["failed"] == "no"
    claim(tmp_path, None, 42, "pick", "bob", run="rigid", folder="x")  # replaced
    assert "failed" not in pending_claims(tmp_path)[(42, "pick")]


def test_the_tick_records_each_claim_as_its_author(tmp_path, monkeypatch):
    from odyn.qc import latest_raw_checks

    monkeypatch.setenv("PATH", "")
    db, group_id = a_tested_experiment(tmp_path)
    claim(tmp_path, None, group_id, "raw", "alice", excluded=[2])
    folder = claims(tmp_path).folder
    (folder / "g9-approve.json").write_text("")  # still being written: left
    report = TickReport()

    apply_claims(tmp_path, None, report)

    assert latest_raw_checks(db)[group_id]["excluded"] == [2]
    calls = db.calls
    assert calls.loc[calls["method_name"] == "Group.check_raw", "user"].tolist() == [
        "alice"
    ]
    assert report.claims == [f"raw of group {group_id} for alice"]
    [done] = claims(tmp_path).items("done")
    assert done.name.startswith(f"g{group_id}-raw-")  # one per decision
    assert [p.name for p in claims(tmp_path).items()] == ["g9-approve.json"]


def test_a_claim_the_tick_refuses_is_kept_for_its_author(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    db, group_id = a_tested_experiment(tmp_path)
    claim(tmp_path, None, group_id, "again", "alice", runs=[])  # nothing to run
    report = TickReport()

    apply_claims(tmp_path, None, report)

    found = pending_claims(tmp_path)[(group_id, "again")]
    assert found["failed"] and report.rejected and not report.claims

    apply_claims(tmp_path, None, TickReport())  # left until decided again
    assert pending_claims(tmp_path)[(group_id, "again")]["failed"] == found["failed"]


def test_an_approval_submits_the_mean_images_then_the_cell_candidates(tmp_path, slurm):
    from odyn.cluster import cluster_folder

    db, group = build(tmp_path)
    group_id = group.group_id

    # Nothing saved yet: recorded, with nothing to make images of
    claim(tmp_path, None, group_id, "approve", "alice")
    report = TickReport()
    apply_claims(tmp_path, None, report)
    assert report.claims and not report.tests and not report.errors

    write_mcor(tmp_path, 1)
    group.add_mcor_files()
    claim(tmp_path, None, group_id, "approve", "alice")
    report = TickReport()
    apply_claims(tmp_path, None, report)

    assert report.claims == [f"approve of group {group_id} for alice"]
    assert report.tests == [
        f"mean images and Cellpose candidates of group {group_id} submitted"
        " (job 4242)"
    ]
    jobs = cluster_folder(tmp_path) / "jobs"
    script = (jobs / f"cellpose-g{group_id}.sh").read_text()
    means = script.index(f"mean-images --group {group_id} --user alice")
    cells = script.index(f"cellpose --group {group_id} --user alice")
    assert means < cells  # the candidates come from the mean image
    assert "--gres" not in script and "CAIMAN_TEMP" not in script  # no scratch
    assert f"sbatch --parsable --export=NONE {jobs}" in slurm.read_text()


def recorded(db, group_id, method, output, inputs=None):
    """A call of `method` that worked, as the database records one."""
    with db._locked() as con, con:
        con.execute(
            """
            INSERT INTO method_calls
                ( group_id, user, method_name, module, code, parameter_inputs
                , parameters_used, call_output, ended_at )
                VALUES (?, 'bob', ?, 'odyn.groups', '{}', ?, '{}', ?
                       , datetime('now', 'localtime'));
            """,
            [group_id, method, json.dumps(inputs or {}), json.dumps(output)],
        )


def curated(tmp_path, group_id):
    """
    An approved group with Cellpose candidates made after the approval, and
    ROIs curated on them, claimed by alice: the database, the group and the
    fingerprint of the candidates.
    """
    import numpy as np
    import pandas as pd

    from test_add_mcor_files import HEIGHT, WIDTH
    from test_segmentation import drawn_candidates

    from odyn.segmentation import Curated, Edits, fingerprint

    db, group = build(tmp_path)
    write_mcor(tmp_path, 1)
    group.add_mcor_files()
    group.approve_mcor_files()

    found = drawn_candidates()
    found.write(tmp_path / "cellpose_group_1.h5")
    recorded(
        db,
        group_id,
        "Group.save_cellpose_candidates",
        {"candidates": "cellpose_group_1.h5"},
    )

    labels = np.zeros((HEIGHT, WIDTH), np.uint32)
    labels[2:6, 2:6] = 1
    table = pd.DataFrame({"label": [1], "kind": ["cellpose"]})
    Curated(labels, labels > 0, table, Edits(), fingerprint(found)).write(
        tmp_path / "rois.h5"
    )

    return db, group, fingerprint(found)


def test_rois_are_recorded_as_their_curator_then_their_traces_extracted(
    tmp_path, slurm
):
    from odyn.cluster import cluster_folder

    db, group, made_on = curated(tmp_path, 1)
    claim(tmp_path, None, 1, "rois", "alice", path="rois.h5", candidates=made_on)
    report = TickReport()

    apply_claims(tmp_path, None, report)

    assert report.claims == ["rois of group 1 for alice"] and not report.errors
    assert report.tests == ["ROI traces of group 1 submitted (job 4242)"]
    calls = db.calls
    imported = calls[calls["method_name"] == "Group.import_mask"]
    assert imported["user"].tolist() == ["alice"]
    assert group.mask_labels()[1]["mask_path"] == "rois.h5"
    script = (cluster_folder(tmp_path) / "jobs" / "traces-g1.sh").read_text()
    assert "traces --group 1 --user alice" in script
    assert "--gres" not in script and "CAIMAN_TEMP" not in script


def saved_traces(db, group_id, path):
    """A `save_roi_traces` call that saved the file `path`; its id."""
    recorded(db, group_id, "Group.save_roi_traces", None)

    with db._locked() as con, con:
        call_id = con.execute(
            "SELECT MAX(method_call_id) FROM method_calls"
        ).fetchone()[0]
        con.execute(
            "INSERT INTO outputs (method_call_id, file_path, removed)"
            " VALUES (?, ?, 0);",
            [call_id, path],
        )

    return call_id


def test_traces_checked_are_recorded_unless_newer_ones_came(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    db, group_id = a_tested_experiment(tmp_path)
    first, second = (f"outputs/Group_{group_id}_x_roi_traces_{i}.h5" for i in (1, 2))

    def check(path):
        claim(tmp_path, None, group_id, "traces", "alice", path=path)
        report = TickReport()
        apply_claims(tmp_path, None, report)

        return report

    # Nothing to check yet
    assert not check(first).claims
    assert pending_claims(tmp_path)[(group_id, "traces")]["failed"] == (
        "no ROI traces saved"
    )

    # The file shown on the page, the newest: recorded as its author
    saved_traces(db, group_id, first)
    assert check(first).claims == [f"traces of group {group_id} for alice"]
    calls = db.calls
    checks = calls[calls["method_name"] == "Group.check_traces"]
    assert checks["user"].tolist() == ["alice", "alice"]
    assert checks["call_output"].tolist()[-1] == {"traces": first}

    # Newer ones saved since the page read it: refused
    saved_traces(db, group_id, second)
    assert not check(first).claims
    assert pending_claims(tmp_path)[(group_id, "traces")]["failed"] == (
        "newer traces saved since"
    )


@pytest.mark.parametrize(
    "then, why",
    [
        ("candidates", "new Cellpose candidates"),
        ("approval", "new Cellpose candidates being computed"),
        ("pick", "motion correction checked again"),
    ],
)
def test_rois_curated_on_what_changed_since_are_refused(tmp_path, then, why):
    db, group, made_on = curated(tmp_path, 1)

    if then == "candidates":  # made again since, on another image
        made_on = "another fingerprint"
    elif then == "approval":  # approved again: new candidates are on their way
        group.approve_mcor_files()
    else:  # picked again: the motion correction is checked again
        output = {"run": "rigid"}
        recorded(db, 1, "Group.pick_mcor_candidate", output, {"settings": {}})

    claim(tmp_path, None, 1, "rois", "alice", path="rois.h5", candidates=made_on)
    report = TickReport()
    apply_claims(tmp_path, None, report)

    found = pending_claims(tmp_path)[(1, "rois")]
    assert found["failed"] == why and not report.claims and not report.tests
    assert db.calls[db.calls["method_name"] == "Group.import_mask"].empty
