"""
`migrate-mcor`: the records and test folders of the earlier flow of motion
correction, turned into those of the three steps once.
"""

import json

from datetime import datetime

from test_claims import recorded

from odyn import Database
from odyn.cluster import (
    FINAL_STEP,
    SWEEP_STEP,
    TickReport,
    cluster_folder,
    last_runs,
    main,
    migrate_mcor,
    step_jobs,
    submit_reruns,
    tick,
)
from generate_data import generate


def three_groups(tmp_path) -> Database:
    """Three experiments of alice's, groups 1 to 3."""
    for mouse in (1, 2, 3):
        generate(
            tmp_path,
            acquisitions=2,
            frames=56,
            height=32,
            width=40,
            mouse=f"m{mouse}",
            seed=mouse,
            start=datetime(2026, 7, mouse, 9),
        )
        db = Database(tmp_path, can_create=True, user="alice")
        db.set_mouse(mouse_id=mouse)
        session_id = db.add_session(mouse_id=mouse, session_date=f"2026-07-0{mouse}")
        db.add_experiment(
            session_id=session_id, exp_path=f"2026070{mouse}/m{mouse}/e1", objective=20
        )

    return db


def report(folder, pw_rigid: bool, name="Group_1_e1_test.avi") -> list[str]:
    """The report of a test at the top of `folder`; the names of its files."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(
        json.dumps({"settings": {"pw_rigid": pw_rigid}})
    )
    (folder / "summary.csv").write_text("acq_id\n1\n")
    (folder / name).write_bytes(b"avi")

    return sorted(["metrics.json", "summary.csv", name])


def write(path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


def the_old_flow(tmp_path) -> Database:
    """
    What the earlier flow left for three groups:
    1. a test, then a sweep (its rigid run a job apart, a run run again)
       that wrote `rigid/`, with a folder of an earlier sweep;
    2. a whole test, and a pick that kept it;
    3. a pick whole correction that stopped, its report over the test one,
       and a sweep never submitted.
    And a sweep of a group the database does not have.
    """
    db = three_groups(tmp_path)
    cluster = cluster_folder(tmp_path)
    tops = {g: db.groups[g].mcor_test_folder() for g in (1, 2, 3)}

    # 1
    recorded(
        db, 1, "Group.run_again", {"runs": ["s96_o48_d6"]}, {"runs": ["s96_o48_d6"]}
    )
    asked = int(db.latest_calls("run_again").index[0])
    write(
        cluster / "mcor" / "1.json",
        {
            "group_id": 1,
            "path": "20260701/m1/e1",
            "job_id": "10",
            "user": "alice",
            "whole": False,
            "settings": {},
            "label": None,
            "pick_call_id": None,
            "submitted_at": "2026-10-13 09:00:00",
            "state": "finished",
        },
    )
    write(
        cluster / "sweeps" / "g1.json",
        {
            "main_folder": str(tmp_path),
            "project": None,
            "group_id": 1,
            "user": "alice",
            "test_acqs": 24,
            "max_shift_um": [40, 40],
            "runs": [
                {
                    "strides_um": [96, 96],
                    "overlap_um": [48, 48],
                    "max_deviation_um": 6,
                    "run": "s96_o48_d6",
                }
            ],
            "baseline_job": "20",
            "array_job": "21",
            "submitted_at": "2026-10-13 10:00:00",
            "reruns": {"s96_o48_d6": "30_1"},
            "rerun_call_id": asked,
            "states": {"20": "finished", "30_1": "stopped"},
        },
    )
    report(tops[1], pw_rigid=False)
    report(tops[1] / "rigid", pw_rigid=False)
    report(tops[1] / "s96_o48_d6", pw_rigid=True)
    (tops[1] / "s64_o32_d3").mkdir()

    # 2
    write(
        cluster / "mcor" / "2.json",
        {
            "group_id": 2,
            "path": "20260702/m2/e1",
            "job_id": "40",
            "user": "alice",
            "whole": True,
            "settings": {},
            "label": None,
            "pick_call_id": None,
            "submitted_at": "2026-11-09 09:00:00",
        },
    )
    (cluster / "jobs").mkdir(parents=True)
    (cluster / "jobs" / "odyn-mcor-main-g2-40.out").write_text("...\nfinished now\n")
    (cluster / "jobs" / "odyn-sweep-main-g1-20.out").write_text("...\nfinished now\n")
    recorded(
        db,
        2,
        "Group.pick_mcor_candidate",
        {"run": "rigid", "correct": False},
        {"settings": {"pw_rigid": False}},
    )
    report(tops[2], pw_rigid=False)
    (tops[2] / "full").mkdir()
    (tops[2] / "prepare.json").write_text("{}")

    # 3
    recorded(
        db,
        3,
        "Group.pick_mcor_candidate",
        {"run": "s128_o64_d6"},
        {"settings": {"pw_rigid": True}},
    )
    picked = int(db.latest_calls("pick_mcor_candidate").index[0])
    write(
        cluster / "mcor" / "3.json",
        {
            "group_id": 3,
            "path": "20260703/m3/e1",
            "job_id": "50",
            "user": "bob",
            "whole": True,
            "settings": {"pw_rigid": True, "strides_um": [128, 128]},
            "label": "s128_o64_d6 (all)",
            "pick_call_id": picked,
            "submitted_at": "2026-12-01 09:00:00",
            "state": "stopped",
        },
    )
    write(cluster / "sweeps" / "g3.json", {"group_id": 3, "user": "alice", "runs": []})
    report(tops[3], pw_rigid=True)

    write(cluster / "sweeps" / "g999.json", {"group_id": 999, "array_job": "1"})

    return db


def everything(main_folder) -> dict[str, bytes]:
    """Every file under `main_folder` but the database, and what it has."""
    return {
        str(path.relative_to(main_folder)): path.read_bytes()
        for path in sorted(main_folder.rglob("*"))
        if path.is_file() and ".db" not in path.name and "logs" not in path.parts
    }


def test_the_earlier_flow_becomes_the_three_steps_once(tmp_path, slurm):
    db = the_old_flow(tmp_path)
    tops = {g: db.groups[g].mcor_test_folder() for g in (1, 2, 3)}
    cluster = cluster_folder(tmp_path)
    picks = db.latest_calls("pick_mcor_candidate")
    kept, picked = (int(picks.index[picks["group_id"] == g][0]) for g in (2, 3))
    asked = int(db.latest_calls("run_again").index[0])
    before = everything(tmp_path)

    # Said first, nothing changed
    said = migrate_mcor(tmp_path, None, dry_run=True)
    assert everything(tmp_path) == before
    assert said == [
        "group 1 (20260701/m1/e1):",
        "  mcor/1.json: a test alone, not recorded (rigid/ is there)",
        "  sweeps/g1.json -> mcor/1/sweep-1.json (rigid, s96_o48_d6)",
        "  mcor/1.json -> migrated/mcor/1.json",
        "  sweeps/g1.json -> migrated/sweeps/g1.json",
        "  3 files at the top of the test folder -> migrated/ (rigid/ is there)",
        "  left alone, no job recorded: s64_o32_d3/",
        "group 2 (20260702/m2/e1):",
        f"  mcor/2.json -> mcor/2/final-1.json (rigid, pick {kept})",
        "  mcor/2.json -> mcor/2/sweep-1.json (rigid)",
        "  mcor/2.json -> migrated/mcor/2.json",
        "  3 files at the top of the test folder -> rigid/",
        "group 3 (20260703/m3/e1):",
        "  sweeps/g3.json: never submitted, nothing to record",
        f"  mcor/3.json -> mcor/3/final-1.json (s128_o64_d6, pick {picked})",
        "  mcor/3.json -> migrated/mcor/3.json",
        "  sweeps/g3.json -> migrated/sweeps/g3.json",
        "  3 files at the top of the test folder -> migrated/ (no report of a rigid"
        " run at the top)",
        "sweeps/g999.json: left alone, no group 999",
    ]

    # Then done, as said, from the command line too
    assert main([str(tmp_path), "migrate-mcor"]) == 0
    assert migrate_mcor(tmp_path, None) == [
        "sweeps/g999.json: left alone, no group 999"
    ]
    assert sorted(p.name for p in (cluster / "mcor").iterdir()) == ["1", "2", "3"]
    assert sorted(p.name for p in (cluster / "migrated" / "mcor").iterdir()) == [
        "1.json",
        "2.json",
        "3.json",
    ]

    # Nothing at the top of a test folder but `prepare.json` and folders
    for top in tops.values():
        assert [p.name for p in top.iterdir() if p.is_file()] in ([], ["prepare.json"])

    files = sorted(["Group_1_e1_test.avi", "metrics.json", "summary.csv"])
    assert sorted(p.name for p in (tops[1] / "migrated").iterdir()) == files
    assert sorted(p.name for p in (tops[2] / "rigid").iterdir()) == files

    # The sweep with the last job of each run, the rigid one a job apart
    (tmp_path / "queue.txt").write_text("")
    runs = last_runs(step_jobs(tmp_path, None, SWEEP_STEP)[1])
    assert [(run["run"], run["job_id"], run["state"]) for run in runs] == [
        ("rigid", "20", "finished"),
        ("s96_o48_d6", "30_1", "stopped"),
    ]
    assert runs[1]["settings"] == {
        "pw_rigid": True,
        "strides_um": [96, 96],
        "overlap_um": [48, 48],
        "max_deviation_um": 6,
        "max_shift_um": [40, 40],
        "keep_patch_shifts": False,
    }
    assert runs[1]["migrated_from"] == "sweeps/g1.json"

    # The whole test, a final correction (its state from its log) and the
    # rigid run of the tests; the pick whole correction, a final correction
    [whole] = step_jobs(tmp_path, None, FINAL_STEP)[2]
    assert (whole["run"], whole["pick_call_id"], whole["state"]) == (
        "rigid",
        kept,
        "finished",
    )
    assert whole["settings"] == {"pw_rigid": False, "shifts_opencv": False}
    [rigid] = step_jobs(tmp_path, None, SWEEP_STEP)[2]
    assert (rigid["run"], rigid["job_id"]) == ("rigid", "40")
    [stopped] = step_jobs(tmp_path, None, FINAL_STEP)[3]
    assert (stopped["run"], stopped["user"], stopped["state"]) == (
        "s128_o64_d6",
        "bob",
        "stopped",
    )

    # No pick is corrected again, no run asked again runs again
    assert tick(tmp_path, dry_run=True).tests == []
    report = TickReport()
    submit_reruns(Database(tmp_path), None, report, dry_run=True)
    assert report.tests == [] and asked == runs[1]["rerun_call_id"]

    # What QC shows
    from odyn.qc import my_recordings, my_tests

    tests = my_tests(db, None, my_recordings(db, None, everyone=True), everyone=True)
    assert tests[["group_id", "run", "job", "step"]].values.tolist() == [
        [3, "s128_o64_d6 (all)", "final", "final"],
        [2, "rigid", "rigid", "sweep"],
        [2, "rigid (all)", "final", "final"],
        [1, "rigid", "rigid", "sweep"],
        [1, "s96_o48_d6", "s96_o48_d6", "sweep"],
    ]
    assert tests["folder"].tolist()[1:3] == [
        str(tops[2] / "rigid"),
        str(tops[2] / "full"),
    ]


def test_a_migration_cut_short_goes_on_without_doing_anything_twice(tmp_path):
    db = the_old_flow(tmp_path)
    cluster = cluster_folder(tmp_path)
    migrate_mcor(tmp_path, None)
    top = db.groups[1].mcor_test_folder()

    # Its old record put back, as if it had stopped before moving it, and a
    # file at the top already in `migrated/`
    (cluster / "migrated" / "sweeps" / "g1.json").rename(cluster / "sweeps" / "g1.json")
    report(top, pw_rigid=False)

    assert migrate_mcor(tmp_path, None) == [
        "group 1 (20260701/m1/e1):",
        "  sweeps/g1.json: its sweep record is there already",
        "  sweeps/g1.json -> migrated/sweeps/g1.json",
        "  0 files at the top of the test folder -> migrated/ (rigid/ is there); left"
        " at the top, as migrated/ has them: Group_1_e1_test.avi, metrics.json,"
        " summary.csv",
        "  left alone, no job recorded: s64_o32_d3/",
        "sweeps/g999.json: left alone, no group 999",
    ]
    assert sorted(p.name for p in (cluster / "mcor" / "1").iterdir()) == [
        "sweep-1.json"
    ]


def test_a_group_with_records_of_its_own_keeps_them(tmp_path, slurm):
    from odyn.cluster import submit_final

    from test_mcor_test import prepared

    db = the_old_flow(tmp_path)
    prepared(db, 3)
    pick = {"call_id": 99, "user": "bob", "run": "rigid", "settings": {}}
    submit_final(tmp_path, None, 3, pick)

    said = migrate_mcor(tmp_path, None)

    assert "  mcor/3.json: no final record, the group has its own" in said
    [final] = step_jobs(tmp_path, None, FINAL_STEP)[3]
    assert final["pick_call_id"] == 99 and "migrated_from" not in final
