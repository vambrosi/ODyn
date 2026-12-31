"""
Experiments and z-stacks joined with their session and mouse: one row each,
who wrote what about them, and how far the pipeline is on them.
"""

from datetime import date

from generate_data import some_recordings

from odyn import Database
from odyn.browse import (
    ENTERED,
    METADATA,
    Pipeline,
    annotation,
    facts,
    groups,
    linked,
    flagged,
    mice,
    notes,
    pipelines,
    recordings,
    tiffs,
    step_note,
    where,
    written,
)
from odyn.steps import STEPS
from odyn.utils import show_day


def annotate(db, target_type, target_id, **values):
    db.add_annotations(target_type=target_type, target_id=target_id, values=values)


def test_each_recording_has_its_mouse_its_day_and_what_was_written(tmp_path):
    db = some_recordings(tmp_path)
    annotate(db, "experiment", 1, goal="deep cells", depth_goal="deep", flag=True)
    annotate(db, "experiment", 1, depth_goal=None)  # taken back
    annotate(db, "session", 1, goal="before and after ket", note="pupil covered")
    annotate(db, "mouse", 2, note="left bulb")
    annotate(db, "zstack", 2, condition="baseline")
    annotate(db, "group", 1, mcor_note="rigid is enough")

    table = recordings(db)

    # The newest first, a z-stack named after the experiment it goes with
    assert table[["mouse_id", "day", "name"]].reset_index().values.tolist() == [
        ["zstack", 2, 2, "2026-01-02", "z-stack (e1)"],
        ["experiment", 3, 2, "2026-01-02", "e1"],
        ["zstack", 1, 2, "2026-01-02", "z-stack"],
        ["experiment", 2, 1, "2026-01-01", "e2"],
        ["experiment", 1, 1, "2026-01-01", "e1"],
    ]
    row = table.loc[("experiment", 1)]
    assert (row["goal"], row["flag"], row["group_id"]) == ("deep cells", True, 1)
    assert row["session_goal"] == "before and after ket"
    assert row["lines"] == "DAT-Cre (het), TIGRE2 (het)" and row["mouse_sex"] == "F"
    assert row["path"] == "20260101/m1/e1" and row["z_um"] == -61.5
    assert "depth_goal" not in table or table["depth_goal"].isna().all()
    assert table["mouse_note"].tolist()[:3] == ["left bulb"] * 3
    assert table.loc[("zstack", 2), "condition"] == "baseline"
    assert mice(db)["lines"].tolist()[0] == row["lines"]

    # In a few words: its folder, its files, and its notes with those around it
    assert where("experiment", row) == "20260101/m1/e1"
    assert facts("experiment", row, 3) == (
        "20x loop, 3 acquisitions, 1000 x 500 µm, z -61.5 µm, group 1"
    )
    grab = table.loc[("experiment", 2)]
    assert facts("experiment", grab) == "20x grab, 5.0 min, 1000 x 500 µm, group 2"
    stack = table.loc[("zstack", 2)]
    assert where("zstack", stack) == "20260102/m2 z-stack"
    assert facts("zstack", stack) == (
        "20x, 61 slices of 2 µm, z 0 to -120 µm, 500 x 500 µm, e1_z_00001.tif"
    )
    annotate(db, "experiment", 1, note="PMT off\nduring acq 81")
    row = recordings(db).loc[("experiment", 1)]
    assert notes("experiment", row) == (
        "PMT off\nduring acq 81 (experiment);\npupil covered (session);\n"
        "rigid is enough (motion correction)"
    )
    assert notes("zstack", stack) == "left bulb (mouse)"
    assert flagged(row) and not flagged(stack)


def test_an_experiment_can_be_in_several_groups(tmp_path):
    db = some_recordings(tmp_path)
    both = db.add_group([1, 2]).group_id
    annotate(db, "group", 1, mcor_note="alone")
    annotate(db, "group", both, mcor_note="a lot of drift")

    # With the last one it was put in, or any other
    row = dict(recordings(db).loc[("experiment", 1)])
    known = groups(db)
    assert row["group_id"] == both and list(known) == [1, 2, 3, both]
    assert notes("experiment", row) == "a lot of drift (motion correction)"
    assert notes("experiment", row | known[1]) == "alone (motion correction)"
    assert facts("experiment", row | known[1]).endswith("group 1")
    assert notes("experiment", row | known[2]) == ""


def test_an_acquisition_is_called_by_its_tiff(tmp_path):
    db = some_recordings(tmp_path)

    with db._writing() as cur:
        cur.executemany(
            "INSERT INTO acquisitions VALUES (?, 2, ?, ?, 400);",
            [(40 + n, f"2026-01-01 12:0{n}:00", f"m1_e2_0000{n}.tif") for n in (1, 3)],
        )

    assert tiffs(db, 2) == {41: "TIFF 1", 43: "TIFF 3"}
    assert tiffs(db, 1) == {}  # those have no number

    # With its experiment, among others
    both = db.add_group([1, 2])
    assert tiffs(db, both.group_id) == {41: "e2 TIFF 1", 43: "e2 TIFF 3"}


def test_every_column_of_the_files_and_the_mouse_has_a_name(tmp_path):
    class Reads(dict):
        """A row that knows what was read from it."""

        read: set = set()

        def __getitem__(self, column):
            self.read.add(column)

            return super().__getitem__(column)

    db = some_recordings(tmp_path)
    table = recordings(db)
    loop, stack = [Reads(table.loc[key]) for key in (("experiment", 1), ("zstack", 1))]

    def said(row, cells) -> dict:
        return {name: cell(row) for name, cell in cells.items()}

    files = said(loop, METADATA)
    assert (files["Start"], files["Size (px)"]) == ("10:00", "1024 x 512")
    assert files["Size (µm)"] == "1000 x 500"
    files = said(stack, METADATA)
    assert (files["Slices"], files["Z end (µm)"]) == (61, -120)
    assert said(loop, ENTERED["experiment"]) == {"Type": "loop", "Objective": "20x"}
    assert said(stack, ENTERED["zstack"]) == {"Objective": "20x"}
    assert said(loop, ENTERED["mouse"])["Lines"] == "DAT-Cre (het), TIGRE2 (het)"

    # Only what joins the tables is left out, and what names a recording
    joins = {"session_id", "exp_id", "mouse_id", "group_id"}
    joins |= {"exp_number", "day", "name"}
    assert set(table.columns) - Reads.read == joins


def test_the_age_of_the_vials_is_in_words():
    def said(made_on):
        return linked({"panel": "16 Odors", "made_on": made_on}, "2026-01-05")

    assert said("2026-01-05")["Odor panel"] == "16 Odors, made the same day"
    assert said("2026-01-04")["Odor panel"] == "16 Odors, made 1 day before"
    assert said("2026-01-07")["Odor panel"] == "16 Odors, made 2 days after"
    assert linked({"panel": "Old"}, "2026-01-05")["Odor panel"] == "Old"
    assert not any(linked({}, "2026-01-05").values())


def test_a_new_project_has_no_recordings(tmp_path):
    assert recordings(Database(tmp_path, can_create=True, user="ana")).empty


def test_a_project_can_annotate_nothing_or_use_any_name(tmp_path):
    db = some_recordings(tmp_path)

    with db._writing() as cur:
        cur.execute("DELETE FROM annotation_keys;")

    assert len(recordings(db)) == 5

    # Keys named as something else that is known of an experiment
    for applies_to, key in (("experiment", "day"), ("mouse", "id")):
        db.add_annotation_key(
            applies_to=applies_to,
            key=key,
            label=key,
            value_type="text",
            description="called as a column",
        )

    annotate(db, "experiment", 1, day="second")
    annotate(db, "mouse", 1, id="black")
    row = recordings(db).loc[("experiment", 1)]
    assert (row["day"], row["mouse_id"]) == ("2026-01-01", 1)
    assert annotation(row, "experiment", "day") == "second"
    assert annotation(row, "mouse", "id") == "black"


def test_the_last_value_of_each_key_has_who_wrote_it(tmp_path):
    db = some_recordings(tmp_path)
    annotate(db, "experiment", 1, note="first", goal="deep cells")
    annotate(Database(tmp_path, user="ben"), "experiment", 1, note="second")
    annotate(db, "session", 1, note="wrong day")
    annotate(db, "session", 1, note=None)

    annotate(db, "experiment", 2, note="third")
    targets = [("experiment", 1), ("experiment", 2), ("session", 1), ("mouse", 1)]
    found = written(db, targets)

    today = date.today().isoformat()
    assert list(found) == targets
    note = found["experiment", 1]["note"]
    assert (note.value, note.user, note.called_at[:10]) == ("second", "ben", today)
    assert found["experiment", 1]["goal"].user == "ana"
    assert found["experiment", 2]["note"].value == "third"
    assert found["session", 1] == found["mouse", 1] == {}


def test_each_experiment_has_the_steps_of_its_pipeline():
    def job(group_id, step, state="finished", **more):
        return {
            "group_id": group_id,
            "path": f"20260101/m1/e{group_id}",
            "step": step,
            "state": state,
            "pick_call_id": None,
            **more,
        }

    def added(number, sync):
        path, day = f"20260101/m1/e{number}", "2026-12-01 19:47:46"

        return {"path": path, "sync": sync, "user": "ana", "submitted_at": day}

    summary = {
        "recordings": [added(1, "succeeded"), added(2, "CLOCK_SKEW, NO_CAMERA")]
        + [added(3, "FAILED, MULTIPLE_SYNC_FILES"), added(4, "not processed")],
        "tests": [
            job(1, "prepare"),
            job(1, "sweep", finished_at="2026-12-02 03:00:00"),
            job(1, "sweep", "running", finished_at=""),
            job(1, "final", pick_call_id=5, finished_at="2026-12-04 05:00:00"),
            *[job(2, step) for step in ("prepare", "sweep")],
            job(3, "prepare", "running"),
            job(4, "prepare", "running"),
        ],
        "raw_checks": {
            "1": {"call_id": 4, "user": "eva", "excluded": [81]}
            | {"called_at": "2026-12-02 09:00:00"},
            "2": {"call_id": 3, "excluded": [], "called_at": "2026-12-02 09:00:00"},
        },
        "picks": {
            "1": {"call_id": 5, "user": "ben", "run": "s128"}
            | {"called_at": "2026-12-03 10:00:00"}
        },
        "approvals": {
            "1": {"call_id": 9, "user": "ana", "called_at": "2026-12-09 18:18:15"}
        },
        "segmentation": {
            "1": {
                "candidates": {"call_id": 10, "state": "done", "user": "ana"},
                "rois": {"call_id": 7, "state": "done", "user": "eva", "count": 316}
                | {"called_at": "2026-11-30 16:08:20"},
            }
        },
    }
    claimed = {(2, "raw"): {"user": "eva", "excluded": [1, 2]}}

    found = [*pipelines(summary, claimed).values()]
    said_now = ["ready to curate", "ready to pick", "preparing", "preparing"]
    assert [one.status for one in found] == said_now

    def said(pipeline: Pipeline) -> dict:
        about = {step.name: step_note(step, pipeline) for step in STEPS}

        return {name: one for name, one in about.items() if one != ("", False)}

    # Who did each, when, and what came out. The ROIs are older than the
    # approval, and a raw check claimed again has not the day of the last
    by = f"ana, {show_day('2026-12-01')}", False
    assert said(found[0]) == {
        "added": by,
        "raw": (f"1 excluded, eva, {show_day('2026-12-02')}", False),
        "sweep": (show_day("2026-12-02"), False),
        "pick": (f"s128, ben, {show_day('2026-12-03')}", False),
        "final": (show_day("2026-12-04"), False),
        "approve": (f"ana, {show_day('2026-12-09')}", False),
        "rois": (f"316 ROIs, eva, {show_day('2026-11-30')}", True),
    }
    assert said(found[1]) == {
        "added": by,
        "sync": ("clock skew, no camera", False),
        "raw": ("2 excluded, eva", False),
        "pick": ("to do", False),
    }

    # The sync file holds nothing back, whether it failed or is still to come
    for one, note in zip(found[2:], ("multiple sync files", "not processed")):
        assert said(one) == {
            "added": by,
            "sync": (note, False),
            "prepare": ("running", False),
        }

    assert [one.parts["recording"] for one in found] == [
        *("added", "added"),
        "sync file failed",
        "sync file not processed",
    ]

    # A decision waiting for the cluster says so on its step
    waiting = {(2, "pick"): {"user": "ben", "run": "s64"}}
    pick = next(step for step in STEPS if step.name == "pick")
    assert step_note(pick, pipelines(summary, waiting)["20260101/m1/e2"]) == (
        "s64 picked by ben (waiting for cluster)",
        False,
    )
    assert pipelines({"recordings": [], "tests": []}) == {}
