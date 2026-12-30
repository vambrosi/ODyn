"""
Experiments and z-stacks joined with their session and mouse: one row each,
and who wrote what about them.
"""

from datetime import date

from generate_data import some_recordings

from odyn import Database
from odyn.browse import (
    annotation,
    facts,
    flagged,
    mice,
    notes,
    recordings,
    where,
    written,
)


def annotate(db, target_type, target_id, **values):
    db.add_annotations(target_type=target_type, target_id=target_id, values=values)


def test_each_recording_has_its_mouse_its_day_and_what_was_written(tmp_path):
    db = some_recordings(tmp_path)
    annotate(db, "experiment", 1, goal="deep cells", depth_goal="deep", flag=True)
    annotate(db, "experiment", 1, depth_goal=None)  # taken back
    annotate(db, "session", 1, goal="before and after ket", note="pupil covered")
    annotate(db, "mouse", 2, note="left bulb")
    annotate(db, "zstack", 2, condition="baseline")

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
    assert notes(row) == "PMT off during acq 81; pupil covered (session)"
    assert notes(stack) == "left bulb (mouse)"
    assert flagged(row) and not flagged(stack)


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

    found = written(db, {"experiment": 1, "session": 1, "mouse": 1})

    today = date.today().isoformat()
    assert set(found) == {"experiment", "session", "mouse"}
    note = found["experiment"]["note"]
    assert (note.value, note.user, note.called_at[:10]) == ("second", "ben", today)
    assert found["experiment"]["goal"].user == "ana"
    assert found["session"] == found["mouse"] == {}
