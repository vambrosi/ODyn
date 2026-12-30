"""
Experiments and z-stacks joined with what they belong to, to browse them.

`recordings` is one table with a row for each: its mouse, its day, what its
files say, and what was written about it, its session and its mouse. `written`
says who wrote each of these last, and when.

**USAGE**
```python
table = recordings(db)
deep = table.query("mouse_id == 301 and depth_goal == 'deep'")
deep[["day", "name", "goal", "session_note"]]
```

No Qt in here: the Experiments page shows it, and a notebook can read it.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

# What an annotation of a row is about: the row itself, its session or its mouse
EXPERIMENT, ZSTACK, SESSION, MOUSE = "experiment", "zstack", "session", "mouse"


def mice(db) -> pd.DataFrame:
    """
    `db.mice`, with the `lines` (and genotypes) and the `viruses` of each
    mouse in words.
    """
    lines = db.mouse_lines
    carried = lines["line_name"] + " (" + lines["genotype"] + ")"

    return db.mice.assign(
        lines=carried.groupby(level=0).agg(", ".join),
        viruses=db.mouse_viruses["virus_name"].groupby(level=0).agg(", ".join),
    )


def recordings(db) -> pd.DataFrame:
    """
    One row per experiment and z-stack, the newest first, by `kind`
    ("experiment" or "zstack") and `id`:
    - `mouse_id`, `day`, `name` ("e1", "z-stack", or "z-stack (e1)" for one that
    goes with e1), its `path` from the main folder and its `start`
    - `session_id`, `group_id` (the first group of an experiment) and `exp_id`
    (of a z-stack, the experiment it goes with)
    - what its files say (`objective`, `height_um`, ...), as in
    `db.experiments` and `db.zstacks`
    - the `mouse_sex`, `mouse_dob`, `lines` and `viruses` of its mouse
    - its annotations, by key, those of its session as `session_<key>`, and
    those of its mouse as `mouse_<key>` (see `annotation`)
    """
    sessions = (
        db.sessions[["mouse_id", "session_date"]]
        .rename(columns={"session_date": "day"})
        .join(mice(db).drop(columns="added_to_db_at"), on="mouse_id")
    )
    links = db.group_experiments.reset_index()
    names = "e" + db.experiments["exp_number"].astype(str)
    experiments = db.experiments.assign(
        name=names,
        group_id=links.groupby("exp_id")["group_id"].min(),
        exp_id=lambda rows: rows.index,
    ).rename(columns={"exp_path": "path", "exp_start": "start"})
    zstacks = db.zstacks.assign(
        name=[
            "z-stack" if pd.isna(exp_id) else f"z-stack ({names[exp_id]})"
            for exp_id in db.zstacks["exp_id"]
        ]
    ).rename(columns={"raw_path": "path", "zstack_start": "start"})
    kinds = {EXPERIMENT: experiments, ZSTACK: zstacks}
    found = (
        pd.concat({kind: rows.astype(object) for kind, rows in kinds.items()})
        .rename_axis(["kind", "id"])
        .drop(columns="added_to_db_at")
        .infer_objects()
        .join(sessions, on="session_id")
    )
    own = pd.concat({kind: _annotations(db, kind) for kind in kinds})

    for written_on, on in (
        (own, ["kind", "id"]),
        (_annotations(db, SESSION).add_prefix("session_"), "session_id"),
        (_annotations(db, MOUSE).add_prefix("mouse_"), "mouse_id"),
    ):
        found = found.join(written_on, on=on, rsuffix=ANNOTATED)

    return found.sort_values("start", ascending=False, kind="stable")


# After the name of an annotation called as another column of `recordings`
ANNOTATED = "_annotated"


def annotation(row: Mapping[str, Any], target: str, key: str) -> Any:
    """
    What is annotated under `key` on a row of `recordings` itself (`target`
    is its kind), on its session or on its mouse.
    """
    name = f"{target}_{key}" if target in (SESSION, MOUSE) else key

    return row.get(name + ANNOTATED, row.get(name))


def _annotations(db, target_type: str) -> pd.DataFrame:
    """`db.annotations_for`, empty when the project annotates none of them."""
    if target_type not in db.annotation_keys.index.get_level_values("applies_to"):
        return pd.DataFrame()

    return db.annotations_for(target_type)


class Written(NamedTuple):
    """The last value written under a key, by whom and when."""

    value: Any
    user: str
    called_at: str


# Through the index of the annotations, a few pages for each target. SQLite
# gives the other columns from the row with the MAX
WRITTEN_QUERY = """
WITH targets (target_type, target_id) AS (VALUES {places})
SELECT target_type, key, value, user, called_at, MAX(annotation_id)
FROM targets
JOIN annotations USING (target_type, target_id)
JOIN method_calls USING (method_call_id)
GROUP BY target_type, target_id, key;
"""


def written(db, targets: Mapping[str, int]) -> dict[str, dict[str, Written]]:
    """
    What is annotated on each of `targets` (`{"experiment": 12, "session": 9}`),
    by key. A key that was cleared is left out.
    """
    query = WRITTEN_QUERY.format(places=", ".join(["(?, ?)"] * len(targets)))
    rows = db.from_query(query, [part for pair in targets.items() for part in pair])
    found: dict[str, dict[str, Written]] = {name: {} for name in targets}

    for row in rows.itertuples():
        if not pd.isna(row.value):
            about = Written(row.value, str(row.user), str(row.called_at))
            found[row.target_type][row.key] = about

    return found


def acquisition_count(db, kind: str, row_id: int) -> None | int:
    """How many acquisitions an experiment has (`None` for a z-stack)."""
    if kind != EXPERIMENT:
        return None

    query = "SELECT COUNT(*) AS count FROM acquisitions WHERE exp_id = ?;"

    return int(db.from_query(query, [int(row_id)])["count"].iloc[0])


def where(kind: str, row: Mapping[str, Any]) -> str:
    """How a row of `recordings` is called: by its folder, or its day and mouse."""
    if kind == EXPERIMENT:
        return str(row["path"])

    return f"{str(row['day']).replace('-', '')}/m{int(row['mouse_id'])} z-stack"


def facts(kind: str, row: Mapping[str, Any], acquisitions: None | int = None) -> str:
    """What the files of a row of `recordings` say, in a line."""
    size = f"{row['width_um']:.0f} x {row['height_um']:.0f} µm"
    said = [f"{int(row['objective'])}x {row['exp_type'] if kind == EXPERIMENT else ''}"]

    if kind == ZSTACK:
        said += [
            f"{int(row['slice_count'])} slices of {row['z_step_um']:g} µm",
            f"z {row['z_start_um']:g} to {row['z_end_um']:g} µm",
            size,
            Path(str(row["path"])).name,
        ]
    else:
        if row["exp_type"] == "grab":
            minutes = row["frames_per_slice"] / row["frame_rate"] / 60
            said.append(f"{minutes:.1f} min")
        elif acquisitions is not None:
            said.append(f"{acquisitions} acquisitions")

        said.append(size)
        said += [] if pd.isna(row["z_um"]) else [f"z {row['z_um']:g} µm"]
        said += [f"group {int(row['group_id'])}"] if row["group_id"] > 0 else []

    return ", ".join(part.strip() for part in said)


def notes(row: Mapping[str, Any]) -> str:
    """The notes on a row of `recordings`, its session and its mouse, in a line."""
    said = []

    for target, about in (
        (EXPERIMENT, ""),
        (SESSION, " (session)"),
        (MOUSE, " (mouse)"),
    ):
        text = annotation(row, target, "note")

        if isinstance(text, str):
            said.append(" ".join(text.split()) + about)

    return "; ".join(said)


def flagged(row: Mapping[str, Any]) -> bool:
    """Whether a row of `recordings` or its session has a flag."""
    return any(annotation(row, of, "flag") is True for of in (EXPERIMENT, SESSION))
