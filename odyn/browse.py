"""
Experiments and z-stacks joined with what they belong to, to browse them.

`recordings` is one table with a row for each: its mouse, its day, what its
files say, and what was written about it, its session, its mouse and its group.
`written` says who wrote each of these last, and when.

**USAGE**
```python
table = recordings(db)
deep = table.query("mouse_id == 301 and depth_goal == 'deep'")
deep[["day", "name", "goal", "session_note"]]
```

No Qt in here: the Experiments page shows it, and a notebook can read it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from .claims import claims_of
from .qc import step_records
from .steps import (
    CLAIMED,
    DONE,
    FINISHED_STATES,
    MCOR,
    OPEN,
    RECORDING,
    REFUSED,
    RUNNING,
    SEGMENTATION,
    STEPS,
    STOPPED,
    Decision,
    Step,
    at_steps,
    claim_status,
    claim_text,
    progress,
    status,
)
from .utils import acquisition_number, show_day

# What an annotation of a row is about: the row itself, its session, its mouse
# or its group
EXPERIMENT, ZSTACK, SESSION, MOUSE = "experiment", "zstack", "session", "mouse"
GROUP = "group"

# How each is called, but for the group, which has only what the QC says
NAMES = {
    EXPERIMENT: "experiment",
    ZSTACK: "z-stack",
    SESSION: "session",
    MOUSE: "mouse",
}

# What is shown apart from the other annotations: the notes and the flags, and
# the notes on the QC of a group, by what each is about
NOTE, FLAG = "note", "flag"
QC_NOTES = {"mcor_note": "motion correction", "segmentation_note": "segmentation"}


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
    - `session_id`, `group_id` (the last group of an experiment) and `exp_id`
    (of a z-stack, the experiment it goes with)
    - what its files say (`objective`, `height_um`, ...), as in
    `db.experiments` and `db.zstacks`
    - the `mouse_sex`, `mouse_dob`, `lines` and `viruses` of its mouse
    - its annotations, by key, and those of its session, its mouse and its
    group as `session_<key>`, `mouse_<key>` and `group_<key>` (see `annotation`)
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
        group_id=links.groupby("exp_id")["group_id"].max(),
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
        (_annotations(db, GROUP).add_prefix("group_"), "group_id"),
    ):
        found = found.join(written_on, on=on, rsuffix=ANNOTATED)

    return found.sort_values("start", ascending=False, kind="stable")


def groups(db) -> dict[int, dict[str, Any]]:
    """
    What each group gives to a row of `recordings`: its `group_id` and what is
    annotated on it. An experiment can be in several, and has the last there.
    """
    rows = _annotations(db, GROUP).add_prefix("group_")
    rows = rows.reindex(db.group_experiments.index.unique())

    return rows.assign(group_id=rows.index).to_dict("index")


# After the name of an annotation called as another column of `recordings`
ANNOTATED = "_annotated"


def annotation(row: Mapping[str, Any], target: str, key: str) -> Any:
    """
    What is annotated under `key` on a row of `recordings` itself (`target`
    is its kind), on its session, on its mouse or on its group.
    """
    name = f"{target}_{key}" if target in (SESSION, MOUSE, GROUP) else key

    return row.get(name + ANNOTATED, row.get(name))


Said = Callable[[Mapping[str, Any]], Any]  # what is said of a row


def objective(row: Mapping[str, Any]) -> str:
    return f"{int(row['objective'])}x"


def _rounded(column: str, digits: int) -> Said:
    return lambda row: None if pd.isna(row[column]) else round(row[column], digits)


# What a row of `recordings` has besides its annotations and its group: every
# column of its tables but the ids that join them. What someone entered, by what
# it is about and its name in the form for it
ENTERED: dict[str, dict[str, Said]] = {
    EXPERIMENT: {"Type": lambda row: row["exp_type"], "Objective": objective},
    ZSTACK: {"Objective": objective},
    MOUSE: {
        "Sex": lambda row: row["mouse_sex"],
        "Date of birth": lambda row: row["mouse_dob"],
        "Lines": lambda row: row["lines"],
        "Viruses": lambda row: row["viruses"],
    },
}

# And what its files say, blank for what it has not (the slices of a loop)
METADATA: dict[str, Said] = {
    "Start": lambda row: f"{row['start']:%H:%M}",
    "Size (px)": lambda row: f"{int(row['width_px'])} x {int(row['height_px'])}",
    "Size (µm)": lambda row: f"{row['width_um']:.0f} x {row['height_um']:.0f}",
    "Frame rate (Hz)": _rounded("frame_rate", 2),
    "Frames per slice": lambda row: row["frames_per_slice"],
    "Z (µm)": _rounded("z_um", 1),
    "Z start (µm)": _rounded("z_start_um", 1),
    "Z end (µm)": _rounded("z_end_um", 1),
    "Z step (µm)": _rounded("z_step_um", 1),
    "Slices": lambda row: row["slice_count"],
    "Path": lambda row: row["path"],
}


# And what goes with an experiment, from the QC view (`qc.recording_links`)
LINKS = {
    "Conditions": "conditions",
    "Programs": "programs",
    "Odor panel": "panel",
    "Vials made on": "made_on",
    "Pupil videos": "videos",
}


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
SELECT target_type, target_id, key, value, user, called_at, MAX(annotation_id)
FROM targets
JOIN annotations USING (target_type, target_id)
JOIN method_calls USING (method_call_id)
GROUP BY target_type, target_id, key;
"""


def written(
    db, targets: Iterable[tuple[str, int]]
) -> dict[tuple[str, int], dict[str, Written]]:
    """
    What is annotated on each of `targets` (as `("experiment", 12)`), by key. A
    key that was cleared is left out.
    """
    found: dict[tuple[str, int], dict[str, Written]] = {one: {} for one in targets}
    query = WRITTEN_QUERY.format(places=", ".join(["(?, ?)"] * len(found)))
    rows = db.from_query(query, [part for target in found for part in target])

    for row in rows.itertuples():
        if not pd.isna(row.value):
            about = Written(row.value, str(row.user), str(row.called_at))
            found[row.target_type, row.target_id][row.key] = about

    return found


def acquisition_count(db, kind: str, row_id: int) -> None | int:
    """How many acquisitions an experiment has (`None` for a z-stack)."""
    if kind != EXPERIMENT:
        return None

    query = "SELECT COUNT(*) AS count FROM acquisitions WHERE exp_id = ?;"

    return int(db.from_query(query, [int(row_id)])["count"].iloc[0])


TIFFS_QUERY = """
SELECT acq_id, raw_path, exp_number
FROM group_experiments
JOIN experiments USING (exp_id)
JOIN acquisitions USING (exp_id)
WHERE group_id = ?;
"""


def tiffs(db, group_id: int) -> dict[int, str]:
    """
    What people call each acquisition of a group, by its id: the number of its
    TIFF ("TIFF 3"), after the experiment if there are several ("e2 TIFF 3").
    """
    rows = db.from_query(TIFFS_QUERY, [int(group_id)])
    several = rows["exp_number"].nunique() > 1
    found = {}

    for row in rows.itertuples():
        number = acquisition_number(row.raw_path)

        if number is not None:
            name = f"e{row.exp_number} TIFF" if several else "TIFF"
            found[int(row.acq_id)] = f"{name} {number}"

    return found


def where(kind: str, row: Mapping[str, Any]) -> str:
    """How a row of `recordings` is called: by its folder, or its day and mouse."""
    if kind == EXPERIMENT:
        return str(row["path"])

    return f"{str(row['day']).replace('-', '')}/m{int(row['mouse_id'])} z-stack"


def facts(kind: str, row: Mapping[str, Any], acquisitions: None | int = None) -> str:
    """What matters most of a recording, in a line."""
    size = f"{METADATA['Size (µm)'](row)} µm"
    said = [objective(row)]

    if kind == ZSTACK:
        said += [
            f"{int(row['slice_count'])} slices of {row['z_step_um']:g} µm",
            f"z {row['z_start_um']:g} to {row['z_end_um']:g} µm",
            size,
            Path(str(row["path"])).name,
        ]
    else:
        said[0] += f" {row['exp_type']}"

        if row["exp_type"] == "grab":
            minutes = row["frames_per_slice"] / row["frame_rate"] / 60
            said.append(f"{minutes:.1f} min")
        elif acquisitions is not None:
            said.append(f"{acquisitions} acquisitions")

        said.append(size)
        said += [] if pd.isna(row["z_um"]) else [f"z {row['z_um']:g} µm"]
        said += [f"group {int(row['group_id'])}"] if row["group_id"] > 0 else []

    return ", ".join(said)


def linked(links: Mapping[str, Any], day: str) -> dict[str, str]:
    """
    What goes with an experiment of `day` (its `links`, by `LINKS`), in words: with
    the TIFF numbers of each condition and program, and how old the vials were.
    """
    said = {}

    for name in ("Conditions", "Programs"):
        runs = links.get(LINKS[name], {}).items()
        said[name] = ", ".join(f"{one} ({numbers})" for one, numbers in runs)

    said["Odor panel"] = links.get("panel", "")

    if "made_on" in links:
        days = (date.fromisoformat(day) - date.fromisoformat(links["made_on"])).days
        apart = "1 day" if abs(days) == 1 else f"{abs(days)} days"
        apart += " before" if days > 0 else " after"
        said["Odor panel"] += f", made {apart if days else 'the same day'}"

    said["Pupil videos"] = str(links.get("videos", ""))

    return said


def note_places(kind: str) -> dict[tuple[str, str], str]:
    """
    Where the notes on a row of `recordings` are (what each is written on, and
    its key), and what each is about.
    """
    places = {(target, NOTE): NAMES[target] for target in (kind, SESSION, MOUSE)}

    return places | {(GROUP, key): about for key, about in QC_NOTES.items()}


def notes(kind: str, row: Mapping[str, Any]) -> str:
    """The notes on a row of `recordings`, each followed by what it is about."""
    said = []

    for (target, key), about in note_places(kind).items():
        text = annotation(row, target, key)

        if isinstance(text, str):
            said.append(f"{text.strip()} ({about})")

    return ";\n".join(said)


def flagged(row: Mapping[str, Any]) -> bool:
    """Whether a row of `recordings` or its session has a flag."""
    return any(annotation(row, of, FLAG) is True for of in (EXPERIMENT, SESSION))


# What is said of a step with nothing to show for it yet
NOT_YET = {OPEN: "to do", RUNNING: "running", STOPPED: "stopped"}


class Pipeline(NamedTuple):
    """
    How far the pipeline is on an experiment, `exp_id` in the group `group_id`:
    the `status` in the part it is at, and in all `parts` (none before the part
    is reached), the `states` of its steps (`steps.progress`), their last
    `records`, and the decisions `claimed` and not recorded yet, by name.
    """

    exp_id: None | int
    group_id: None | int  # none before its first job
    status: str
    parts: dict[str, str]
    states: dict[str, str]
    records: dict[str, list[dict]]
    claimed: dict[str, dict]


def pipelines(
    summary: dict, claimed: None | dict[tuple[int, str], dict] = None
) -> dict[str, Pipeline]:
    """
    The `Pipeline` of each experiment, by its path, from the QC view `summary`
    (`qc.read_qc_summary`) and the decisions `claimed`
    (`claims.pending_claims`). And that of each group with several, by their
    paths ("a/e1, a/e2").
    """
    added = {
        one["path"]: one for one in summary["recordings"] if one.get("kind") != ZSTACK
    }
    tests = pd.DataFrame(summary["tests"])
    found: dict[str, Pipeline] = {}
    others: dict[str, Pipeline] = {}

    for group_id, jobs in tests.groupby("group_id") if len(tests) else ():
        decided = claims_of(int(group_id), claimed)
        known = step_records(summary, int(group_id), jobs, decided)
        paths = str(jobs["path"].iloc[0])

        for path in paths.split(", "):
            one = _pipeline(added.get(path, {}), int(group_id), known, decided)
            found.setdefault(paths, one)
            others.setdefault(path, one)

    # What an experiment has no job of its own for, its group with others may
    # have. Else the first job is still to come
    for path, one in added.items():
        others.setdefault(path, _pipeline(one, None, {}, {}))

    return found | {path: one for path, one in others.items() if path not in found}


def _pipeline(
    added: Mapping[str, Any],
    group_id: None | int,
    known: Mapping[str, list[dict]],
    decided: dict[str, dict],
) -> Pipeline:
    """
    The pipeline of an experiment, from its row of `qc.my_recordings`, and what
    is `known` of the steps of its group (`qc.step_records`).
    """
    records = {step.name: known.get(step.name, []) for step in STEPS}
    records |= _recorded(added)
    states = progress(records)
    run = records["pick"][0].get("run", "") if records["pick"] else ""
    reached = [RECORDING, MCOR]
    reached += [SEGMENTATION] if states["approve"] == DONE else []
    parts = {
        part: claim_status(part, decided) or status(part, states, run)
        for part in reached
    }
    said = parts[reached[-1]]
    parts = {SEGMENTATION: ""} | parts

    return Pipeline(added.get("id"), group_id, said, parts, states, records, decided)


class Waiting(NamedTuple):
    """
    A `step` that an experiment is at, and its `state`: open for a person,
    stopped, or running, which goes for a decision that the cluster has not
    recorded yet too. What it waits for is `said` when a claim tells.
    """

    step: str
    state: str
    said: str = ""


def waiting(pipeline: Pipeline) -> list[Waiting]:
    """What an experiment waits for, in the order of the steps (`at_steps`)."""
    steps = {step.name: step for step in STEPS}
    found = []

    for name in at_steps(pipeline.states):
        state = pipeline.states[name]
        claim = "again" if state == STOPPED else _claim(steps[name])
        one = pipeline.claimed.get(claim)

        if one is None or state == RUNNING:
            found.append(Waiting(name, state))
        elif one.get("failed"):
            found.append(Waiting(name, state, REFUSED[claim].format(**one)))
        else:
            found.append(Waiting(name, RUNNING, CLAIMED[claim].format(**one)))

    return found


def _claim(step: Step) -> str:
    """The name of the claims of a decision, blank for a job."""
    return (step.claim or step.name) if isinstance(step, Decision) else ""


def _recorded(added: Mapping[str, Any]) -> dict[str, list[dict]]:
    """The records of the first steps, from a row of `qc.my_recordings`."""
    flags = (added.get("sync") or "not known").split(", ")
    states = {"not processed": "waiting", "not known": "waiting", "FAILED": "failed"}
    said = [one for one in flags if one not in ("FAILED", "succeeded")]
    sync = {"state": states.get(flags[0], "done")}
    sync["said"] = ", ".join(said).replace("_", " ").lower()
    by = {"said": added.get("user"), "called_at": added.get("submitted_at")}

    return {"added": [{"state": "done", **by}], "sync": [sync]}


def step_note(step: Step, pipeline: Pipeline) -> tuple[str, bool]:
    """
    What is known of a step on an experiment (what came out of it, who did it and
    when, or that it is waiting), and whether it is out of date: done, and then a
    step before it done again.
    """
    name, state, records = step.name, pipeline.states[step.name], pipeline.records
    claim = _claim(step)
    claimed = pipeline.claimed.get(claim)

    if claimed is not None and (said := claim_text(claim, claimed)):
        return said, False

    last = records[name][0] if records[name] else {}
    before = step.after if step.newer_than is None else step.newer_than
    old = state != DONE and all(records[one] for one in before)

    if last.get("state") not in FINISHED_STATES or not (state == DONE or old):
        return last.get("said") or NOT_YET.get(state, ""), False

    said = [last["said"]] if last.get("said") else []
    said += [str(last["run"])] if last.get("run") else []
    said += [f"{last['count']} ROIs"] if "count" in last else []
    said += [f"{len(last['excluded'])} excluded"] if last.get("excluded") else []
    said += [str(last["user"])] if claim and "user" in last else []
    said += [show_day(last["called_at"])] if last.get("called_at") else []

    return ", ".join(said), old
