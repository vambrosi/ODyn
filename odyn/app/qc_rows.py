"""
The list of the QC page, and what is known of each experiment on it: from the QC
view (`odyn.qc`), the decisions not recorded yet, and what is on this computer,
the copies of its test files (`cache`) and the drafts of its checks.

- `my_experiments` has a row for each group, with its motion correction: what
its window opens on, and its files;
- `segmentation_rows` has one for those approved, with their ROIs and traces;
- `my_queue` has the drafts that the cluster has not added yet
(`submissions.queued`);
- `to_do` says what is waiting, and under which heading of the list.

Nothing in here reads the share but `my_queue`. The page calls all of it off the
main thread.
"""

from __future__ import annotations

import re

from collections import defaultdict
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from ..browse import EXPERIMENT, Pipeline, Waiting, waiting
from ..cluster import ENDED, FINAL_STEP, SWEEP_STEP
from ..drafts.draft import Draft
from ..drafts.submissions import queued
from ..qc import (
    EXPERIMENT_FOLDERS,
    TEST_COLUMNS,
    TEST_HIDDEN,
    TEST_NUMBERS,
    Listing,
    remote_size,
)
from ..segmentation import group_files
from ..steps import (
    CLOSED,
    DONE,
    FINISHED_STATES,
    MCOR,
    OPEN,
    RECORDING,
    RUNNING,
    SAYS,
    SEGMENTATION,
    STEPS,
    STOPPED,
    STOPPED_STATES,
    TITLES,
    why_closed,
)
from ..utils import get_user
from . import cache
from .curation_window import DRAFT_VERSION, draft_name
from .mcor_window import RAW_STEP, Run

QUEUE_COLUMNS = [
    "path",
    "kind",
    "id",
    "user",
    "session",
    "day",
    "mouse_id",
    "name",
    "state",
    "progress",
    "submitted_at",
]
EXPERIMENT_COLUMNS = [
    "path",
    "group_id",
    "status",
    "local copy",
    "bytes",
    "missing",
    "folder",
    "folders",
    "runs",
    "finished",
    "checked",
    "excluded",
    "stopped",
    "correcting",
    "closed",
    "at",
    "since",
]
SEGMENTATION_COLUMNS = [
    "path",
    "group_id",
    "draft here",
    "curatable",
    "traced",
    "checkable",
    "since",
]

# The claim of each step of the motion correction window (`RAW_STEP`,
# `TESTS_STEP`, `FINAL_STEP`), which names its draft
DRAFT_STEPS = ("raw", "pick", "approve")

# An experiment some of whose files are downloaded (see `cache.compare`)
PARTLY = "partly"
TO_DOWNLOAD = (cache.NOT_HERE, PARTLY, cache.NEWER)

# The headings of the list, in order. Besides the steps, there are the fields
# to fill in, what the cluster is at, and what has nothing left to do
FILL_IN, ON_CLUSTER, FINISHED = "fill in", "cluster", "finished"
HEADINGS = {
    FILL_IN: "Fill in",
    **TITLES,
    "added": "Not added",
    ON_CLUSTER: "On the cluster",
    FINISHED: "Done",
}

# The folders of a recording: its day, its mouse, and its own for an experiment
FOLDERS = re.compile(r"(\d{4})(\d\d)(\d\d)/m(\d+)/(e\d+)?")

# What the list says of a step that waits for a person, and of one that stopped
WAITS = {
    "raw": "raw video, {tests}",
    "pick": "{tests} to compare",
    "approve": "with {run}",
    "rois": "Cellpose candidates",
    "checked": "{count} ROIs",
}
STOPS = {
    "sync": "failed{said}",
    "sweep": "every test stopped",
    "final": "stopped, with {run}",
}


def my_queue(main_folder: Path, project: None | str) -> pd.DataFrame:
    """
    The sessions submitted that the cluster has not added yet, oldest first: the
    `state` ("waiting" or "failed"), the `progress` of the copy (or why it
    failed), when each was submitted and by which `user`. `path` is the queued
    file. The rest is as in `browse.recordings`, with its parts for a `name`.
    """
    rows = []

    for path, state in queued(main_folder, project):
        try:
            draft = Draft.load(path)
        except (OSError, ValueError):
            continue

        rows.append(
            {
                "path": str(path),
                "kind": EXPERIMENT,
                "id": str(path),
                "user": draft.data.get("submitted_by", ""),
                "session": draft.where,
                "day": draft.date,
                "mouse_id": draft.mouse_id,
                "name": ", ".join(str(part["name"]) for part in draft.parts),
                "state": state.state,
                "progress": state.message or "not looked at yet",
                "submitted_at": draft.data.get("submitted_at", ""),
            }
        )

    return pd.DataFrame(rows, columns=QUEUE_COLUMNS)


def qc_view(
    summary: dict,
    pipelines: Mapping[str, Pipeline],
    main_folder: Path,
    user: None | str,
    base: None | Path = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The rows of the QC view `summary` (`odyn.qc.qc_summary`), with its
    `pipelines` (`browse.pipelines`): `my_experiments`, their files checked
    against the lists in the view and the copies in `base`, and
    `segmentation_rows`, with the drafts of `user`. Reads only the disk of this
    computer.
    """
    main = Path(main_folder)
    listing = Listing(
        seen={
            str(main / folder): {name: tuple(stat) for name, stat in files.items()}
            for folder, files in summary["files"].items()
        },
        scan=False,
    )
    tests = pd.DataFrame(summary["tests"], columns=[*TEST_COLUMNS, *TEST_HIDDEN])

    for column in ("folder", "experiment_folder"):
        tests[column] = [str(main / folder) for folder in tests[column]]

    for column in TEST_NUMBERS:
        tests[column] = pd.to_numeric(tests[column], errors="coerce")

    experiments = my_experiments(tests, pipelines, main, base, listing)

    return experiments, segmentation_rows(experiments, pipelines, main, user, base)


def my_experiments(
    tests: pd.DataFrame,
    pipelines: Mapping[str, Pipeline],
    main_folder: Path,
    base: None | Path = None,
    listing: None | Listing = None,
) -> pd.DataFrame:
    """
    One row per group of `tests` (from `my_tests`, with the same `listing` to
    look at each folder once), in its order, with its `status` in the motion
    correction (`pipelines`) and
    - `folder`, where its tests are; `folders`, those with files to download
    (its own, `raw/`, `full/` and each finished run's); `bytes`, their size;
    `local copy`, whether they are here ("no", "yes", "partly" or "newer on
    server"); `missing`, what a download would copy
    - `runs`, how many tests it has, and `finished`, those that did (as `Run`s,
    with folders on the share), the rigid run first; `stopped`, its jobs to run
    again
    - `checked`, whether its raw check is done, and `excluded`, the
    acquisitions it excluded
    - `closed`, why each step of its window is not open (`None` for one
    open), and `at`, the step it opens on: the first open one not done, else
    the last open one
    - `since`, for each step of its window, the recorded claims a draft of it
    follows, by call id (see `cache.write_draft`)
    """
    listing = listing or Listing()
    rows = []

    for group_id, rows_of in tests.groupby("group_id", sort=False):
        jobs = rows_of.to_dict("records")
        pipeline = pipelines[jobs[0]["path"]]
        states, records = pipeline.states, pipeline.records
        check, pick, approval = (
            records[name][0] if records[name] else {} for name in DRAFT_STEPS
        )
        recorded = [one.get("call_id") for one in (check, pick, approval)]
        closed = [why_closed(name, states) for name in DRAFT_STEPS]
        opened = [step for step, why in enumerate(closed) if why is None]
        to_do = [step for step in opened if states[DRAFT_STEPS[step]] != DONE]
        top = Path(jobs[0]["experiment_folder"])
        runs = [job for job in jobs if job["step"] == SWEEP_STEP]
        finals = [job["state"] for job in jobs if job["step"] == FINAL_STEP]
        finished = [
            Run(
                name=str(run["run"]),
                folder=Path(run["folder"]),
                **{key: _value(run[key]) for key in TEST_NUMBERS},
            )
            for run in runs
            if run["state"] == "finished"
        ]
        candidates = [top, *(top / name for name in EXPERIMENT_FOLDERS)]
        candidates += [run.folder for run in finished]
        folders = [folder for folder in candidates if listing.files(folder)]
        compared = [
            cache.compare(main_folder, folder, base, listing) for folder in folders
        ]
        here = {state for state, _ in compared}

        if not here:
            local = ""
        elif cache.NEWER in here:
            local = cache.NEWER
        elif len(here) > 1:
            local = PARTLY
        else:
            local = here.pop()

        rows.append(
            {
                "path": jobs[0]["path"],
                "group_id": int(group_id),
                "status": pipeline.parts[MCOR],
                "local copy": local,
                "bytes": sum(remote_size(folder, listing) for folder in folders),
                "missing": sum(missing for _, missing in compared),
                "folder": str(top),
                "folders": [str(folder) for folder in folders],
                "runs": len(runs),
                "finished": finished,
                "checked": bool(check),
                "excluded": list(check.get("excluded") or []),
                "stopped": [
                    (str(job["job"]), str(job["run"]))
                    for job in jobs
                    if job["state"] in STOPPED_STATES
                ],
                # A final correction not over: picking again waits for it
                "correcting": any(state not in ENDED for state in finals),
                "closed": closed,
                "at": (to_do or opened[-1:] or [RAW_STEP])[0],
                "since": [[recorded[step], recorded[2]] for step in (0, 1, 1)],
            }
        )

    return pd.DataFrame(rows, columns=EXPERIMENT_COLUMNS)


def segmentation_rows(
    experiments: pd.DataFrame,
    pipelines: Mapping[str, Pipeline],
    main_folder: Path,
    user: None | str,
    base: None | Path = None,
) -> pd.DataFrame:
    """
    One row per group of `experiments` (from `my_experiments`) whose motion
    correction was approved, with its segmentation:
    - `draft here`, whether this computer has a draft of `user` (beside where
    `base` keeps copies; one made before ROIs recorded since is deleted, see
    `cache.read_draft`)
    - `curatable`, whether its window opens; `traced`, whether on its traces;
    `checkable`, whether they can be marked as checked, none claimed yet
    - `since`, the recorded ROIs a draft follows (`None` while not known: the
    latest are being recorded, or failed)
    """
    rows = []

    for path, group_id in zip(experiments["path"], experiments["group_id"]):
        pipeline = pipelines[path]
        states, records = pipeline.states, pipeline.records

        if not records["approve"]:
            continue

        claimed = pipeline.claimed.items()
        sent = {name for name, one in claimed if not one.get("failed")}
        curatable = states["candidates"] == DONE
        _, candidates = group_files(main_folder, path.split(", ")[0], group_id)
        here = cache.local_folder(main_folder, candidates.parent, base)
        who = user or get_user()

        [recorded] = records["rois"] or [{"state": DONE, "call_id": None}]
        since = [recorded["call_id"]] if recorded["state"] == DONE else None

        # Read with the ROIs recorded, which delete a draft made before them
        draft = cache.draft_path(main_folder, group_id, "rois", who, base)
        kept = cache.read_draft(draft, DRAFT_VERSION, since) is not None

        rows.append(
            {
                "path": path,
                "group_id": group_id,
                "draft here": kept or (here / draft_name(group_id, who)).is_file(),
                "curatable": curatable,
                "traced": curatable and states["traces"] == DONE,
                "checkable": states["checked"] == OPEN
                and not sent & {"rois", "traces"},
                "since": since,
            }
        )

    return pd.DataFrame(rows, columns=SEGMENTATION_COLUMNS)


def submitted(row: Mapping[str, Any]) -> Pipeline:
    """The pipeline of a session submitted (a row of `my_queue`)."""
    states = dict.fromkeys(TITLES, CLOSED)
    states["added"] = STOPPED if row["state"] == "failed" else RUNNING
    records: dict[str, list[dict]] = {name: [] for name in TITLES}
    said, since = row["progress"], row["submitted_at"]
    records["added"] = [{"state": row["state"], "said": said, "called_at": since}]
    parts = {RECORDING: row["state"], MCOR: "", SEGMENTATION: ""}

    return Pipeline(None, None, row["state"], parts, states, records, {})


class ToDo(NamedTuple):
    """
    A row of the list: the `step` that the recording, the group or the session
    submitted in `path` is at, and which heading puts it `under` (`HEADINGS`).
    Then `what` is waiting, `since` when, and whether its `files` are here.
    `known` is what is known of it before the database is read, by the names of
    `browse.recordings`.
    """

    path: str
    step: str
    under: str
    what: str
    since: None | date
    files: str
    known: Mapping[str, Any]


def to_do(
    summary: dict,
    pipelines: Mapping[str, Pipeline],
    experiments: pd.DataFrame,
    segmentation: pd.DataFrame,
    queue: pd.DataFrame,
) -> list[ToDo]:
    """
    What is on the list, by its headings: what waits for a person, step by step,
    then what the cluster is at, and what has nothing left to do. Under each,
    the newest is first. An experiment can be there more than once, as it can be
    at several steps.
    """
    found = _to_fill_in(summary)
    queued, seen = {row["path"]: row for row in queue.to_dict("records")}, set()

    for path, pipeline in pipelines.items():
        group_id, records = pipeline.group_id, pipeline.records

        if group_id in seen:  # an experiment that has a job only with others
            continue

        seen.add(path if group_id is None else group_id)
        row = {} if group_id is None else experiments.loc[group_id]
        kept = group_id in segmentation.index
        kept = kept and segmentation.loc[group_id, "draft here"]
        copy = row["local copy"] if len(row) else ""
        files = copy if copy in ("", cache.HERE) else files_here(row)
        here = files and copy != cache.NOT_HERE
        exp_id, at = pipeline.exp_id, waiting(pipeline)
        known = queued.get(path) or _known(path, EXPERIMENT, exp_id, group_id)

        for one in at:
            under = ON_CLUSTER if one.state == RUNNING else one.step
            what = one.said or _what(one, pipeline, row, kept)
            since = _day(_since(one.step, records) or _called(one.step, records))
            has = files if here or one.step in DRAFT_STEPS else ""
            found.append(ToDo(path, one.step, under, what, since, has, known))

        if not at:
            since, has = _day(_called(STEPS[-1].name, records)), files if here else ""
            found.append(ToDo(path, FINISHED, FINISHED, "", since, has, known))

    order = list(HEADINGS)
    found.sort(key=lambda one: str(one.known.get("day")), reverse=True)

    return sorted(found, key=lambda one: order.index(one.under))


def _to_fill_in(summary: dict) -> list[ToDo]:
    """The recordings with required fields still empty."""
    found, empty = [], defaultdict(list)

    for one in summary["missing"]:
        empty[one["target_type"], one["target_id"]].append(one["label"])

    for one in summary["recordings"]:
        path, key = one["path"], (one["kind"], one["id"])

        if key in empty:
            what, since = ", ".join(empty[key]), _day(str(one["submitted_at"]))
            known = _known(path, *key)
            found.append(ToDo(path, FILL_IN, FILL_IN, what, since, "", known))

    return found


def _known(path: str, kind: str, row_id: Any, group_id: Any = None) -> dict[str, Any]:
    """What the `path` of a recording says, named as in `browse.recordings`."""
    found = FOLDERS.match(path)

    if found is None:
        return {}

    year, month, day, mouse_id, name = found.groups()

    return {
        "path": path,
        "kind": kind,
        "id": row_id,
        "group_id": group_id,
        "mouse_id": int(mouse_id),
        "day": f"{year}-{month}-{day}",
        "name": name or "z-stack",
    }


def _what(one: Waiting, pipeline: Pipeline, row: Mapping, kept: bool) -> str:
    """
    What is waiting at a step, in words, from its row of `my_experiments`, and
    whether a draft of its ROIs is `kept` here.
    """
    last = {name: found[0] if found else {} for name, found in pipeline.records.items()}
    said, run = last[one.step].get("said"), last["pick"].get("run", "")
    rois = last["rois"]

    if one.step == "added":
        return said

    if one.state == STOPPED:
        said = f": {said}" if said else ""

        return STOPS.get(one.step, "stopped").format(run=run, said=said)

    finished, runs = (len(row["finished"]), row["runs"]) if len(row) else (0, 0)

    if one.state == RUNNING:
        doing = SAYS[one.step, RUNNING].format(run=run)
        some = one.step == "sweep" and runs

        return f"{doing}, {finished} of {runs} finished" if some else doing

    if one.step == "rois" and kept:
        return "your draft"

    if one.step == "rois" and rois.get("state") in FINISHED_STATES:
        return f"{rois.get('count')} ROIs out of date"

    tests = {0: "no test", 1: "1 test"}.get(finished, f"{finished} tests")
    tests = f"{finished} of {runs} tests" if 0 < finished < runs else tests

    return WAITS[one.step].format(tests=tests, run=run, count=rois.get("count"))


def _called(name: str, records: Mapping[str, list[dict]]) -> str:
    """When a step was last done, blank if nothing says."""
    return str((records[name] or [{}])[0].get("called_at") or "")


def _since(name: str, records: Mapping[str, list[dict]]) -> str:
    """When the last step before one was done, or before it if not said."""
    before = next(step.after for step in STEPS if step.name == name)
    called = max((_called(one, records) for one in before), default="")

    return called or max((_since(one, records) for one in before), default="")


def _day(time: str) -> None | date:
    try:
        return date.fromisoformat(time[:10])
    except ValueError:  # not said
        return None


def files_here(row: pd.Series) -> str:
    """Whether the files of an experiment are on this computer, in words."""
    total, missing = (cache.human_size(row[name]) for name in ("bytes", "missing"))

    return {
        "": "",
        cache.NOT_HERE: f"no, {total}",
        cache.HERE: f"yes, {total}",
        PARTLY: f"partly, {missing} missing",
        cache.NEWER: f"newer on server, {missing}",
    }[row["local copy"]]


def _value(value):
    """A number of a table row, `None` when missing (NaN)."""
    return None if value is None or pd.isna(value) else value


def saved_folder(main_folder: Path, paths: str) -> Path:
    """
    Where an experiment's corrected files and reference are saved: the first
    experiment's `processed/mcor/` (`paths`, as the QC page lists them).
    """
    first = str(paths).split(", ")[0]

    return Path(main_folder) / first / "processed" / "mcor"


def left_out(row: pd.Series) -> list[int]:
    """
    The acquisitions the tests leave out: those the raw check excluded, once
    recorded or claimed.
    """
    return list(row["excluded"]) if row["checked"] else []


def window_status(row: pd.Series) -> str:
    """
    The experiment status for its window, with how many acquisitions the
    raw check excluded.
    """
    count = len(row["excluded"]) if row["checked"] else 0

    return row["status"] + (f"; raw check: {count} excluded" if count else "")
