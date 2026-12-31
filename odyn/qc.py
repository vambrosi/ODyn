"""
What the QC page shows, built where the share is quick to list (the cluster):
the recordings each user submitted, the required annotations still empty,
and the motion correction jobs of each experiment (its Prepare, the runs of
its sweeps and its final correction, from the job records in `mcor/` of the
cluster folder) with their state, numbers and files, and the QC decisions
recorded. `qc_summary` puts all of it, for every user, in one view file
(`qc.json`, see `write_qc_summary`), so the page reads a few KB instead of
listing hundreds of folders. The page then works out what is waiting, and checks
its downloads against the file lists in it (`Listing(seen, scan=False)`).

**USAGE**
```python
write_qc_summary(db)                                   # the tick, a job end
summary = read_qc_summary(main_folder, "main-sync")    # the app
```

No Qt in here: the cluster builds it.
"""

from __future__ import annotations

import os

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from .cluster import (
    FINAL_STEP,
    PREPARE_STEP,
    STEPS,
    SWEEP_STEP,
    ClusterConfig,
    cluster_folder,
    crashed,
    heartbeat,
    last_runs,
    latest_approvals,
    latest_picks,
    pending_requests,
    segmentation_states,
    step_jobs,
)
from .database import SyncFlag
from .groups import (
    FULL_FOLDER,
    RAW_PREVIEW_FOLDER,
    mcor_test_folder,
    raw_check_standing,
)
from .locking import file_lock
from .mcor_sweep import run_numbers
from .shared import read_json, write_json
from .steps import STOPPED_STATES
from .utils import acquisition_number, jsonable, number_spans

QC_FILE = "qc.json"

# Bumped when the view file changes shape: an app that finds another version
# builds the view itself instead of misreading it
QC_VERSION = 5

# The calls that add recordings, the kind each adds, and the output key listing
# the ids it added
INGEST_METHODS = {
    "add_experiment": ("experiment", "exp_ids"),
    "add_zstacks": ("zstack", "zstack_ids"),
}

# Where each kind's folder (an experiment) or file (the others) is
PATH_COLUMN = {"experiment": "exp_path", "zstack": "raw_path"}
COLUMNS = ["submitted_at", "kind", "path", "objective", "sync"]

# The missing annotations (`my_missing`)
MISSING_COLUMNS = ["waiting_since", "target_type", "target_id", "key", "label", "user"]
TEST_COLUMNS = [
    "submitted_at",
    "path",
    "run",
    "state",
    "local",
    "corr_with_ref",
    "flow_px",
    "flow_worst_px",
    "jitter_px",
    "at_limit",
    "finished_at",
]

TEST_HIDDEN = [
    "folder",
    "bytes",
    "group_id",
    "experiment_folder",
    "pick_call_id",
    "flow_worst_acq",
    "job",
    "step",
    "user",
]
# The numbers shown for a test, from `mcor_sweep.run_numbers`: medians over
# the acquisitions, the whole test numbers, and the worst flow (the largest
# 90th percentile among the acquisitions, and which one)
TEST_NUMBERS = {
    "corr_with_ref": "test_corr_with_ref_median",
    "flow_px": "test_flow_median_px_median",
    "flow_worst_px": "test_flow_p90_px_max",
    "flow_worst_acq": "flow_p90_worst_acq_id",
    "jitter_px": "patch_jitter_median_px",
    "at_limit": "frames_at_limit",
}

# A job's state in words for the page ("unknown": no `squeue` here, so the
# job is either still in the cluster's queue or ended without finishing)
TEST_STATES = {"pending": "waiting", "unknown": "not finished"}

# The folders of an experiment's tests downloaded with it, beside the runs'
EXPERIMENT_FOLDERS = (RAW_PREVIEW_FOLDER, FULL_FOLDER)

# The files of a test folder worth having here (as `Path.match` patterns)
SMALL_FILES = (
    "*.avi",
    "*.mp4",
    "shifts.png",
    "reference.tif",
    "flow_average.tif",
    "flow_worst.tif",
    "summary.csv",
    "metrics.json",
    "shifts_summary.npz",
    "*.frames.csv",
)


@dataclass
class Listing:
    """
    One look at each test folder, kept for a while (one build of the QC view):
    on a network share, every question about a file is a round trip, so each
    folder is listed once, with its files' sizes and times, and every later
    question is answered from that. On Windows the listing brings the sizes
    and times along; elsewhere it costs one more call per file, once.

    With `scan=False` it only answers from `seen` (the lists `qc.json` holds),
    a folder not there having no files: the app never lists the share.

    Not for a download: what it copies is looked at then (`cache.pending`).
    """

    seen: dict[str, dict[str, tuple[int, float]]] = field(default_factory=dict)
    scan: bool = True

    def files(self, folder: str | Path) -> dict[str, tuple[int, float]]:
        """Test `folder`'s small files: `{name: (size, modified)}`."""
        key = str(folder)

        if key not in self.seen:
            if not self.scan:
                return {}

            self.seen[key] = _scan(folder)

        return self.seen[key]


def _scan(folder: str | Path) -> dict[str, tuple[int, float]]:
    """A folder's small files, `{name: (size, modified)}`, in one listing."""
    found = {}

    try:
        entries = list(os.scandir(folder))
    except OSError:  # not there (yet)
        return found

    for entry in entries:
        name = entry.name

        if name.startswith(".") or not any(
            Path(name).match(pattern) for pattern in SMALL_FILES
        ):
            continue

        try:
            if entry.is_file():
                info = entry.stat()
                found[name] = (info.st_size, info.st_mtime)
        except OSError:  # gone since the listing
            continue

    return found


def remote_size(folder: str | Path, listing: None | Listing = None) -> int:
    """How many bytes downloading test `folder` copies (all of it)."""
    return sum(size for size, _ in (listing or Listing()).files(folder).values())


def my_recordings(db, user: None | str, everyone: bool = False) -> pd.DataFrame:
    """
    One row per experiment or z-stack `user` submitted (`everyone`: anyone),
    newest first, with its sync flags once its sync file was processed.
    Indexed by `(kind, id)`, as annotations name their target.
    """
    calls = db.calls

    if calls.empty:
        return pd.DataFrame(columns=[*COLUMNS, "user"])

    method = calls["method_name"].map(lambda m: str(m).rsplit(".", 1)[-1])
    mine = calls[
        method.isin(list(INGEST_METHODS)) & (everyone or (calls["user"] == user))
    ]
    added: dict[tuple[str, int], pd.Timestamp] = {}

    for call_id, call in mine.iterrows():
        kind, key = INGEST_METHODS[method[call_id]]
        output = call["call_output"]
        ids = output.get(key, []) if isinstance(output, dict) else []

        for row_id in ids:
            if isinstance(row_id, int) and (kind, row_id) not in added:
                added[(kind, row_id)] = (call["called_at"], call["user"])

    tables = {"experiment": db.experiments, "zstack": db.zstacks}
    flags = _exp_sync_flags(db)
    rows = []

    for (kind, row_id), (submitted, by) in added.items():
        table = tables[kind]

        if row_id not in table.index:
            continue

        processed = flags.get((kind, row_id))
        rows.append(
            {
                "kind": kind,
                "id": row_id,
                "path": table.loc[row_id, PATH_COLUMN[kind]],
                "objective": table.loc[row_id, "objective"],
                "submitted_at": submitted,
                "sync": processed or ("" if kind == "zstack" else "not processed"),
                "user": by,
            }
        )

    frame = pd.DataFrame(rows, columns=["id", *COLUMNS, "user"])
    frame = frame.set_index(["kind", "id"], drop=False).drop(columns="id")

    # Newest first: the rows are in the order of the calls (and of the ids
    # within one), so reversed they break ties of `submitted_at` the same way
    return frame.iloc[::-1].sort_values("submitted_at", ascending=False, kind="stable")


def _exp_sync_flags(db) -> dict[tuple[str, int], str]:
    """Each experiment's latest `process_sync`, decoded or refused."""
    calls = db.calls  # cached, unlike `latest_calls`, which reads every column
    calls = calls[calls["method_name"].str.endswith("process_sync")]
    flags: dict[tuple[str, int], str] = {}

    for _, call in calls.sort_index(ascending=False).iterrows():  # newest first
        exp_id = (call["parameters_used"] or {}).get("exp_id")

        if exp_id is not None and ("experiment", int(exp_id)) not in flags:
            flags[("experiment", int(exp_id))] = sync_flags(int(call["call_flag"]))

    return flags


def sync_flags(call_flag: int) -> str:
    """The names of the bits set on a `process_sync` call, or `succeeded`."""
    names = [flag.name for flag in SyncFlag if call_flag & int(flag) and flag.name]

    if call_flag & 1:
        names.insert(0, "FAILED")

    return ", ".join(names) or "succeeded"


def my_tests(
    db,
    user: None | str,
    mine: pd.DataFrame,
    everyone: bool = False,
    listing: None | Listing = None,
) -> pd.DataFrame:
    """
    The motion correction jobs of `user`'s experiments (`everyone`: of every
    user's), each with its `user`: who added the experiment (not who ran a job
    of it since), the newest submitted first (as in `mine`, from
    `my_recordings`): its last Prepare, the last job of each run of its
    sweeps (the rigid run first, see `last_runs`) and its last final
    correction (its report in `full/`), with the job's state and, once a
    report is there, a few of its numbers. `step` says which, `job` what
    `Group.run_again` calls it.
    `folder` is where the report is, `bytes` what downloading it copies,
    `experiment_folder` where the experiment's tests are; `local` is left
    for the app (`cache.compare`). `listing` keeps what was seen of each folder
    (see `Listing`).
    """
    listing = listing or Listing()
    # Whose an experiment's tests are: whoever added it (`mine`), never who
    # ran a job since (a pick made for someone else is recorded as its
    # maker's, the experiment stays its owner's)
    owners = {
        int(row_id): who
        for (kind, row_id), who in mine["user"].items()
        if kind == "experiment"
    }
    prepares, sweeps, finals = (
        step_jobs(db.main_folder, db.project, step)
        for step in (PREPARE_STEP, SWEEP_STEP, FINAL_STEP)
    )
    jobs = [
        job
        for group_id in sorted(set(prepares) | set(sweeps) | set(finals))
        for job in [
            *prepares.get(group_id, [])[-1:],
            *last_runs(sweeps.get(group_id, [])),
            *finals.get(group_id, [])[-1:],
        ]
    ]
    submitted = {
        int(row_id): when
        for (kind, row_id), when in mine["submitted_at"].items()
        if kind == "experiment"
    }
    links = db.group_experiments
    paths = db.experiments["exp_path"]
    rows = []
    acquisitions = None  # every group's, read once
    tops: dict[int, Path] = {}  # each group's test folder

    for job in jobs:
        group_id = int(job["group_id"])

        if group_id not in links.index:
            continue

        exp_ids = links.loc[[group_id], "exp_id"].astype(int)
        owner = next((owners[i] for i in exp_ids if i in owners), None)

        if owner is None and not everyone:  # not this user's experiment
            continue

        if group_id not in tops:
            acquisitions = acquisitions if acquisitions is not None else db.acquisitions
            tops[group_id] = mcor_test_folder(db, group_id, acquisitions)

        top = tops[group_id]
        step, run = job["step"], job.get("run")

        if step == PREPARE_STEP:  # no report: the test folder, no numbers
            folder, run = top, PREPARE_STEP
        elif step == FINAL_STEP:
            folder, run = top / FULL_FOLDER, f"{run} (all)"
        else:
            folder = top / run

        times = [submitted[i] for i in exp_ids if i in submitted]
        row = {
            "submitted_at": max(times) if times else None,
            "path": ", ".join(str(paths.get(i, i)) for i in exp_ids),
            "run": run,
            "state": TEST_STATES.get(job["state"], job["state"]),
            "local": "",
            **dict.fromkeys(TEST_NUMBERS),
            "finished_at": "",
            "folder": str(folder),
            "bytes": 0,
            "group_id": group_id,
            "experiment_folder": str(top),
            "pick_call_id": job.get("pick_call_id"),
            "job": job["run"] if step == SWEEP_STEP else step,
            "step": step,
            "user": owner or job["user"],  # (added before calls were recorded)
        }

        finished = job["state"] == "finished" and step != PREPARE_STEP
        files = listing.files(folder) if finished else {}

        if "metrics.json" in files:
            row |= test_numbers(_run_numbers(folder, files))
            written = files["metrics.json"][1]
            row["finished_at"] = datetime.fromtimestamp(written).strftime(
                "%Y-%m-%d %H:%M"
            )
            row["bytes"] = remote_size(folder, listing)

        rows.append(row)

    # By experiment, newest first, keeping the jobs' order within one (stable)
    rows.sort(key=lambda row: str(row["submitted_at"] or ""), reverse=True)

    return pd.DataFrame(rows, columns=[*TEST_COLUMNS, *TEST_HIDDEN])


def test_numbers(numbers: dict) -> dict:
    """The numbers of a test shown (`TEST_NUMBERS`), from `run_numbers`."""
    return {key: numbers.get(name) for key, name in TEST_NUMBERS.items()}


# A run's numbers, by folder and its files' sizes and times: read once
_NUMBERS: dict[tuple, dict] = {}


def _run_numbers(folder: Path, files: dict[str, tuple[int, float]]) -> dict:
    """`run_numbers` of `folder`, read again only when its files changed."""
    key = (
        str(folder),
        files.get("metrics.json"),
        files.get("summary.csv"),
    )

    if key not in _NUMBERS:
        try:
            _NUMBERS[key] = run_numbers(folder)
        except (OSError, ValueError):
            return {}

    return _NUMBERS[key]


def latest_raw_checks(db) -> dict[int, dict]:
    """
    The raw check of each group that stands (`groups.raw_check_standing`):
    its `call_id`, `user`, `called_at` and the acquisitions `excluded`.
    """
    calls = db.calls
    methods = ["Group.prepare_mcor", "Group.check_raw"]
    calls = calls[calls["method_name"].isin(methods)]
    found = {
        int(group_id): raw_check_standing(rows)
        for group_id, rows in calls.groupby("group_id")
    }

    return {group_id: check for group_id, check in found.items() if check is not None}


def my_missing(db, mine: pd.DataFrame) -> pd.DataFrame:
    """
    The required annotations still empty on `mine`'s recordings, in the order
    of `mine` (newest first), each with `waiting_since`: when its recording
    was submitted, and `user`: who submitted it.
    """
    missing = db.missing_annotations()

    if missing.empty or mine.empty:
        return missing.iloc[0:0].assign(waiting_since=None, user=None)[
            ["waiting_since", *missing.columns, "user"]
        ]

    rank = {target: position for position, target in enumerate(mine.index)}
    order = [
        rank.get((kind, int(row_id)))
        for kind, row_id in zip(missing["target_type"], missing["target_id"])
    ]
    missing = missing.assign(_rank=order).dropna(subset="_rank")
    missing = missing.sort_values("_rank", kind="stable").drop(columns="_rank")
    since = [
        mine["submitted_at"].get((kind, int(row_id)))
        for kind, row_id in zip(missing["target_type"], missing["target_id"])
    ]

    whose = [
        mine["user"].get((kind, int(row_id))) if "user" in mine else None
        for kind, row_id in zip(missing["target_type"], missing["target_id"])
    ]

    return missing.reset_index(drop=True).assign(waiting_since=since, user=whose)[
        ["waiting_since", *missing.columns, "user"]
    ]


# --------------------------------------------------------------------------- #
# The view file
# --------------------------------------------------------------------------- #


# The acquisitions in the order they were taken, each with the condition it was
# annotated with and the olfactometer program it came with
ACQUISITIONS_QUERY = """
SELECT a.exp_id, a.raw_path, t.program_id, p.program_name, (
       SELECT value FROM annotations
        WHERE target_type = 'acquisition' AND target_id = a.acq_id
          AND key = 'condition'
        ORDER BY annotation_id DESC LIMIT 1
       ) AS condition
  FROM acquisitions AS a
  LEFT JOIN trials AS t USING (acq_id)
  LEFT JOIN programs AS p USING (program_id)
 ORDER BY a.exp_id, a.acq_start;
"""

# The odor panel of each experiment, and when the oldest of its vials was made
PANELS_QUERY = """
SELECT exp_id, GROUP_CONCAT(DISTINCT panel_name) AS panel, MIN(made_on) AS made_on
  FROM experiment_vials
  JOIN vials USING (vial_id)
  JOIN panels USING (panel_id)
 GROUP BY exp_id;
"""

VIDEOS_QUERY = """
SELECT exp_id, COUNT(*) AS videos FROM streams
 WHERE stream_type = 'pupil_video' GROUP BY exp_id;
"""


def recording_links(db) -> dict[int, dict]:
    """
    What goes with each experiment, by its id: the TIFF numbers of each of its
    `conditions` and olfactometer `programs` (`{"baseline": "1-80"}`), its odor
    `panel` and when the vials were `made_on`, and how many pupil `videos` it
    has. What it has not is left out.
    """
    found: dict[int, dict] = {}
    acquisitions = db.from_query(ACQUISITIONS_QUERY)
    acquisitions["number"] = acquisitions["raw_path"].map(acquisition_number)

    for exp_id, taken in acquisitions.dropna(subset="number").groupby("exp_id"):
        links = {
            "conditions": _numbers(taken, "condition", "condition"),
            "programs": _numbers(taken, "program_id", "program_name"),
        }
        found[int(exp_id)] = {name: of for name, of in links.items() if of}

    for query in (PANELS_QUERY, VIDEOS_QUERY):
        for exp_id, row in db.from_query(query).set_index("exp_id").iterrows():
            found.setdefault(int(exp_id), {}).update(row.dropna())

    return found


def _numbers(taken: pd.DataFrame, by: str, name: str) -> dict[str, str]:
    """The TIFF numbers of `taken`, `by` a column, under the `name` of each."""
    said: dict[str, list[str]] = {}

    for _, some in taken.groupby(by, sort=False):
        numbers = sorted(some["number"].astype(int))
        said.setdefault(str(some[name].iloc[0]), []).append(number_spans(numbers))

    return {one: ", ".join(spans) for one, spans in said.items()}


def qc_summary(db) -> dict:
    """
    Everything the QC page shows, for every user, as JSON: the recordings and
    the missing annotations (each row with its `user`), the test rows (see
    `my_tests`), each group's latest pick, raw check and approval, how far
    its segmentation is (`segmentation_states`), the users' names, what the
    cluster did last, and the file list of every folder a download takes
    (`files`, a `Listing.seen`). And what goes with each experiment
    (`recording_links`), for the Experiments page. Reads the database and lists
    the share: quick on the cluster, slow over a network.
    """
    listing = Listing()
    mine = my_recordings(db, None, everyone=True)
    tests = my_tests(db, None, mine, everyone=True, listing=listing)

    # Every folder an experiment's download can take, listed now, so the app
    # can tell what is there without listing the share itself
    for top in tests["experiment_folder"].unique():
        for folder in (Path(top), *(Path(top) / name for name in EXPERIMENT_FOLDERS)):
            listing.files(folder)

    users = db.users
    main = db.main_folder

    # Paths relative to the main folder, which each machine mounts elsewhere
    for column in ("folder", "experiment_folder"):
        tests[column] = [_relative(path, main) for path in tests[column]]

    return jsonable(
        {
            "version": QC_VERSION,
            "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "recordings": mine.assign(id=[i for _, i in mine.index]).to_dict("records"),
            "missing": my_missing(db, mine).to_dict("records"),
            "tests": tests.to_dict("records"),
            "picks": latest_picks(db),
            "raw_checks": latest_raw_checks(db),
            "approvals": latest_approvals(db),
            "segmentation": segmentation_states(db),
            "links": recording_links(db),
            "users": dict(zip(users["user_name"], users["display_name"])),
            "heartbeat": heartbeat(db.main_folder, db.project),
            "requests_waiting": len(pending_requests(db.main_folder, db.project)),
            "every_minutes": ClusterConfig.read(db.main_folder).every_minutes,
            "files": {
                _relative(key, main): files for key, files in listing.seen.items()
            },
        }
    )


def _relative(path: str | Path, main_folder: Path) -> str:
    return Path(path).relative_to(main_folder).as_posix()


def qc_path(main_folder: str | Path, project: None | str = None) -> Path:
    """Where the QC view of a database is."""
    return cluster_folder(main_folder, project) / QC_FILE


def write_qc_summary(db) -> Path:
    """Build the QC view (`qc_summary`) and put it in place, for the app."""
    path = qc_path(db.main_folder, db.project)

    # The tick and each job that ends write it: built under the lock too, so
    # an older build never lands after a newer one
    with file_lock(path):
        return write_json(path, qc_summary(db))


def read_qc_summary(main_folder: str | Path, project: None | str = None) -> None | dict:
    """
    The QC view, or `None` when there is none (no cluster run yet) or it is of
    another version (see `QC_VERSION`); the app then builds it itself.
    """
    try:
        summary = read_json(qc_path(main_folder, project))
    except (OSError, ValueError):
        return None

    return summary if summary.get("version") == QC_VERSION else None


def step_records(
    summary: dict,
    group_id: int,
    jobs: None | pd.DataFrame = None,
    decided: None | dict[str, dict] = None,
) -> dict[str, list[dict]]:
    """
    The last records of each step of group `group_id`, which say how far it is
    (`steps.progress`), from the QC view `summary` and the `jobs` of the group
    (its rows of `my_tests`; without them, as if none was sent). A raw check
    among the claims `decided`, by name, counts as recorded, so that the steps
    after it open at once.
    """
    pick, raw, approval, made = (
        (summary.get(name) or {}).get(str(group_id))
        for name in ("picks", "raw_checks", "approvals", "segmentation")
    )
    made = made or {}
    ended = made.get("jobs", {})
    claimed = (decided or {}).get("raw", {"failed": "none"})
    raw = raw if claimed.get("failed") else {**(raw or {}), "called_at": "", **claimed}
    columns = ["step", "state", "pick_call_id", "finished_at"]
    known = pd.DataFrame() if jobs is None else jobs
    sent = known.reindex(columns=columns).fillna({"finished_at": ""}).to_numpy()
    states = {name: [s for step, s, *_ in sent if step == name] for name in STEPS}
    ends = [str(end) for step, *_, end in sent if step == SWEEP_STEP and end]

    # A pick takes one run, so the sweep is done with the first that finished,
    # and stopped only if every run did
    runs = set(states[SWEEP_STEP])
    sweep = "stopped" if runs <= set(STOPPED_STATES) else "running"
    sweep = "finished" if "finished" in runs else sweep

    def stopped(*records):
        """The records of parts of a step, which only say that it stopped."""
        return [one for one in records if one and one["state"] in STOPPED_STATES]

    records = {
        "added": [{"state": "done"}],  # or it would have no group
        "sync": [],
        # With no Prepare job, its video is from before it was one
        PREPARE_STEP: [{"state": (states[PREPARE_STEP] or ["finished"])[-1]}],
        "raw": [raw],
        SWEEP_STEP: [{"state": sweep, "called_at": max(ends, default="")}] * bool(runs),
        # An approval with no pick is of files corrected elsewhere
        "pick": [pick or approval and {"run": ""}],
        FINAL_STEP: [
            {"state": state, "call_id": call_id, "called_at": end}
            for step, state, call_id, end in sent
            if step == FINAL_STEP
        ],
        "approve": [approval],
        "candidates": [
            made.get("candidates"),
            *stopped(made.get("means"), ended.get("cellpose")),
        ],
        "rois": [made.get("rois")],
        "traces": [made.get("traces"), *stopped(ended.get("traces"))],
        "checked": [made.get("checked")],
    }

    # The calls the view lists without a state all worked
    return {
        name: [{"state": "done", **one} for one in found if one]
        for name, found in records.items()
    }


def cluster_line(summary: dict, now: None | datetime = None) -> tuple[str, str]:
    """
    When the cluster last ran its tick, as `(text, kind)` for the QC page. The
    kind is `warning` when the last tick crashed (`record_crash`) or the
    cluster looks stopped (no tick for twice its interval), else `computed`.
    """
    beat = summary.get("heartbeat")
    waiting = int(summary.get("requests_waiting") or 0)
    plural = "" if waiting == 1 else "s"
    tail = "" if not waiting else f", {waiting} request{plural} waiting"

    crash = crashed(beat)

    if crash:
        error = crash["error"]
        error = error if len(error) <= 100 else error[:99] + "…"

        return f"The last tick failed at {crash['at'][:16]}: {error}{tail}", "warning"

    if beat is None:
        return f"The cluster has not run yet{tail}", "computed"

    started = datetime.strptime(beat["started_at"], "%Y-%m-%d %H:%M:%S")
    minutes = ((now or datetime.now()) - started).total_seconds() / 60
    every = int(summary.get("every_minutes") or 30)
    ago = f"{minutes:.0f} min" if minutes < 90 else f"{minutes / 60:.0f} h"
    text = f"The cluster last ran at {beat['started_at'][:16]} ({ago} ago){tail}"

    if minutes > 2 * every:
        return f"{text}; it may have stopped", "warning"

    return text, "computed"
