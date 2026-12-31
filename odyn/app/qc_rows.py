"""
What the QC page shows of each experiment, from the QC view (`odyn.qc`), the
decisions not recorded yet, and what is on this computer: the copies of its test
files (`cache`), and the drafts of its checks.

`qc_view` gives the rows of a user, or of all of them: the recordings the
cluster added for them, with what processing their sync file found; the required
annotations still empty on them; their experiments, a row for each, with the
step of the motion correction it is at (`my_experiments`); and the segmentation
of those approved (`segmentation_rows`). `my_queue` has the drafts that the
cluster has not added yet (`submissions.queued`).

Nothing in here reads the share but `my_queue`. The page calls all of it off the
main thread.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..cluster import ENDED, FINAL_STEP, PREPARE_STEP, SWEEP_STEP
from ..claims import claims_of
from ..drafts.draft import Draft
from ..drafts.submissions import queued
from ..qc import (
    COLUMNS,
    EXPERIMENT_FOLDERS,
    MISSING_COLUMNS,
    TEST_COLUMNS,
    TEST_HIDDEN,
    TEST_NUMBERS,
    Listing,
    cluster_line,
    remote_size,
    step_records,
)
from ..segmentation import group_files
from ..steps import (
    DONE,
    MCOR,
    OPEN,
    SEGMENTATION,
    STOPPED_STATES,
    claim_status,
    progress,
    status,
    why_closed,
)
from ..utils import get_user
from . import cache
from .curation_window import DRAFT_VERSION, draft_name
from .mcor_window import RAW_STEP, Run

QUEUE_COLUMNS = ["submitted_at", "session", "state", "progress"]

EXPERIMENT_COLUMNS = [
    "submitted_at",
    "path",
    "group",
    "status",
    "runs",
    "local copy",
    "size",
]
EXPERIMENT_HIDDEN = [
    "group_id",
    "folder",
    "folders",
    "bytes",
    "missing",
    "finished",
    "checked",
    "excluded",
    "stopped",
    "correcting",
    "closed",
    "at",
    "since",
    "user",
]

SEGMENTATION_COLUMNS = [
    "path",
    "group",
    "status",
    "ROIs",
    "curated by",
    "curated at",
    "draft here",
]
SEGMENTATION_HIDDEN = [
    "group_id",
    "user",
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


def my_queue(
    main_folder: Path, project: None | str, user: str, everyone: bool = False
) -> pd.DataFrame:
    """
    The drafts `user` submitted (`everyone`: anyone, each with its `user`)
    that the cluster has not added yet, oldest first: the session, `waiting`
    or `failed`, how far the copy got (or why it failed), and when it was
    submitted. `path` is the queued file.
    """
    rows = []

    for path, state in queued(main_folder, project):
        try:
            draft = Draft.load(path)
        except (OSError, ValueError):
            continue

        if not everyone and draft.data.get("submitted_by") != user:
            continue

        rows.append(
            {
                "user": draft.data.get("submitted_by", ""),
                "session": draft.where,
                "state": state.state,
                "progress": state.message or "not looked at yet",
                "submitted_at": draft.data.get("submitted_at", ""),
                "path": str(path),
            }
        )

    return pd.DataFrame(rows, columns=[*QUEUE_COLUMNS, "path", "user"])


def qc_view(
    summary: dict,
    main_folder: Path,
    user: None | str,
    everyone: bool = False,
    base: None | Path = None,
    claimed: None | dict[tuple[int, str], dict] = None,
):
    """
    One user's rows of the QC view `summary` (`odyn.qc.qc_summary`), or every
    user's: the display name, the recordings (indexed by `(kind, id)`), the
    missing annotations, the experiments (`my_experiments`, their downloads
    checked against the file lists in the view and the copies in `base`,
    with the decisions `claimed` and not recorded yet), their segmentation
    (`segmentation_rows`), and the cluster line. Reads only this computer's
    disk.
    """
    main = Path(main_folder)
    listing = Listing(
        seen={
            str(main / folder): {name: tuple(stat) for name, stat in files.items()}
            for folder, files in summary["files"].items()
        },
        scan=False,
    )

    mine = pd.DataFrame(summary["recordings"], columns=["id", *COLUMNS, "user"])
    mine = mine.set_index(["kind", "id"], drop=False).drop(columns="id")
    missing = pd.DataFrame(summary["missing"], columns=MISSING_COLUMNS)
    tests = pd.DataFrame(summary["tests"], columns=[*TEST_COLUMNS, *TEST_HIDDEN])

    for column in ("folder", "experiment_folder"):
        tests[column] = [str(main / folder) for folder in tests[column]]

    for column in TEST_NUMBERS:
        tests[column] = pd.to_numeric(tests[column], errors="coerce")

    if not everyone:
        mine = mine[mine["user"] == user]
        missing = missing[missing["user"] == user]
        tests = tests[tests["user"] == user]

    name = summary["users"].get(user) or user
    experiments = my_experiments(tests, main, base, summary, claimed, listing)
    segmentation = segmentation_rows(experiments, summary, main, user, base, claimed)

    return name, mine, missing, experiments, segmentation, cluster_line(summary)


def my_experiments(
    tests: pd.DataFrame,
    main_folder: Path,
    base: None | Path = None,
    summary: None | dict = None,
    claimed: None | dict[tuple[int, str], dict] = None,
    listing: None | Listing = None,
) -> pd.DataFrame:
    """
    One row per experiment of `tests` (from `my_tests`, with the same
    `listing` to look at each folder once), in its order: its status (the
    step it is at, see `odyn.steps`, from its jobs and the decisions in the
    QC view `summary`, or the last one `claimed`), how many of its test runs
    and final corrections finished, whether its files are downloaded (`local
    copy`: "no", "yes", "partly" or "newer on server") and how much
    downloading them copies (`size`). Hidden:
    - `folder`, where its tests are; `folders`, those with files to download
    (its own, `raw/`, `full/` and each finished run's); `bytes`, their size;
    `missing`, what a download would copy of it
    - `finished`, its finished test runs (as `Run`s, with folders on the
    share), the rigid run first; `stopped`, its jobs to run again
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

    for group_id, jobs in tests.groupby("group_id", sort=False):
        decided = claims_of(group_id, claimed)
        records = step_records(summary or {}, group_id, jobs, decided)
        check, pick, approval = (
            records[name][0] if records[name] else {} for name in DRAFT_STEPS
        )
        recorded = [one.get("call_id") for one in (check, pick, approval)]
        states = progress(records)
        closed = [why_closed(name, states) for name in DRAFT_STEPS]
        opened = [step for step, why in enumerate(closed) if why is None]
        to_do = [step for step in opened if states[DRAFT_STEPS[step]] != DONE]
        top = Path(jobs["experiment_folder"].iloc[0])
        runs = jobs[jobs["step"] != PREPARE_STEP]  # the test runs and finals
        finals = jobs[jobs["step"] == FINAL_STEP]
        done = runs[runs["state"] == "finished"]
        stopped = jobs[jobs["state"].isin(STOPPED_STATES)]
        finished = [
            Run(
                name=str(run["run"]),
                folder=Path(run["folder"]),
                **{key: _value(run[key]) for key in TEST_NUMBERS},
            )
            for _, run in done.iterrows()
            # A final correction repeats a test (rigid (all) is rigid): the
            # final check shows it
            if run["step"] == SWEEP_STEP
        ]
        counts = [f"{len(done)} of {len(runs)} finished"] if len(runs) else []
        counts += [f"{len(stopped)} stopped"] if len(stopped) else []
        candidates = [top, *(top / name for name in EXPERIMENT_FOLDERS)]
        candidates += [run.folder for run in finished]
        folders = [folder for folder in candidates if listing.files(folder)]
        size = sum(remote_size(folder, listing) for folder in folders)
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
                "submitted_at": jobs["submitted_at"].iloc[0],
                "user": jobs["user"].iloc[0],
                "path": jobs["path"].iloc[0],
                "status": claim_status(MCOR, decided)
                or status(MCOR, states, pick.get("run", "")),
                "runs": ", ".join(counts),
                "local copy": local,
                "size": cache.human_size(size) if folders else "",
                "group": int(group_id),
                "group_id": int(group_id),
                "folder": str(top),
                "folders": [str(folder) for folder in folders],
                "bytes": size,
                "missing": sum(missing for _, missing in compared),
                "finished": finished,
                "checked": bool(check),
                "excluded": list(check.get("excluded") or []),
                "stopped": [
                    (str(run["job"]), str(run["run"])) for _, run in stopped.iterrows()
                ],
                # A final correction not over: picking again waits for it
                "correcting": bool((~finals["state"].isin(ENDED)).any()),
                "closed": closed,
                "at": (to_do or opened[-1:] or [RAW_STEP])[0],
                "since": [[recorded[step], recorded[2]] for step in (0, 1, 1)],
            }
        )

    return pd.DataFrame(rows, columns=[*EXPERIMENT_COLUMNS, *EXPERIMENT_HIDDEN])


def segmentation_rows(
    experiments: pd.DataFrame,
    summary: dict,
    main_folder: Path,
    user: None | str,
    base: None | Path = None,
    claimed: None | dict[tuple[int, str], dict] = None,
) -> pd.DataFrame:
    """
    One row per experiment of `experiments` (from `my_experiments`) whose
    motion correction was approved, for the segmentation tab: how far it is
    (`odyn.steps`, or the last decision `claimed` and not recorded yet), how
    many ROIs were recorded, by whom and when, and whether this computer has
    a draft of `user` (beside where `base` keeps copies; one made before ROIs
    recorded since is deleted, see `cache.read_draft`). Hidden: `group_id`,
    `user` (whose the experiment is), `curatable` (whether Curate ROIs
    opens on it), `traced` (whether on its traces), `checkable` (whether
    they can be marked as checked, none claimed yet), and `since`, the
    recorded ROIs a draft follows (`None` while not known: the latest are
    being recorded, or failed). Reads only this computer's disk.
    """
    rows = []

    for _, row in experiments.iterrows():
        group_id = int(row["group_id"])
        records = step_records(summary, group_id)

        if not records["approve"]:
            continue

        states = progress(records)
        curatable = states["candidates"] == DONE
        rois = records["rois"][0] if curatable and states["rois"] == DONE else {}
        decided = claims_of(group_id, claimed)
        waiting = {name: one for name, one in decided.items() if not one.get("failed")}

        first = str(row["path"]).split(", ")[0]
        _, candidates = group_files(main_folder, first, group_id)
        here = cache.local_folder(main_folder, candidates.parent, base)
        who = user or get_user()

        [recorded] = records["rois"] or [{"state": DONE, "call_id": None}]
        since = [recorded["call_id"]] if recorded["state"] == DONE else None

        # Read with the ROIs recorded, which delete a draft made before them
        draft = cache.draft_path(main_folder, group_id, "rois", who, base)
        kept = cache.read_draft(draft, DRAFT_VERSION, since) is not None
        kept = kept or (here / draft_name(group_id, who)).is_file()

        rows.append(
            {
                "path": row["path"],
                "group": group_id,
                "status": claim_status(SEGMENTATION, decided)
                or status(SEGMENTATION, states),
                "ROIs": waiting.get("rois", {}).get("rois", rois.get("count", "")),
                "curated by": rois.get("user", ""),
                "curated at": rois.get("called_at", "")[:16],
                "draft here": "yes" if kept else "",
                "group_id": group_id,
                "user": row["user"],
                "curatable": curatable,
                "traced": curatable and states["traces"] == DONE,
                "checkable": states["checked"] == OPEN
                and not waiting.keys() & {"rois", "traces"},
                "since": since,
            }
        )

    return pd.DataFrame(rows, columns=[*SEGMENTATION_COLUMNS, *SEGMENTATION_HIDDEN])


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
