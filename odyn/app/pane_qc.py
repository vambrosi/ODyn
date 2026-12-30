"""
The QC page: what is waiting on the person using the app.

Five lists, a tab each, with how many rows each has in its name. The drafts
this user submitted that the cluster has not added yet
(`submissions.queued`), with how far their copy got or why they failed, and
what can be done about each: add it now, submit it again, or take it back to
edit. The recordings (experiments, z-stacks) the cluster added for
this user, with what processing their sync file found, and a way to process an
experiment's again. The required annotations still empty on them. Their
experiments' motion corrections, one row per experiment: its status (the
step it is at, from its jobs and checks: see `my_experiments`), a way to
download its test files to this computer (`cache`) and to open its folder and
its window (`mcor_window`) from there: played from the share, a video is
slow. Nothing is downloaded unless asked. And the segmentation of each
experiment approved (`segmentation_rows`): its Cellpose candidates, its ROIs
and their traces, with Curate ROIs to open the window its ROIs are curated
in (`curation_window`), on its candidates, read from the share (two files,
not videos), and Submit there to hand them to the cluster; a page of the
same window shows their traces, which someone then marks as checked (the
window opens on that page once there are traces).

What a person does in a check and has not claimed yet is kept on this
computer as a draft of the step, for each user (`cache.draft_path`): written
from the windows, read when they open, and deleted once the cluster records
a claim of the step (`cache.drop_stale_drafts`, at each reload).

Hide done, on by default, keeps the approved experiments out of the motion
correction tab, and those with their traces checked out of the segmentation
one. The page opens on the first tab with rows; once a tab is picked,
reloads keep it until the user changes.
"""

from __future__ import annotations

import os
import re

from dataclasses import replace
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd

from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from PySide6.QtCore import QElapsedTimer, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices

from ..claims import STEPS, ClaimTaken, claim, pending_claims
from ..cluster import ENDED, FINAL_STEP, PREPARE_STEP, SWEEP_STEP, send_request
from ..groups import FULL_FOLDER
from ..utils import get_user
from ..qc import (
    COLUMNS,
    EXPERIMENT_FOLDERS,
    MISSING_COLUMNS,
    TEST_COLUMNS,
    TEST_HIDDEN,
    TEST_NUMBERS,
    Listing,
    cluster_line,
    qc_path,
    qc_summary,
    read_qc_summary,
    remote_size,
)
from ..segmentation import Curated, curated_name, group_files
from ..shared import atomic_write
from . import cache
from .context import Context
from .curation_window import (
    CURATE_STEP,
    DRAFT_VERSION,
    TRACES_STEP,
    CurationWindow,
    draft_name,
)
from ..drafts.draft import Draft
from .mcor_window import DRAFT_VERSION as CHECK_DRAFT_VERSION
from .mcor_window import RAW_STEP, McorWindow, Run
from .models import FrameModel, fit_columns, keep_selection, sortable
from .notes import read_notes
from .qc_window import QcWindow
from .style import text_style
from ..drafts.submissions import add_now, queued, submit_again, take_back

QUEUE_COLUMNS = ["submitted_at", "session", "state", "progress"]

# The recordings added, with the groups of each experiment (`group_column`),
# to find them from a notebook or the cluster
ADDED_COLUMNS = [*COLUMNS[: COLUMNS.index("path") + 1], "group"]
ADDED_COLUMNS += [name for name in COLUMNS if name not in ADDED_COLUMNS]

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

# The claim of each step of the motion correction window (`RAW_STEP`,
# `TESTS_STEP`, `FINAL_STEP`), which names its draft
DRAFT_STEPS = ("raw", "pick", "approve")

# A job's states once it ended without finishing (`squeue`'s and ours)
STOPPED_STATES = ("stopped", "failed", "timeout", "cancelled", "out_of_memory")

# An experiment's status: the step it is at (`_progress`)
PREPARING = "preparing"
PREPARE_STOPPED = "prepare stopped"
RAW_CHECK = "ready for raw check"
TESTING = "testing"
SWEEP_STOPPED = "sweep stopped"
READY = "ready to pick"
CORRECTING = "correcting with {run}"
CORRECTION_STOPPED = "correction with {run} stopped"
FINAL_CHECK = "ready for final check"
APPROVED = "approved"

# An experiment some of whose files are downloaded (see `cache.state`)
PARTLY = "partly"
TO_DOWNLOAD = (cache.NOT_HERE, PARTLY, cache.NEWER)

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

# How far the segmentation of an approved experiment is (`segmentation_status`)
FINDING = "finding candidates"
CANDIDATES_STOPPED = "candidates stopped"
TO_CURATE = "ready to curate"
EXTRACTING = "extracting traces"
TRACES_STOPPED = "traces stopped"
TO_CHECK = "ready to check traces"
DONE = "done"
CHECKED_AGAIN = "motion correction checked again"
ROIS_CLAIMED = "submitted by {user} (waiting for cluster)"
ROIS_REFUSED = "refused submission: {failed}"
CHECK_CLAIMED = "traces checked by {user} (waiting for cluster)"
CHECK_REFUSED = "refused traces check: {failed}"

# The decisions the segmentation tab shows, not the motion correction one
SEGMENTATION_CLAIMS = ("rois", "traces")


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


def my_experiments(
    tests: pd.DataFrame,
    main_folder: Path,
    base: None | Path = None,
    picks: None | dict[int, dict] = None,
    checks: None | dict[int, list[int]] = None,
    approvals: None | dict[int, dict] = None,
    listing: None | Listing = None,
    raw_check_ids: None | dict[int, int] = None,
) -> pd.DataFrame:
    """
    One row per experiment of `tests` (from `my_tests`, with the same
    `listing` to look at each folder once), in its order: its status (the
    step it is at, see `_progress`, from its jobs, its latest pick in
    `picks`, see `cluster.latest_picks`, and its latest approval in
    `approvals`, see `latest_approvals`), how many of its test runs and
    final corrections finished, whether its
    files are downloaded (`local copy`: "no", "yes", "partly" or "newer on
    server") and how much downloading them copies (`size`). Hidden:
    `folder`, where its tests are; `folders`, those with files to download
    (its own, `raw/`, `full/` and each finished run's); `bytes`, their size;
    `finished`, its finished test runs (as `Run`s, with folders on the
    share), the rigid run first; `checked`, whether its raw check is done
    (from `checks`, see `latest_raw_checks`) and `excluded`, the
    acquisitions it excluded; `stopped`, its jobs to run again; `closed`
    and `at`, the steps of its window (see `_progress`); `since`, for each
    step of its window, the recorded claims a draft of it follows (the call
    ids of its raw check that stands, from `raw_check_ids`, of its pick,
    and of its approval; see `cache.write_draft`).
    """
    listing = listing or Listing()
    rows = []

    for group_id, jobs in tests.groupby("group_id", sort=False):
        top = Path(jobs["experiment_folder"].iloc[0])
        runs = jobs[jobs["step"] != PREPARE_STEP]  # the test runs and finals
        finals = jobs[jobs["step"] == FINAL_STEP]
        done = runs[runs["state"] == "finished"]
        stopped = jobs[jobs["state"].isin(STOPPED_STATES)]
        pick = (picks or {}).get(int(group_id))
        picked = None if pick is None else pick["call_id"]
        checked = (raw_check_ids or {}).get(int(group_id))
        approved = (approvals or {}).get(int(group_id), {}).get("call_id")
        status, closed, at = _progress(
            jobs,
            int(group_id) in (checks or {}),
            pick,
            approved is not None and (pick is None or approved > pick["call_id"]),
        )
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
        here = {cache.state(main_folder, folder, base, listing) for folder in folders}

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
                "status": status,
                "runs": ", ".join(counts),
                "local copy": local,
                "size": cache.human_size(size) if folders else "",
                "group": int(group_id),
                "group_id": int(group_id),
                "folder": str(top),
                "folders": [str(folder) for folder in folders],
                "bytes": size,
                "finished": finished,
                "checked": int(group_id) in (checks or {}),
                "excluded": list((checks or {}).get(int(group_id)) or []),
                "stopped": [
                    (str(run["job"]), str(run["run"])) for _, run in stopped.iterrows()
                ],
                # A final correction not over: picking again waits for it
                "correcting": bool((~finals["state"].isin(ENDED)).any()),
                "closed": closed,
                "at": at,
                "since": [[checked, approved], [picked, approved], [picked, approved]],
            }
        )

    return pd.DataFrame(rows, columns=[*EXPERIMENT_COLUMNS, *EXPERIMENT_HIDDEN])


def group_column(added: pd.DataFrame, experiments: pd.DataFrame) -> list:
    """
    The groups of each recording of `added` (from `my_recordings`), by the
    paths of each group of `experiments` (from `my_experiments`, which has
    the groups with a job): the id, the ids of several ("3, 12"), or
    blank (a z-stack, or an experiment with no job yet).
    """
    groups: dict[str, list[int]] = {}

    for path, group_id in zip(experiments["path"], experiments["group_id"]):
        for one in str(path).split(", "):
            groups.setdefault(one, []).append(int(group_id))

    found = []

    for kind, path in zip(added["kind"], added["path"]):
        ids = sorted(set(groups.get(str(path), []))) if kind == "experiment" else []
        found.append(ids[0] if len(ids) == 1 else ", ".join(map(str, ids)))

    return found


def _value(value):
    """A number of a table row, `None` when missing (NaN)."""
    return None if value is None or pd.isna(value) else value


def _progress(
    jobs: pd.DataFrame, checked: bool, pick: None | dict, approved: bool
) -> tuple[str, list[None | str], int]:
    """
    Where an experiment is, from its `jobs` (its rows of `my_tests`),
    whether its raw check is done (`checked`), its latest `pick` and
    whether it was `approved` since: its status, why each step of its
    window (`mcor_window.RAW_STEP`, `TESTS_STEP`, `FINAL_STEP`) is not
    open (`None` for one open), and the step its window opens on: the first
    open one not done, else the last open one.

    One rule orders the steps: a check opens when the job before it is done
    and the check before it is recorded. The raw check opens once Prepare
    finished (with no Prepare job, the raw video is from before Prepare
    was a job of its own), the tests once a run finished and the raw check
    is done, the final check once the final correction of the pick finished.
    The status is that of the first step not open.
    """
    prepare = jobs.loc[jobs["step"] == PREPARE_STEP, "state"].tolist()[-1:]
    runs = jobs.loc[jobs["step"] == SWEEP_STEP, "state"]
    finals = jobs[jobs["step"] == FINAL_STEP]
    picked = None if pick is None else _picked_status(pick, finals)

    # Each step not open: the status it leaves the experiment at, and why
    if prepare in ([], ["finished"]):
        raw = None
    elif prepare[0] in STOPPED_STATES:
        raw = PREPARE_STOPPED, "Prepare stopped"
    else:
        raw = PREPARING, "Prepare is still running"

    if not checked:
        tests = RAW_CHECK, "Finish the raw check first"
    elif (runs == "finished").any():
        tests = None
    elif len(runs) and runs.isin(STOPPED_STATES).all():
        tests = SWEEP_STOPPED, "The sweep stopped"
    else:
        tests = TESTING, "The sweep is still running"

    if picked is None:
        final = READY, "Pick a candidate first"
    elif picked == FINAL_CHECK:
        final = None
    elif picked == CORRECTION_STOPPED.format(run=pick["run"]):
        final = picked, "The final correction stopped"
    else:
        final = picked, "The final correction is still running"

    steps = [raw, tests, final]
    status = APPROVED if approved else next((s[0] for s in steps if s), FINAL_CHECK)
    closed = [None if step is None else step[1] for step in steps]
    done = [checked, pick is not None, approved]
    opened = [step for step, reason in enumerate(closed) if reason is None]
    last = opened[-1] if opened else RAW_STEP
    at = next((step for step in opened if not done[step]), last)

    return status, closed, at


def _picked_status(pick: dict, finals: pd.DataFrame) -> str:
    """
    The experiment status once a test was picked: correcting with it (its
    final correction job in `finals`, or not submitted yet), stopped, or
    ready for the final check.
    """
    ran = finals[finals["pick_call_id"] == pick["call_id"]]

    if ran.empty:
        return CORRECTING.format(run=pick["run"])  # at the next cluster run

    state = ran["state"].iloc[0]

    if state == "finished":
        return FINAL_CHECK

    if state in ("stopped", "failed"):
        return CORRECTION_STOPPED.format(run=pick["run"])

    return CORRECTING.format(run=pick["run"])


# How often a download says how far it is (ms), and what it says when stopped
REPORT_MS = 250
CANCELLED = "cancelled"


class Downloads(QThread):
    """
    Downloads experiments' files one after the other, off the database thread
    (a share can be slow). `progress(done, total, text)` tells the bytes
    copied of all to copy and, in words, which experiment, how fast and how
    long is left; `done` how many experiments were downloaded and, if it
    stopped early, why ("cancelled" when asked to stop).
    """

    progress = Signal(object, object, str)  # bytes: can pass 2 GB
    done = Signal(int, str)

    def __init__(
        self,
        main_folder: Path,
        experiments: list[tuple[str, list[Path]]],
        base: Path,
    ):
        super().__init__()
        self.main_folder = main_folder
        self.experiments = experiments  # (what to call it, its folders)
        self.base = base

    def run(self) -> None:
        count = len(self.experiments)
        clock = QElapsedTimer()
        clock.start()
        last = -REPORT_MS

        try:
            total = sum(
                path.stat().st_size
                for _, folders in self.experiments
                for folder in folders
                for path in cache.pending(self.main_folder, folder, self.base)
            )
        except OSError as error:
            self.done.emit(0, str(error))
            return

        done = 0

        for index, (label, folders) in enumerate(self.experiments):
            where = f"{label} ({index + 1} of {count})" if count > 1 else label

            def copied(_name: str, size: int) -> None:
                nonlocal done, last

                if self.isInterruptionRequested():
                    raise InterruptedError(CANCELLED)

                done += size
                now = clock.elapsed()

                if now - last >= REPORT_MS:
                    last = now
                    self.progress.emit(
                        done, total, _download_line(where, done, total, now)
                    )

            try:
                copied("", 0)

                for folder in folders:
                    cache.download(self.main_folder, folder, self.base, progress=copied)
            except (OSError, InterruptedError) as error:
                self.done.emit(
                    index, CANCELLED if str(error) == CANCELLED else f"{label}: {error}"
                )
                return

        self.done.emit(count, "")


def _download_line(where: str, done: int, total: int, elapsed_ms: float) -> str:
    """`Downloading e1: 120 MB of 560 MB, 12 MB/s, about 40 s left`."""
    line = f"Downloading {where}: {cache.human_size(done)} of {cache.human_size(total)}"
    seconds = elapsed_ms / 1000

    if done and seconds >= 1:
        rate = done / seconds
        left = (total - done) / rate
        line += f", {cache.human_size(rate)}/s, about {_duration(left)} left"

    return line


def _duration(seconds: float) -> str:
    """`40 s`, `3 min`, `1 h 20 min`."""
    if seconds < 60:
        return f"{max(1, round(seconds))} s"

    if seconds < 3600:
        return f"{round(seconds / 60)} min"

    hours, minutes = divmod(round(seconds / 60), 60)

    return f"{hours} h {minutes} min"


def saved_folder(main_folder: Path, paths: str) -> Path:
    """
    Where an experiment's corrected files and reference are saved: the first
    experiment's `processed/mcor/` (`paths`, as the QC page lists them).
    """
    first = str(paths).split(", ")[0]

    return Path(main_folder) / first / "processed" / "mcor"


# How often the page looks for a newer view while on screen
POLL_MS = 30_000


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
    with the decisions `claimed` and not recorded yet, see `with_claims`),
    their segmentation (`segmentation_rows`), and the cluster line. Reads
    only this computer's disk.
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

    # Whether each finished test is downloaded here
    tests = tests.reset_index(drop=True)

    for index, row in tests.iterrows():
        if "metrics.json" in listing.files(row["folder"]):
            tests.at[index, "local"] = cache.state(main, row["folder"], base, listing)

    def by_group(name):
        return {int(group): value for group, value in summary[name].items()}

    # A raw check claimed counts as done: the steps after it open at once
    raw_checks = by_group("raw_checks")
    checks = {group: check["excluded"] for group, check in raw_checks.items()} | {
        group: list(found.get("excluded") or [])
        for (group, step), found in (claimed or {}).items()
        if step == "raw" and not found.get("failed")
    }
    experiments = my_experiments(
        tests,
        main,
        base,
        by_group("picks"),
        checks,
        by_group("approvals"),
        listing,
        {group: check["call_id"] for group, check in raw_checks.items()},
    )
    name = summary["users"].get(user) or user
    experiments = with_claims(experiments, claimed or {})
    segmentation = segmentation_rows(experiments, summary, main, user, base, claimed)

    return name, mine, missing, experiments, segmentation, cluster_line(summary)


# What a row says of a decision the cluster has not recorded yet, the
# strongest first (an approval says more than the pick before it)
CLAIMED = {
    "approve": "approved by {user}, waiting for the cluster",
    "pick": "{run} picked by {user}, waiting for the cluster",
    "again": "run again by {user}, waiting for the cluster",
}


def with_claims(
    experiments: pd.DataFrame, claimed: dict[tuple[int, str], dict]
) -> pd.DataFrame:
    """
    `experiments` with the decisions `claimed` (`odyn.claims.pending_claims`)
    in their status (and a raw check in its exclusions): decided, waiting
    for the cluster, or refused by it (and why).
    """
    status, checked = list(experiments["status"]), list(experiments["checked"])
    excluded = list(experiments["excluded"])

    for index, group_id in enumerate(experiments["group_id"]):
        # The ROIs and their traces are the segmentation tab's
        mine = {
            step: found
            for (group, step), found in claimed.items()
            if group == group_id and step not in SEGMENTATION_CLAIMS
        }
        refused = [(step, found) for step, found in mine.items() if found.get("failed")]

        if refused:
            step, found = refused[-1]
            status[index] = (
                f"{STEPS[step]} by {found['user']} refused: {found['failed']}"
            )
            continue

        if "raw" in mine:
            excluded[index] = list(mine["raw"].get("excluded") or [])
            checked[index] = True

        for step, text in CLAIMED.items():
            if step in mine:
                status[index] = text.format(**mine[step])
                break

    return experiments.assign(status=status, checked=checked, excluded=excluded)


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
    (`segmentation_status`, or the ROIs or the check of their traces
    `claimed` and not recorded yet), how
    many ROIs were recorded, by whom and when, and whether this computer has
    a draft of `user` (beside where `base` keeps copies; one made before ROIs
    recorded since is deleted, see `cache.read_draft`). Hidden: `group_id`,
    `user` (whose the experiment is), `curatable` (whether Curate ROIs
    opens on it), `traced` (whether on its traces), `checkable` (whether
    they can be marked as checked, none claimed yet), and `since`, the
    recorded ROIs a draft follows (`None` while not known: the latest are
    being recorded, or failed). Reads only this computer's disk.
    """
    approvals = {int(group): found for group, found in summary["approvals"].items()}
    picks = {int(group): found for group, found in summary["picks"].items()}
    states = {int(group): found for group, found in summary["segmentation"].items()}
    rows = []

    for _, row in experiments.iterrows():
        group_id = int(row["group_id"])
        approval = approvals.get(group_id)

        if approval is None:
            continue

        steps = states.get(group_id, {})
        status, curatable = segmentation_status(approval, picks.get(group_id), steps)
        traced, checkable = status in (TO_CHECK, DONE), status == TO_CHECK
        with_rois = (EXTRACTING, TRACES_STOPPED, TO_CHECK, DONE)
        rois = steps.get("rois") if status in with_rois else None
        count = "" if rois is None else rois.get("count", "")
        checked = (claimed or {}).get((group_id, "traces"))
        found = (claimed or {}).get((group_id, "rois"))

        if checked is not None and checked.get("failed"):
            status = CHECK_REFUSED.format(**checked)
        elif checked is not None:
            status, checkable = CHECK_CLAIMED.format(**checked), False

        # New ROIs say more than a check of the traces of the ones before
        if found is not None and found.get("failed"):
            status = ROIS_REFUSED.format(**found)
        elif found is not None:
            status, count = ROIS_CLAIMED.format(**found), found.get("rois", "")
            checkable = False

        first = str(row["path"]).split(", ")[0]
        _, candidates = group_files(main_folder, first, group_id)
        here = cache.local_folder(main_folder, candidates.parent, base)
        who = user or get_user()
        recorded = steps.get("rois")

        if recorded is None:
            since = [None]
        else:
            since = [recorded["call_id"]] if recorded["state"] == "done" else None

        # Read with the ROIs recorded, which delete a draft made before them
        draft = cache.draft_path(main_folder, group_id, "rois", who, base)
        kept = cache.read_draft(draft, DRAFT_VERSION, since) is not None
        kept = kept or (here / draft_name(group_id, who)).is_file()

        rows.append(
            {
                "path": row["path"],
                "group": group_id,
                "status": status,
                "ROIs": count,
                "curated by": "" if rois is None else rois["user"],
                "curated at": "" if rois is None else rois["called_at"][:16],
                "draft here": "yes" if kept else "",
                "group_id": group_id,
                "user": row["user"],
                "curatable": curatable,
                "traced": traced,
                "checkable": checkable,
                "since": since,
            }
        )

    return pd.DataFrame(rows, columns=[*SEGMENTATION_COLUMNS, *SEGMENTATION_HIDDEN])


def segmentation_status(
    approval: dict, pick: None | dict, steps: dict
) -> tuple[str, bool]:
    """
    How far the segmentation of an approved experiment is, from its latest
    `approval` and `pick` (`cluster.latest_approvals`, `latest_picks`) and
    the `steps` of its segmentation (`cluster.segmentation_states`), and
    whether its ROIs can be curated: only once candidates were made after
    the approval, and if no test was picked since. Its traces wait to be
    checked (`Group.check_traces`) until a check newer than them: then done.
    """
    if pick is not None and pick["call_id"] > approval["call_id"]:
        return CHECKED_AGAIN, False

    def since(step: str, call_id: int) -> None | dict:
        found = steps.get(step)

        return found if found is not None and found["call_id"] > call_id else None

    def stopped(kind: str, at: str) -> bool:
        """Whether the newest job of `kind`, since `at`, ended unfinished."""
        job = steps.get("jobs", {}).get(kind)

        return job is not None and job["since"] >= at and job["state"] in STOPPED_STATES

    after = approval["call_id"]
    means, candidates = since("means", after), since("candidates", after)

    if candidates is None or candidates["state"] != "done":
        failed = any(
            found and found["state"] == "failed" for found in (means, candidates)
        )
        killed = stopped("cellpose", str(approval.get("called_at") or ""))

        return (CANDIDATES_STOPPED if failed or killed else FINDING), False

    rois = since("rois", candidates["call_id"])

    if rois is None or rois["state"] != "done":
        return TO_CURATE, True

    traces = since("traces", rois["call_id"])

    if traces is not None and traces["state"] == "done":
        checked = since("checked", traces["call_id"])

        return (DONE if checked and checked["state"] == "done" else TO_CHECK), True

    if traces is not None and traces["state"] == "failed":
        return TRACES_STOPPED, True

    return (
        TRACES_STOPPED if stopped("traces", rois["called_at"]) else EXTRACTING
    ), True


class _Job(QThread):
    """Runs a function on a thread of its own and hands back its result."""

    result = Signal(object)
    failed = Signal(str)

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self.function = function

    def run(self) -> None:  # noqa: D102 (Qt's)
        try:
            outcome = self.function()
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")
        else:
            self.result.emit(outcome)


class QcPane(QWidget):
    """
    What is waiting on the current user, or on every user with "Show all
    users" (to take over someone's QC; what is done is recorded as done by
    the current user). `restored` gives the path of a draft taken back from
    the cluster, now among this computer's drafts.
    """

    restored = Signal(object)

    def __init__(self, context: Context, parent=None):
        super().__init__(parent)
        self.context = context
        self.queue = pd.DataFrame(columns=[*QUEUE_COLUMNS, "path", "user"])
        self.mine = pd.DataFrame(columns=[*ADDED_COLUMNS, "user"])
        self.mine_ids: list[int] = []  # each row's experiment or z-stack id
        self.experiments = pd.DataFrame(
            columns=[*EXPERIMENT_COLUMNS, *EXPERIMENT_HIDDEN]
        )
        self.segmentation = pd.DataFrame(
            columns=[*SEGMENTATION_COLUMNS, *SEGMENTATION_HIDDEN]
        )
        # The rows in the tables: those not hidden (Hide done), in the order
        # each table has them before it sorts
        self.experiments_shown = self.experiments
        self.segmentation_shown = self.segmentation
        self.everyone_shown = False  # whose each row is, a column
        self.main_folder = Path(context.main_folder).resolve()  # as the database
        self.downloads: None | Downloads = None
        self.windows: dict[str, McorWindow] = {}  # open, by experiment folder
        self.curations: dict[int, CurationWindow] = {}  # open, by group
        self.tab_names: list[str] = []
        self.tab_picked = False  # by the user, since the user last changed
        self.loading = 0  # the latest reload: an older one's rows are dropped
        self.summary: None | dict = None  # the QC view (`odyn.qc`) last read
        self.stamp: None | float = None  # its file time, then
        self.jobs: set[_Job] = set()  # reading it, off the database thread

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.who = QLabel("")
        reload = QPushButton("Reload")
        reload.clicked.connect(lambda: self.reload())
        # Every tab, every user's: to take over someone's QC
        self.everyone = QCheckBox("Show all users")
        self.everyone.setStatusTip(
            "Show every user's recordings, annotations and experiments in each tab"
        )
        self.everyone.toggled.connect(lambda _: self.reload())
        top.addWidget(self.who, stretch=1)
        top.addWidget(self.everyone)
        top.addWidget(reload)
        layout.addLayout(top)
        self.cluster = QLabel("")
        layout.addWidget(self.cluster)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBarClicked.connect(self._tab_clicked)
        layout.addWidget(self.tabs)

        self.add_now = QPushButton("Add now")
        self.add_now.setStatusTip(
            "Add it at the cluster's next run, without waiting for its TIFFs"
        )
        self.add_now.clicked.connect(self._add_now)
        self.submit_again = QPushButton("Submit again")
        self.submit_again.setStatusTip(
            "Look at it again, once what stopped it is fixed"
        )
        self.submit_again.clicked.connect(self._submit_again)
        self.edit_draft = QPushButton("Edit draft")
        self.edit_draft.setStatusTip("Take it back from the cluster to edit it here")
        self.edit_draft.clicked.connect(self._edit_draft)
        self.queue_view = self._table(
            "Waiting",
            "Submitted, waiting for the cluster to add them",
            [self.add_now, self.submit_again, self.edit_draft],
        )

        self.rerun_sync = QPushButton("Rerun sync")
        self.rerun_sync.setStatusTip(
            "Process the experiment's sync file again at the cluster's next run"
        )
        self.rerun_sync.clicked.connect(self._rerun_sync)
        self.recordings_view = self._table(
            "Added", "Added to the database by the cluster", [self.rerun_sync]
        )
        self.missing_view = self._table(
            "Annotations", "Required annotations that were not filled"
        )

        self.download = QPushButton("Download")
        self.download.setStatusTip(
            "Copy the selected experiments' test files to this computer"
        )
        self.download.clicked.connect(lambda: self._download(self._picked()))
        self.download_all = QPushButton("Download all")
        self.download_all.setStatusTip(
            "Copy the test files of every experiment listed not on this computer"
        )
        self.download_all.clicked.connect(lambda: self._download(self._not_here()))
        self.delete_local = QPushButton("Delete local copy")
        self.delete_local.setStatusTip(
            "Delete the selected experiments' files from this computer "
            "(not the server's)"
        )
        self.delete_local.clicked.connect(self._delete_local)
        self.show_folder = QPushButton("Show folder")
        self.show_folder.clicked.connect(self._show_folder)
        self.check = QPushButton("Check")
        self.check.clicked.connect(self._check)
        self.run_again = QPushButton("Run again")
        self.run_again.clicked.connect(self._run_again)
        self.hide_approved = self._hide_box("Hide approved (ROIs in the next tab)")
        self.tests_view = self._table(
            "Motion correction",
            "Motion correction progress",
            [
                self.download,
                self.download_all,
                self.delete_local,
                self.show_folder,
                self.run_again,
                self.check,
            ],
            left=self.hide_approved,
        )
        self.tests_view.setSelectionMode(QTableView.SelectionMode.ExtendedSelection)

        self.curate = QPushButton("Curate ROIs")
        self.curate.setStatusTip("Curate ROIs from Cellpose candidates")
        self.curate.clicked.connect(self._curate)
        self.hide_traced = self._hide_box("Hide the experiments with traces checked")
        self.segmentation_view = self._table(
            "Segmentation",
            "ROI curation progress",
            [self.curate],
            left=self.hide_traced,
        )
        self.segmentation_view.doubleClicked.connect(self._curate)

        # How far a download is, under the table, while there is one
        self.download_bar = QProgressBar()
        self.download_bar.setRange(0, 1000)
        self.download_bar.setTextVisible(False)
        self.download_text = QLabel("")
        self.cancel_download = QPushButton("Cancel")
        self.cancel_download.setStatusTip("Stop the download (what was copied stays)")
        self.cancel_download.clicked.connect(self._cancel_download)
        progress = QHBoxLayout()
        progress.addWidget(self.download_text, stretch=1)
        progress.addWidget(self.download_bar, stretch=1)
        progress.addWidget(self.cancel_download)
        self.tests_view.parentWidget().layout().insertLayout(1, progress)
        self._show_download(False)
        self.tests_view.doubleClicked.connect(self._check)

        for view in (
            self.queue_view,
            self.recordings_view,
            self.tests_view,
            self.segmentation_view,
        ):
            view.selectionModel().selectionChanged.connect(self._enable)

        context.follow_changes(self, self.reload)
        context.user_changed.connect(self._user_changed)
        self._enable()

        # Looks for a newer view while on screen (one round trip each time)
        self.poll = QTimer(self)
        self.poll.setInterval(POLL_MS)
        self.poll.timeout.connect(lambda: self.isVisible() and self.reload())
        self.poll.start()
        self.reload()

    def _hide_box(self, tip: str) -> QCheckBox:
        """A Hide done box, on, that shows the rows again as it is toggled."""
        box = QCheckBox("Hide done")
        box.setChecked(True)
        box.setStatusTip(tip)
        box.toggled.connect(lambda _: self._show_rows())

        return box

    def _table(
        self,
        name: str,
        tip: str,
        buttons: list[QPushButton] = (),
        left: None | QWidget = None,
    ) -> QTableView:
        """
        A tab named `name` with a table and `buttons` under it (and `left`,
        at their left).
        """
        box = QWidget()
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(0, 0, 0, 0)
        view = QTableView()
        view.setModel(FrameModel())
        view.setEditTriggers(QTableView.EditTrigger.NoEditTriggers)
        view.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        view.setSelectionMode(QTableView.SelectionMode.SingleSelection)
        view.setAlternatingRowColors(True)
        view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        fit_columns(view)
        sortable(view)
        keep_selection(view)
        box_layout.addWidget(view)

        if buttons:
            row = QHBoxLayout()

            if left is not None:
                row.addWidget(left)

            row.addStretch(1)

            for button in buttons:
                row.addWidget(button)

            box_layout.addLayout(row)

        index = self.tabs.addTab(box, name)
        self.tabs.setTabToolTip(index, tip)
        self.tab_names.append(name)

        return view

    def reload(self) -> None:
        """
        Show the view again: read the view file when it changed since the last
        look (one round trip when not), and the queue; then pick this user's
        rows and check the downloads here. Off the database thread, which the
        page needs only to build the view itself (see `_build_here`).
        """
        user = self.context.user
        self.loading += 1
        loading = self.loading

        if not user:
            self.who.setText("Pick a user to start")

        base = self.context.cache_base
        everyone = self.everyone.isChecked()
        main, project = self.main_folder, self.context.worker.project
        stamp, summary = self.stamp, self.summary

        def load():
            try:
                changed = os.stat(qc_path(main, project)).st_mtime != stamp
            except OSError:  # none yet
                changed = True

            read = read_qc_summary(main, project) if changed else summary
            queue = my_queue(main, project, user, everyone)
            claimed = pending_claims(main, project)

            if read is None:  # no view yet, or of another version
                return None, queue, None

            return read, queue, qc_view(read, main, user, everyone, base, claimed)

        def loaded(result):
            if loading != self.loading:  # a later reload is on its way
                return

            read, queue, view = result

            if read is None:
                self._build_here(queue, user, everyone, base)
                return

            if read is not self.summary:
                self.summary = read
                self.stamp = self._stamp()

            self._fill(view, queue, everyone, user)

        self._background(load, loaded)

    def _build_here(self, queue, user, everyone, base) -> None:
        """
        Build the view on this computer, for want of one from the cluster (none
        yet, or of another version): slow over a network, as it lists every
        test folder.
        """
        loading = self.loading
        main = self.main_folder
        self.cluster.setText("Looking at the tests on the share (this is slow)...")

        def build(db):
            summary = qc_summary(db)
            claimed = pending_claims(main, db.project)

            return summary, qc_view(summary, main, user, everyone, base, claimed)

        def built(result):
            if loading != self.loading:
                return

            self.summary, view = result
            self.stamp = None  # the cluster view is read again when it changes
            self._fill(view, queue, everyone, user)

        self.context.run(build, built, "build the QC view")

    def _stamp(self) -> None | float:
        try:
            return os.stat(
                qc_path(self.main_folder, self.context.worker.project)
            ).st_mtime
        except OSError:
            return None

    def _background(self, function, done) -> None:
        """Run `function()` on a thread of its own, then `done(result)` here."""
        job = _Job(function, self)
        self.jobs.add(job)
        self.context._busy(+1)  # counted with the database jobs (the cursor)

        def finished(result):
            try:
                done(result)
            finally:
                self.jobs.discard(job)
                self.context._busy(-1)

        def failed(message):
            self.jobs.discard(job)
            self.context._busy(-1)
            self.context.report("Load QC failed", message)

        job.result.connect(finished)
        job.failed.connect(failed)
        job.start()

    def _fill(self, view, queue, everyone, user) -> None:
        """Put one view (from `qc_view`) and the queue in the tables."""
        name, mine, missing, experiments, segmentation, (cluster, kind) = view

        if everyone:
            self.who.setText("To-do list of all users")
        elif user:
            self.who.setText(f"To-do list for {name}")

        self.cluster.setText(cluster)
        self.cluster.setStyleSheet(text_style(kind))

        self.queue = queue.reset_index(drop=True)
        self.mine = mine.reset_index(drop=True)
        self.mine["group"] = group_column(self.mine, experiments)
        self.mine_ids = [int(row_id) for _, row_id in mine.index]

        def shown(frame, columns):
            """`columns`, and whose each row is when showing all users."""
            columns = list(columns)

            if everyone:
                columns.insert(1, "user")

            return frame[columns]

        self._model(self.queue_view).set_frame(
            shown(self.queue, QUEUE_COLUMNS), self.queue["path"]
        )
        self._model(self.recordings_view).set_frame(
            shown(self.mine, ADDED_COLUMNS), mine.index
        )
        self._model(self.missing_view).set_frame(
            shown(missing, [c for c in missing.columns if c != "user"]),
            zip(missing["target_type"], missing["target_id"], missing["key"]),
        )
        self.experiments = experiments.reset_index(drop=True)
        self.segmentation = segmentation.reset_index(drop=True)
        self.everyone_shown = everyone
        self._show_rows()

        for _, row in self.experiments.iterrows():
            if str(row["folder"]) in self.windows:
                self.windows[str(row["folder"])].set_status(
                    _window_status(row), row["closed"], int(row["at"]), _left_out(row)
                )

        self._drop_stale_drafts(user or get_user())

    def _drop_stale_drafts(self, user: str) -> None:
        """
        Delete the drafts of `user` of the motion correction checks made
        before a claim the view shows as recorded since (in `since`). Those
        of the ROIs go as the segmentation rows are made.
        """
        since = {
            (int(row["group_id"]), step): claims
            for _, row in self.experiments.iterrows()
            for step, claims in zip(DRAFT_STEPS, row["since"])
        }
        cache.drop_stale_drafts(self.main_folder, user, since, self.context.cache_base)

    def _show_rows(self) -> None:
        """
        The experiments and their segmentation in their tables, the done ones
        left out if Hide done says so; then the tab counts.
        """
        experiments, segmentation = self.experiments, self.segmentation

        if self.hide_approved.isChecked():
            experiments = experiments[experiments["status"] != APPROVED]

        if self.hide_traced.isChecked():
            segmentation = segmentation[segmentation["status"] != DONE]

        self.experiments_shown = experiments.reset_index(drop=True)
        self.segmentation_shown = segmentation.reset_index(drop=True)

        for view, frame, columns in (
            (self.tests_view, self.experiments_shown, EXPERIMENT_COLUMNS),
            (self.segmentation_view, self.segmentation_shown, SEGMENTATION_COLUMNS),
        ):
            columns = list(columns)

            if self.everyone_shown:  # whose each is
                columns.insert(columns.index("path") + 1, "user")

            self._model(view).set_frame(frame[columns], frame["group_id"])

        self._count_tabs()
        self._enable()

    def _count_tabs(self) -> None:
        """Each tab's name with its row count; the first with rows shown."""
        views = (
            self.queue_view,
            self.recordings_view,
            self.missing_view,
            self.tests_view,
            self.segmentation_view,
        )
        counts = [self._model(view).rowCount() for view in views]

        for index, (name, count) in enumerate(zip(self.tab_names, counts)):
            self.tabs.setTabText(index, f"{name} ({count})" if count else name)

        if not self.tab_picked:
            self.tabs.setCurrentIndex(
                next((i for i, count in enumerate(counts) if count), 0)
            )

    def _tab_clicked(self, index: int) -> None:
        if index >= 0:
            self.tab_picked = True

    def _user_changed(self, *_) -> None:
        """
        Another user: the tables empty at once and fill with theirs, so
        nothing of the user before can be acted on in between.
        """
        self.tab_picked = False
        self._clear()
        self.reload()

    def _clear(self) -> None:
        """Every table empty, until a reload fills them."""
        self.queue = self.queue.iloc[0:0]
        self.mine = self.mine.iloc[0:0]
        self.mine_ids = []
        self.experiments = self.experiments.iloc[0:0]
        self.segmentation = self.segmentation.iloc[0:0]
        self.experiments_shown = self.experiments
        self.segmentation_shown = self.segmentation

        for view in (
            self.queue_view,
            self.recordings_view,
            self.missing_view,
            self.tests_view,
            self.segmentation_view,
        ):
            self._model(view).set_frame(pd.DataFrame())

        if self.context.user:
            self.who.setText(f"Loading the to-do list of {self.context.user}")

        self._count_tabs()
        self._enable()

    # ----------------------------------------------------------------------- #
    # Actions
    # ----------------------------------------------------------------------- #

    def _selected(self, view: QTableView, frame: pd.DataFrame) -> None | pd.Series:
        rows = view.selectionModel().selectedRows()

        if not rows or rows[0].row() >= len(frame):
            return None

        # The view may be sorted: its row is not the frame's
        return frame.iloc[self._model(view).source_row(rows[0].row())]

    def _enable(self, *_) -> None:
        queued_row = self._selected(self.queue_view, self.queue)
        state = None if queued_row is None else queued_row["state"]
        self.add_now.setEnabled(state is not None)
        self.submit_again.setEnabled(state == "failed")
        self.edit_draft.setEnabled(state is not None)

        added = self._selected(self.recordings_view, self.mine)
        self.rerun_sync.setEnabled(added is not None and added["kind"] == "experiment")

        picked = self._picked()
        busy = self.downloads is not None
        here = [row["local copy"] not in (cache.NOT_HERE, "") for _, row in picked]
        self.download.setEnabled(
            not busy and any(row["local copy"] in TO_DOWNLOAD for _, row in picked)
        )
        self.delete_local.setEnabled(not busy and any(here))

        waiting = self._not_here()
        size = sum(int(row["bytes"]) for _, row in waiting)
        plural = "experiment" if len(waiting) == 1 else "experiments"
        self.download_all.setEnabled(not busy and bool(waiting))
        self.download_all.setText(
            f"Download all ({len(waiting)} {plural}, {cache.human_size(size)})"
            if waiting
            else "Download all"
        )

        # Opened from this computer only, so a slow share is never played from
        one = len(picked) == 1 and here[0]
        tip = "" if one else " (download it first)"
        self.show_folder.setEnabled(one)
        self.show_folder.setStatusTip("Open the experiment's test folder" + tip)
        # Something to check: a finished test run, or the raw video of `full/`
        ready = one and (
            bool(len(picked[0][1]["finished"]))
            or str(Path(picked[0][1]["folder"]) / FULL_FOLDER)
            in picked[0][1]["folders"]
        )
        stopped = len(picked) == 1 and bool(picked[0][1]["stopped"])
        self.run_again.setEnabled(stopped)
        self.run_again.setStatusTip(
            "Run the stopped jobs again at the cluster's next run"
            if stopped
            else "Run stopped jobs again (none stopped)"
        )
        self.check.setEnabled(ready)
        self.check.setStatusTip(
            "Open the raw check, tests and final check"
            + (tip or ("" if ready else " (once Prepare finished)"))
        )
        row = self._selected(self.segmentation_view, self.segmentation_shown)
        self.curate.setEnabled(row is not None and bool(row["curatable"]))

    def _local(self, row: pd.Series) -> Path:
        return cache.local_folder(
            self.main_folder, row["folder"], self.context.cache_base
        )

    def _show_folder(self) -> None:
        picked = self._picked()

        if len(picked) != 1:
            return

        folder = self._local(picked[0][1])

        if not folder.is_dir():
            self.context.status.emit(f"{picked[0][0]} is not downloaded yet")
        elif not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self.context.status.emit(f"Could not open {folder}")

    def _check(self, *_) -> None:
        """Open the window of the selected experiment, from its local copy."""
        picked = self._picked()

        if len(picked) != 1 or not self.check.isEnabled():
            return

        label, row = picked[0]
        key = str(row["folder"])

        if key in self.windows:
            self.windows[key].raise_()
            self.windows[key].activateWindow()
            return

        base = self.context.cache_base
        runs = [
            replace(run, folder=cache.local_folder(self.main_folder, run.folder, base))
            for run in row["finished"]
        ]
        group_id, user = int(row["group_id"]), self.context.user or get_user()
        drafts = {}

        for step, (name, since) in enumerate(zip(DRAFT_STEPS, row["since"])):
            path = cache.draft_path(self.main_folder, group_id, name, user, base)
            found = cache.read_draft(path, CHECK_DRAFT_VERSION, since)

            if found is not None:
                drafts[step] = found

        window = McorWindow(
            label,
            group_id,
            self._local(row),
            runs,
            self.context.status.emit,
            pick=lambda run, aside: self._pick(key, run, aside),
            check_raw=lambda excluded: self._check_raw(key, excluded),
            excluded=row["excluded"],
            approve=lambda excluded: self._approve(key, excluded),
            why_closed=row["closed"],
            at=int(row["at"]),
            saved_folder=saved_folder(self.main_folder, row["path"]),
            drafts=drafts,
            keep=lambda step, draft: self._keep(group_id, user, step, draft),
            left_out=_left_out(row),
        )
        window.set_status(_window_status(row))
        self._open(window, group_id, self.windows, key)

    def _open(self, window: QcWindow, group_id: int, opened: dict, key) -> None:
        """
        Show `window`, of group `group_id`, kept in `opened` as `key` until it
        closes. The notes of the group come once read, with no wait for them,
        and again when something is written here.
        """
        window.closed.connect(lambda: opened.pop(key, None))
        opened[key] = window
        window.show()

        def read():
            self.context.run(
                lambda db: read_notes(db, group_id),
                window.show_notes,
                "read notes",
                owner=window,
            )

        self.context.follow_changes(window, read)
        read()

    def _keep(self, group_id: int, user: str, step: int, draft: dict) -> None:
        """
        Keep the `draft` of `user` for `step` of the motion correction window
        of group `group_id`, as made after the claims recorded now.
        """
        rows = self.experiments[self.experiments["group_id"] == group_id]

        if rows.empty:  # another user picked since
            return

        path = cache.draft_path(
            self.main_folder, group_id, DRAFT_STEPS[step], user, self.context.cache_base
        )
        self._write_draft(path, CHECK_DRAFT_VERSION, rows.iloc[0]["since"][step], draft)

    def _write_draft(self, path: Path, version: int, since, draft: dict) -> None:
        """Keep `draft` at `path` (see `cache.write_draft`), or say why not."""
        try:
            cache.write_draft(path, version, since, draft)
        except OSError as error:
            self.context.status.emit(f"Could not keep the draft here: {error}")

    def _curate(self, *_) -> None:
        """
        Open the ROI curation window of the experiment selected in the
        segmentation tab, on the candidates and mean image on the share, with
        the draft of this user kept here (`cache.draft_path`), and its traces
        from the share too, on their page: shown first once there are traces
        to check or checked, and with a way to mark them as checked while they
        wait for it.
        """
        row = self._selected(self.segmentation_view, self.segmentation_shown)

        if row is None or not self.curate.isEnabled():
            return

        label, group_id = str(row["path"]), int(row["group_id"])

        if group_id in self.curations:
            self.curations[group_id].raise_()
            self.curations[group_id].activateWindow()
            return

        first = str(row["path"]).split(", ")[0]
        mean, candidates = group_files(self.main_folder, first, group_id)
        base = self.context.cache_base
        here = cache.local_folder(self.main_folder, candidates.parent, base)
        user = self.context.user or get_user()
        draft = cache.draft_path(self.main_folder, group_id, "rois", user, base)
        since = row["since"]

        # A draft beside the copy of the candidates goes with the others
        if since is not None:
            cache.move_draft(here / draft_name(group_id, user), draft, since)

        # Made while the latest ROIs are being recorded, a draft follows none
        # (deleted once they are)
        noted = [None] if since is None else since
        window = CurationWindow(
            label,
            group_id,
            mean,
            candidates,
            submit=lambda curated, counts: self._submit_rois(
                group_id, label, curated, counts
            ),
            main_folder=self.main_folder,
            project=self.context.worker.project,
            check_traces=(
                (lambda path: self._check_traces(row, path))
                if row["checkable"]
                else None
            ),
            first_step=TRACES_STEP if row["traced"] else CURATE_STEP,
            draft=cache.read_draft(draft, DRAFT_VERSION, since),
            keep=lambda content: self._write_draft(
                draft, DRAFT_VERSION, noted, content
            ),
        )
        self._open(window, group_id, self.curations, group_id)

    def _submit_rois(
        self, group_id: int, label: str, curated: Curated, counts: list[str]
    ) -> None:
        """
        Once confirmed, with the `counts` listed, submit the ROIs `curated` in
        the window of group `group_id`: a new file beside its candidates, then
        a claim of it for the user (the cluster records it with
        `Group.import_mask`, then extracts the traces of the ROIs). The window
        closes once claimed.
        """
        window = self.curations.get(group_id)

        if window is None:
            return

        # A list, so a count too long for the box wraps under its own text,
        # and only after a comma (the spaces of each part do not break)
        listed = "".join(
            f"<li>{re.sub(r'(?<!,) ', '&nbsp;', escape(line))}</li>" for line in counts
        )

        if not self.context.confirm(
            "Submit ROIs",
            f"<p>Submit ROIs of {escape(label)}?</p><ul>{listed}</ul>"
            "<p>Cluster will record them and extract traces.</p>",
            "Submit",
            parent=window,
        ):
            return

        main, project = self.main_folder, self.context.worker.project
        user = self.context.user or get_user()
        now = datetime.now()
        path = window.candidates.parent / curated_name(group_id, user, now)
        about = {
            "group_id": group_id,
            "user": user,
            "submitted_at": now.isoformat(timespec="seconds"),
            "counts": counts,
            "candidates_path": window.candidates.relative_to(main).as_posix(),
            "mean_path": window.mean.relative_to(main).as_posix(),
            "edits_version": DRAFT_VERSION,
        }

        def make():
            try:
                with atomic_write(path) as hidden:
                    curated.write(hidden, **about)
            except OSError as error:
                return f"Could not create {path.name}: {error}"

            try:
                claim(
                    main,
                    project,
                    group_id,
                    "rois",
                    user,
                    path=path.relative_to(main).as_posix(),
                    candidates=curated.candidates,
                    rois=len(curated.table),
                )
            except ClaimTaken as taken:
                # It will never be recorded, so no window should start from it
                path.unlink(missing_ok=True)

                return (
                    f"The ROI submission of {label}: {taken}, and the cluster "
                    "has not recorded it yet."
                )

            return None

        def made(problem):
            if problem is not None:
                box = QMessageBox(
                    QMessageBox.Icon.Warning, "Submit ROIs", problem, parent=window
                )
                box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
                box.open()
                return

            window.close()
            self.context.status.emit(
                f"ROIs of {label} submitted ({len(curated.table)} kept); the "
                "cluster records them at its next run"
            )
            self.reload()

        self._background(make, made)

    def _check_traces(self, row: pd.Series, path: Path) -> None:
        """
        Once confirmed, claim the check of the traces in the file `path`, of
        the experiment in the segmentation `row` (the cluster records it as
        `Group.check_traces`, unless newer traces were saved since). The
        window closes once claimed.
        """
        group_id = int(row["group_id"])
        window = self.curations.get(group_id)

        if window is None:
            return

        if not self.context.confirm(
            "Check traces",
            f"Mark the traces of {row['path']} as checked?",
            "Mark checked",
            parent=window,
        ):
            return

        def checked():
            window.close()
            self.context.status.emit(
                f"Traces of {row['path']} checked; the cluster records it at "
                "its next run"
            )

        relative = Path(path).relative_to(self.main_folder).as_posix()
        self._claim(row, "traces", checked, window, path=relative)

    def _approve(self, key: str, excluded: list[int]) -> None:
        """
        Once confirmed, claim the approval of the motion corrected files of
        the experiment with tests in `key`, leaving out `excluded` (the
        cluster records it as `approve_mcor_files`), then delete its local
        copy: its checking is done.
        """
        window = self.windows.get(key)
        rows = self.experiments[self.experiments["folder"] == key]

        if window is None or rows.empty:
            return

        row = rows.iloc[0]
        listed = ", ".join(str(acq_id) for acq_id in excluded)
        leaving = (
            f"leaving out acquisitions {listed}" if listed else "every acquisition"
        )

        if not row["checked"]:
            leaving += " (the raw check is not finished)"

        if not self.context.confirm(
            "Approve",
            f"Approve the motion correction of {row['path']}, {leaving}?\n\n"
            "Its local copy is deleted from this computer.",
            "Approve",
            parent=window,
        ):
            return

        folders = list(row["folders"])

        def approved():
            window.close()  # its videos are about to go
            freed = sum(
                cache.delete(self.main_folder, folder, self.context.cache_base)
                for folder in folders
            )
            self.context.status.emit(
                f"{row['path']} approved; local copy deleted "
                f"({cache.human_size(freed)} freed)"
            )
            self.context.cache_changed.emit()

        self._claim(row, "approve", approved, window, excluded=list(excluded))

    def _run_again(self) -> None:
        """
        Once confirmed, claim running the selected experiment's stopped jobs
        again (the cluster records it as `Group.run_again`).
        """
        picked = self._picked()

        if len(picked) != 1 or not picked[0][1]["stopped"]:
            return

        label, row = picked[0]
        stopped = row["stopped"]
        listed = ", ".join(name for _, name in stopped)

        if not self.context.confirm(
            "Run again",
            f"Run again the stopped jobs of {label}: {listed}?",
            "Run again",
        ):
            return

        def asked():
            self.context.status.emit(
                f"{label}: {listed} will run again at the cluster's next run"
            )

        self._claim(row, "again", asked, runs=[job for job, _ in stopped])

    def _check_raw(self, key: str, excluded: list[int]) -> None:
        """
        Once confirmed, claim the raw check of the experiment with tests in
        `key`, leaving out the acquisitions `excluded` (the cluster records it
        as `Group.check_raw`).
        """
        window = self.windows.get(key)
        rows = self.experiments[self.experiments["folder"] == key]

        if window is None or rows.empty:
            return

        row = rows.iloc[0]
        listed = ", ".join(str(acq_id) for acq_id in excluded)
        leaving = (
            f"excluding acquisitions {listed}"
            if listed
            else "keeping every acquisition"
        )

        if not self.context.confirm(
            "Finished raw check",
            f"Finish the raw check of {row['path']}, {leaving}?",
            "Finish",
            parent=window,
        ):
            return

        # The reload after it moves the window on to the tests, once open
        def checked():
            self.context.status.emit(
                f"Raw check of {row['path']} done"
                + (f" ({len(excluded)} excluded)" if excluded else "")
            )

        self._claim(row, "raw", checked, window, excluded=sorted(set(excluded)))

    def _pick(self, key: str, run: str, aside: list[str] = ()) -> None:
        """
        Once confirmed, claim the pick of test `run` to correct every
        acquisition of the experiment with tests in `key`, with the runs set
        `aside`, first to last (the cluster records it with
        `cluster.pick_candidate`).
        """
        window = self.windows.get(key)
        rows = self.experiments[self.experiments["folder"] == key]

        if window is None or rows.empty:
            return

        row = rows.iloc[0]
        found = [r for r in row["finished"] if r.name == run]

        if not found:
            return

        folder = found[0].folder

        def warn(text: str) -> None:
            box = QMessageBox(
                QMessageBox.Icon.Warning, "Pick candidate", text, parent=window
            )
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            box.open()

        if row["correcting"]:
            warn(
                f"The last motion correction of every acquisition of {row['path']} "
                "has not finished yet; pick again once it has."
            )
            return

        if not self.context.confirm(
            "Pick candidate",
            f"Are you sure you want to pick {run}?\n\nEvery acquisition the raw "
            "check kept is corrected with it, replacing any corrected files.",
            "Pick",
            parent=window,
        ):
            return

        def picked():
            self.context.status.emit(
                f"{row['path']} will be corrected with {run} at the next cluster run"
            )
            box = QMessageBox(
                QMessageBox.Icon.Information,
                "Pick candidate",
                f"Sent to the cluster: {row['path']}, corrected with "
                f"{run}'s settings.\n\nCheck back later for the final check.",
                parent=window,
            )
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            box.open()

        self._claim(
            row,
            "pick",
            picked,
            window,
            run=run,
            folder=Path(folder).relative_to(self.main_folder).as_posix(),
            set_aside=list(aside),
        )

    def _claim(self, row, step: str, done, window=None, **details) -> None:
        """
        Claim `step` of the experiment in `row` (`odyn.claims`) for the user,
        with `details` for the cluster to record it, then `done()`. Someone
        else claiming it first is said over `window`.
        """
        main, project = self.main_folder, self.context.worker.project
        user = self.context.user or get_user()
        group_id = int(row["group_id"])

        def make():
            try:
                claim(main, project, group_id, step, user, **details)
            except ClaimTaken as taken:
                return str(taken)

            return None

        def made(taken):
            if taken is not None:
                box = QMessageBox(
                    QMessageBox.Icon.Warning,
                    STEPS[step].capitalize(),
                    f"The {STEPS[step]} of {row['path']}: {taken}, and the "
                    "cluster has not recorded it yet.",
                    parent=window or self,
                )
                box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
                box.open()
                return

            done()
            self.reload()

        self._background(make, made)

    def _picked(self) -> list[tuple[str, pd.Series]]:
        """The selected experiments, as `(what to call it, row)`, in view order."""
        model = self._model(self.tests_view)
        rows = sorted(i.row() for i in self.tests_view.selectionModel().selectedRows())
        shown = self.experiments_shown

        return [
            (str(row["path"]), row)
            for row in (shown.iloc[model.source_row(r)] for r in rows if r < len(shown))
        ]

    def _not_here(self) -> list[tuple[str, pd.Series]]:
        """
        The experiments shown with files not downloaded (or changed since).
        """
        return [
            (str(row["path"]), row)
            for _, row in self.experiments_shown.iterrows()
            if row["local copy"] in TO_DOWNLOAD
        ]

    def _download(self, picked: list[tuple[str, pd.Series]]) -> None:
        experiments = [
            (label, [Path(folder) for folder in row["folders"]])
            for label, row in picked
            if row["local copy"] in TO_DOWNLOAD
        ]

        if not experiments or self.downloads is not None:
            return

        self.downloads = Downloads(
            self.main_folder, experiments, self.context.cache_base
        )
        self.downloads.progress.connect(self._download_progress)
        self.downloads.done.connect(self._downloaded)
        self.download_bar.setValue(0)
        self.download_text.setText("Looking at what to download...")
        self._show_download(True)
        self.downloads.start()
        self._enable()

    def _show_download(self, shown: bool) -> None:
        for widget in (self.download_bar, self.download_text, self.cancel_download):
            widget.setVisible(shown)

    def _download_progress(self, done: int, total: int, text: str) -> None:
        self.download_bar.setValue(int(1000 * done / total) if total else 1000)
        self.download_text.setText(text)

    def _cancel_download(self) -> None:
        if self.downloads is not None:
            self.downloads.requestInterruption()
            self.download_text.setText("Stopping the download...")

    def _downloaded(self, count: int, problem: str) -> None:
        if self.downloads is not None:
            self.downloads.wait()
            self.downloads.deleteLater()
            self.downloads = None

        self._show_download(False)
        plural = "" if count == 1 else "s"

        if problem == CANCELLED:
            self.context.status.emit(
                f"Download cancelled ({count} experiment{plural} downloaded)"
            )
        else:
            self.context.status.emit(
                f"Downloaded {count} experiment{plural}"
                + (f"; stopped at {problem}" if problem else "")
            )
        self.context.cache_changed.emit()
        self.reload()

    def _delete_local(self) -> None:
        picked = self._picked()

        for _, row in picked:
            window = self.windows.get(str(row["folder"]))

            if window is not None:
                window.close()  # its videos are about to go

        freed = sum(
            cache.delete(self.main_folder, folder, self.context.cache_base)
            for _, row in picked
            for folder in row["folders"]
        )
        self.context.status.emit(
            f"Deleted the local copy ({cache.human_size(freed)} freed)"
        )
        self.context.cache_changed.emit()
        self.reload()

    def close_down(self) -> None:
        """
        Close the experiments' windows and stop a download (after the file it
        is on), before the app closes.
        """
        for window in [*self.windows.values(), *self.curations.values()]:
            window.close()

        self.poll.stop()

        for job in list(self.jobs):
            job.wait()

        if self.downloads is not None:
            self.downloads.requestInterruption()
            self.downloads.wait()

    def _add_now(self) -> None:
        row = self._selected(self.queue_view, self.queue)

        if row is not None:
            self._queue_action(
                lambda: add_now(Path(row["path"])),
                f"{row['session']} will be added at the cluster's next run",
            )

    def _submit_again(self) -> None:
        row = self._selected(self.queue_view, self.queue)

        if row is not None:
            self._queue_action(
                lambda: submit_again(Path(row["path"])),
                f"{row['session']} will be looked at again at the cluster's next run",
            )

    def _edit_draft(self) -> None:
        row = self._selected(self.queue_view, self.queue)

        if row is None or not self.context.confirm(
            "Edit draft",
            f"Take {row['session']} back from the cluster to edit it? Submit it "
            "again when it is ready",
            "Edit draft",
        ):
            return

        def done(local):
            self.context.status.emit(f"{row['session']} is back among the drafts")
            self.restored.emit(local)
            self.reload()

        drafts = self.context.drafts
        self.context.run(
            lambda db: take_back(Path(row["path"]), drafts), done, "edit draft"
        )

    def _rerun_sync(self) -> None:
        row = self._selected(self.recordings_view, self.mine)

        if row is None or row["kind"] != "experiment":
            return

        exp_id = self.mine_ids[int(row.name)]
        user, path = self.context.user, row["path"]

        def ask(db):
            send_request(
                db.main_folder,
                "process_sync",
                project=db.project,
                user=user,
                exp_id=exp_id,
            )

        self.context.run(
            ask,
            lambda _: self.context.status.emit(
                f"The sync file of {path} will be processed again at the cluster's "
                "next run"
            ),
            "rerun sync",
        )

    def _queue_action(self, action, message: str) -> None:
        def done(_):
            self.context.status.emit(message)
            self.reload()

        self.context.run(lambda db: action(), done, "submission")

    @staticmethod
    def _model(view: QTableView) -> FrameModel:
        model = view.model()
        assert isinstance(model, FrameModel)

        return model


def _left_out(row: pd.Series) -> list[int]:
    """
    The acquisitions the tests leave out: those the raw check excluded, once
    recorded or claimed.
    """
    return list(row["excluded"]) if row["checked"] else []


def _window_status(row: pd.Series) -> str:
    """
    The experiment status for its window, with how many acquisitions the
    raw check excluded.
    """
    count = len(row["excluded"]) if row["checked"] else 0

    return row["status"] + (f"; raw check: {count} excluded" if count else "")
