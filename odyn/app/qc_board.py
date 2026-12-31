"""
The QC of the experiments, behind the pages that show it: how far each one is,
and what can be done about it.

`QcBoard` reads the QC view (`odyn.qc`) again as the cluster writes a new one,
and has the rows of every user in it (`qc_rows`). It downloads the test files of
an experiment to this computer (`cache`) and opens its windows: the one of its
motion correction (`mcor_window`) from there, as a video played from the share
is slow, and the one of its ROIs and traces (`curation_window`) on the share (a
few files, not videos). Nothing is downloaded unless asked. What is decided in
the windows is claimed, for the cluster to record (`odyn.claims`), and so is
running stopped jobs again.

What a person does in a check and has not claimed yet is kept on this computer
as a draft of the step, for each user (`cache.draft_path`): written from the
windows, read when they open, and deleted once the cluster records a claim of
the step (`cache.drop_stale_drafts`, at each reload). The notes written there go
straight to the database.
"""

from __future__ import annotations

import os
import re

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import replace
from datetime import datetime
from functools import partial
from html import escape
from pathlib import Path

import pandas as pd

from PySide6.QtCore import QObject, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox, QWidget

from ..browse import Pipeline, pipelines, tiffs, waiting
from ..claims import STEPS, ClaimTaken, claim, pending_claims
from ..cluster import FINAL_STEP, PREPARE_STEP, SWEEP_STEP, send_request
from ..drafts.submissions import add_now, submit_again, take_back
from ..groups import FULL_FOLDER
from ..qc import cluster_line, qc_path, qc_summary, read_qc_summary
from ..segmentation import Curated, curated_name, group_files
from ..shared import atomic_write
from ..steps import RUNNING
from ..utils import get_user
from . import cache
from .context import Context
from .curation_window import (
    CURATE_STEP,
    DRAFT_VERSION,
    TRACES_STEP,
    CurationWindow,
    draft_name,
)
from .downloads import CANCELLED, Downloads
from .mcor_window import DRAFT_VERSION as CHECK_DRAFT_VERSION
from .mcor_window import McorWindow
from .notes import keep_note, read_notes
from .offers import FILES, Offer
from .qc_rows import (
    DRAFT_STEPS,
    EXPERIMENT_COLUMNS,
    QUEUE_COLUMNS,
    SEGMENTATION_COLUMNS,
    TO_DOWNLOAD,
    ToDo,
    files_here,
    left_out,
    my_queue,
    qc_view,
    saved_folder,
    submitted,
    to_do,
    window_status,
)
from .qc_window import QcWindow

NEXT_RUN = ", at the next run of the cluster"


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


def _worked_out(
    summary: dict,
    queue: pd.DataFrame,
    main_folder: Path,
    project: None | str,
    user: None | str,
    base: Path,
) -> tuple:
    """
    What the QC view `summary` says with the decisions not recorded yet, the
    sessions submitted and what this computer has: the pipelines, the rows of
    both parts by group, and the list. Off the main thread.
    """
    steps = pipelines(summary, pending_claims(main_folder, project))
    steps |= {row["path"]: submitted(row) for row in queue.to_dict("records")}
    view = qc_view(summary, steps, main_folder, user, base)
    rows = [some.set_axis(list(some["group_id"])) for some in view]

    return steps, *rows, to_do(summary, steps, *rows, queue)


class QcBoard(QObject):
    """
    The rows of the QC view, and what can be done with an experiment, by the id
    of its group. It is recorded as done by the current user, whoever added the
    experiment.

    - `loaded` fires once the rows were read again, or what can be done with
    them changed, and `building` with what to say while they are worked out
    here, which is slow;
    - `downloading` says how far a download is, of 1000 and in words, and
    `downloaded` fires as it ends;
    - `restored` gives the path of a draft taken back from the cluster, now
    among those of this computer.
    """

    loaded = Signal()
    building = Signal(str)
    downloading = Signal(int, str)
    downloaded = Signal()
    restored = Signal(object)

    def __init__(self, context: Context, parent=None):
        super().__init__(parent)
        self.context = context
        # As the database has it
        self.main_folder = Path(context.main_folder).resolve()
        # What `qc_rows` has: by group, both, and by path
        self.experiments = pd.DataFrame(columns=EXPERIMENT_COLUMNS)
        self.segmentation = pd.DataFrame(columns=SEGMENTATION_COLUMNS)
        self.queue = pd.DataFrame(columns=QUEUE_COLUMNS)
        self.to_do: list[ToDo] = []
        self.pipelines: dict[str, Pipeline] = {}  # how far each is, by path
        self.cluster = ("", "computed")  # when it last ran (`qc.cluster_line`)
        self.summary: None | dict = None  # the QC view last read
        self.stamp: None | float = None  # its file time, then
        self.loading = 0  # the latest reload: an older one's rows are dropped
        self.jobs: set[_Job] = set()  # off the main and the database threads
        self.downloads: None | Downloads = None
        self.windows: dict[int, McorWindow] = {}  # open, by group
        self.curations: dict[int, CurationWindow] = {}  # the same
        # Each user has drafts of their own
        context.user_changed.connect(lambda _: self.reload())

    # ----------------------------------------------------------------------- #
    # Reading the view
    # ----------------------------------------------------------------------- #

    def reload(self, build: bool = True) -> None:
        """
        Read the view file when it changed since the last look (one round trip
        when not), and the queue, and check the downloads here. Off the database
        thread, which is needed only to build the view itself (see
        `_build_here`), and not without `build`: the last one stays.
        """
        self.loading += 1
        loading = self.loading
        user, base = self.context.user, self.context.cache_base
        main, project = self.main_folder, self.context.worker.project
        stamp, summary = self.stamp, self.summary

        def load():
            try:
                changed = os.stat(qc_path(main, project)).st_mtime != stamp
            except OSError:  # none yet
                changed = True

            read = read_qc_summary(main, project) if changed else summary
            queue = my_queue(main, project)

            if not build:
                read = read or summary

            if read is None:  # no view yet, or of another version
                return None, queue, ()

            return read, queue, _worked_out(read, queue, main, project, user, base)

        def loaded(result):
            if loading != self.loading:  # a later reload is on its way
                return

            read, queue, rows = result

            if read is None:
                if build:
                    self._build_here(queue)

                return

            if read is not self.summary:
                self.summary = read
                self.stamp = self._stamp()

            self._fill(queue, *rows)

        self._background(load, loaded)

    def _build_here(self, queue: pd.DataFrame) -> None:
        """
        Build the view on this computer, for want of one from the cluster (none
        yet, or of another version): slow over a network, as it lists every
        test folder.
        """
        loading = self.loading
        main = self.main_folder
        user, base = self.context.user, self.context.cache_base
        self.building.emit("Looking at the tests on the share (this is slow)...")

        def build(db):
            summary = qc_summary(db)

            return summary, _worked_out(summary, queue, main, db.project, user, base)

        def built(result):
            if loading != self.loading:
                return

            self.summary, rows = result
            self.stamp = None  # the cluster view is read again when it changes
            self._fill(queue, *rows)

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

    def _fill(self, queue, steps, experiments, segmentation, listed) -> None:
        """Take the rows of a view, and show them in the windows open."""
        self.queue, self.pipelines, self.to_do = queue, steps, listed
        self.experiments, self.segmentation = experiments, segmentation
        self.cluster = cluster_line(self.summary)

        for group_id, window in self.windows.items():
            if group_id in self.experiments.index:
                row = self.experiments.loc[group_id]
                window.set_status(
                    window_status(row), row["closed"], int(row["at"]), left_out(row)
                )

        self._drop_stale_drafts()
        self.loaded.emit()

    def _drop_stale_drafts(self) -> None:
        """
        Delete the drafts of this user of the motion correction checks made
        before a claim the view shows as recorded since (in `since`). Those
        of the ROIs go as the segmentation rows are made.
        """
        since = {
            (int(group_id), step): claims
            for group_id, row in self.experiments.iterrows()
            for step, claims in zip(DRAFT_STEPS, row["since"])
        }
        user = self.context.user or get_user()
        cache.drop_stale_drafts(self.main_folder, user, since, self.context.cache_base)

    def close_down(self) -> None:
        """
        Close the experiments' windows and stop a download (after the file it
        is on), before the app closes.
        """
        for window in [*self.windows.values(), *self.curations.values()]:
            window.close()

        for job in list(self.jobs):
            job.wait()

        if self.downloads is not None:
            self.downloads.requestInterruption()
            self.downloads.wait()

    # ----------------------------------------------------------------------- #
    # What can be done
    # ----------------------------------------------------------------------- #

    def offers(self, path: str) -> dict[str, list[Offer]]:
        """
        What can be done now with the experiment in `path`, by the step it is
        for, and with its files on this computer (`FILES`). A step to do has a
        word on its first button.
        """
        found: dict[str, list[Offer]] = defaultdict(list)

        for _, row in self.queue[self.queue["path"] == path].iterrows():
            found["added"] = self._offers_on(row)

        if path not in self.pipelines:
            return found

        pipeline = self.pipelines[path]
        group_id, exp_id = pipeline.group_id, pipeline.exp_id
        to_do = [one.step for one in waiting(pipeline) if one.state != RUNNING]

        def offer(step: str, icon: str, tip: str, do: Callable, word: str = "") -> None:
            text = word if step in to_do and not found[step] else ""
            found[step].append(Offer(icon, tip, do, text))

        if exp_id is not None:
            tip = f"Process its sync file again{NEXT_RUN}"
            again = partial(self.rerun_sync, exp_id, path)
            offer("sync", "again", tip, again, "Run again")

        if group_id is None:
            return found

        row = self.experiments.loc[group_id]
        here = row["local copy"] not in (cache.NOT_HERE, "")

        # Its windows. The first opens from this computer only, so a slow share
        # is never played from, and once there is something to see
        step = DRAFT_STEPS[int(row["at"])]
        ready = (
            row["finished"] or str(Path(row["folder"]) / FULL_FOLDER) in row["folders"]
        )

        if here and ready:
            tip = "Open its raw check, tests and final check"
            offer(step, "window", tip, lambda: self.open_checks(group_id), "Open")

        if row["local copy"] in TO_DOWNLOAD and self.downloads is None:
            tip = f"Download {cache.human_size(row['missing'])} to this computer"
            offer(step, "download", tip, lambda: self.download([group_id]), "Download")

        if group_id in self.segmentation.index:
            rois = self.segmentation.loc[group_id]

            if rois["curatable"]:
                step = "checked" if rois["traced"] else "rois"
                tip = "Open its ROIs and their traces"
                offer(step, "window", tip, lambda: self.curate(group_id), "Open")

        # Its jobs, unless they are about to run again
        jobs: dict[str, list[tuple[str, str]]] = defaultdict(list)

        for job, run in row["stopped"]:
            step = job if job in (PREPARE_STEP, FINAL_STEP) else SWEEP_STEP
            jobs[step].append((job, run))

        if pipeline.claimed.get("again", {"failed": "none"}).get("failed"):
            for step, stopped in jobs.items():
                names = ", ".join(run for _, run in stopped)
                tip = f"Run {names} again{NEXT_RUN}"
                again = partial(self.run_again, group_id, stopped)
                offer(step, "again", tip, again, "Run again")

        # Its files
        if here and self.downloads is None:
            tip = "Open the folder of its files on this computer"
            offer(FILES, "folder", tip, lambda: self.show_folder(group_id))
            size = cache.human_size(row["bytes"])
            tip = f"Delete its files from this computer, not the server ({size})"
            offer(FILES, "remove", tip, lambda: self.delete_local([group_id]))

        return found

    def _offers_on(self, row: pd.Series) -> list[Offer]:
        """What can be done with a session submitted, a row of the `queue`."""
        tip = "Look at it again, once what stopped it is fixed"
        again = Offer("again", tip, partial(self.submit_again, row), "Submit again")
        tip = f"Add it{NEXT_RUN}, without waiting for its TIFFs"
        now = Offer("now", tip, partial(self.add_now, row), "Add now")
        tip = "Take it back from the cluster to edit it here"
        edit = Offer("edit", tip, partial(self.edit_draft, row))

        if row["state"] == "failed":
            return [again, now._replace(text=""), edit]

        return [now, edit]

    def download_of(self, paths: Iterable[str]) -> None | Offer:
        """Downloading what these experiments do not have here, if any."""
        rows = self._rows(paths)
        rows = rows[rows["local copy"].isin(TO_DOWNLOAD)]

        if rows.empty or self.downloads is not None:  # one at a time
            return None

        text = f"Download {len(rows)} ({cache.human_size(rows['missing'].sum())})"
        tip = "Download their files to this computer"

        return Offer("download", tip, partial(self.download, list(rows.index)), text)

    def delete_of(self, paths: Iterable[str]) -> None | Offer:
        """Deleting what these experiments have here, if anything."""
        rows = self._rows(paths)
        rows = rows[~rows["local copy"].isin((cache.NOT_HERE, ""))]

        if rows.empty or self.downloads is not None:
            return None

        copies = "local copy" if len(rows) == 1 else "local copies"
        size = cache.human_size(rows["bytes"].sum())
        text = f"Delete {len(rows)} {copies} ({size})"
        tip = "Delete their files from this computer, not the server"

        return Offer("remove", tip, partial(self.delete_local, list(rows.index)), text)

    def _rows(self, paths: Iterable[str]) -> pd.DataFrame:
        """The rows of some experiments, each group once."""
        known = [self.pipelines[path] for path in paths if path in self.pipelines]
        groups = {one.group_id for one in known}

        return self.experiments[self.experiments.index.isin(groups)]

    # ----------------------------------------------------------------------- #
    # The copies on this computer
    # ----------------------------------------------------------------------- #

    def files(self, path: str) -> str:
        """What the experiment in `path` has here, blank for nothing."""
        group_id = self.pipelines[path].group_id if path in self.pipelines else None

        if group_id is None:
            return ""

        row = self.experiments.loc[group_id]

        return "" if row["local copy"] == cache.NOT_HERE else files_here(row)

    def _local(self, row: pd.Series) -> Path:
        return cache.local_folder(
            self.main_folder, row["folder"], self.context.cache_base
        )

    def show_folder(self, group_id: int) -> None:
        """Open the local copy of an experiment."""
        row = self.experiments.loc[group_id]
        folder = self._local(row)

        if not folder.is_dir():
            self.context.status.emit(f"{row['path']} is not downloaded yet")
        elif not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self.context.status.emit(f"Could not open {folder}")

    def download(self, group_ids: Iterable[int]) -> None:
        """
        Copy the test files of these experiments here, those not here or changed
        since, one download at a time.
        """
        rows = [self.experiments.loc[group_id] for group_id in group_ids]
        experiments = [
            (str(row["path"]), [Path(folder) for folder in row["folders"]])
            for row in rows
            if row["local copy"] in TO_DOWNLOAD
        ]

        if not experiments or self.downloads is not None:
            return

        self.downloads = Downloads(
            self.main_folder, experiments, self.context.cache_base
        )
        self.downloads.progress.connect(self._download_progress)
        self.downloads.done.connect(self._downloaded)
        self.downloading.emit(0, "Looking at what to download...")
        self.downloads.start()
        self.loaded.emit()  # no other can start

    def _download_progress(self, done: int, total: int, text: str) -> None:
        self.downloading.emit(int(1000 * done / total) if total else 1000, text)

    def cancel_download(self) -> None:
        if self.downloads is not None:
            self.downloads.requestInterruption()

    def _downloaded(self, count: int, problem: str) -> None:
        if self.downloads is not None:
            self.downloads.wait()
            self.downloads.deleteLater()
            self.downloads = None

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
        self.downloaded.emit()
        self.context.cache_changed.emit()
        self.reload()

    def delete_local(self, group_ids: Iterable[int]) -> None:
        """Delete the local copies of these experiments."""
        freed = 0

        for group_id in group_ids:
            if group_id in self.windows:
                self.windows[group_id].close()  # its videos are about to go

            freed += self._delete(self.experiments.loc[group_id])

        self.context.status.emit(
            f"Deleted the local copy ({cache.human_size(freed)} freed)"
        )
        self.context.cache_changed.emit()
        self.reload()

    def _delete(self, row: pd.Series) -> int:
        """Delete the local copy of an experiment, and say how large it was."""
        return sum(
            cache.delete(self.main_folder, folder, self.context.cache_base)
            for folder in row["folders"]
        )

    # ----------------------------------------------------------------------- #
    # The windows
    # ----------------------------------------------------------------------- #

    def open_checks(self, group_id: int) -> None:
        """
        Open the window of the motion correction of an experiment, from its
        local copy, on the step to do.
        """
        if group_id in self.windows:
            self.windows[group_id].raise_()
            self.windows[group_id].activateWindow()
            return

        row = self.experiments.loc[group_id]
        base = self.context.cache_base
        runs = [
            replace(run, folder=cache.local_folder(self.main_folder, run.folder, base))
            for run in row["finished"]
        ]
        user = self.context.user or get_user()
        drafts = {}

        for step, (name, since) in enumerate(zip(DRAFT_STEPS, row["since"])):
            path = cache.draft_path(self.main_folder, group_id, name, user, base)
            found = cache.read_draft(path, CHECK_DRAFT_VERSION, since)

            if found is not None:
                drafts[step] = found

        def on_it(decide):
            """`decide` on the experiment as it is by then."""
            return lambda *args: decide(window, self.experiments.loc[group_id], *args)

        window = McorWindow(
            str(row["path"]),
            group_id,
            self._local(row),
            runs,
            self.context.status.emit,
            pick=on_it(self._pick),
            check_raw=on_it(self._check_raw),
            excluded=row["excluded"],
            approve=on_it(self._approve),
            why_closed=row["closed"],
            at=int(row["at"]),
            saved_folder=saved_folder(self.main_folder, row["path"]),
            drafts=drafts,
            keep=lambda step, draft: self._keep(group_id, user, step, draft),
            left_out=left_out(row),
        )
        window.set_status(window_status(row))
        self._open(window, group_id, self.windows)
        self.context.run(
            lambda db: tiffs(db, group_id),
            window.show_tiffs,
            "read the TIFF numbers",
            owner=window,
            one_lock=True,
        )

    def curate(self, group_id: int) -> None:
        """
        Open the ROI curation window of an experiment, on the candidates and
        mean image on the share, with the draft of this user kept here
        (`cache.draft_path`), and its traces from the share too, on their page:
        shown first once there are traces to check or checked, and with a way to
        mark them as checked while they wait for it.
        """
        if group_id in self.curations:
            self.curations[group_id].raise_()
            self.curations[group_id].activateWindow()
            return

        row = self.segmentation.loc[group_id]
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
            str(row["path"]),
            group_id,
            mean,
            candidates,
            submit=lambda curated, counts: self._submit_rois(
                window, row, curated, counts
            ),
            main_folder=self.main_folder,
            project=self.context.worker.project,
            check_traces=(
                (lambda path: self._check_traces(window, row, path))
                if row["checkable"]
                else None
            ),
            first_step=TRACES_STEP if row["traced"] else CURATE_STEP,
            draft=cache.read_draft(draft, DRAFT_VERSION, since),
            keep=lambda content: self._write_draft(
                draft, DRAFT_VERSION, noted, content
            ),
        )
        self._open(window, group_id, self.curations)

    def _open(self, window: QcWindow, group_id: int, opened: dict) -> None:
        """
        Show `window`, of group `group_id`, kept in `opened` until it closes.
        The notes of the group come once read, with no wait for them, and again
        when something is written here. The one written in the window goes to
        the database when saved, and as the window closes.
        """
        window.closed.connect(lambda: opened.pop(group_id, None))
        opened[group_id] = window
        window.show()

        def read():
            self.context.run(
                lambda db: read_notes(db, group_id),
                window.show_notes,
                "read notes",
                owner=window,
                one_lock=True,
            )

        def keep(text: str, before: str) -> None:
            note = window.notes.key

            def kept(now: str) -> None:
                also = "" if now == text else ", under what someone else wrote"
                self.context.status.emit(f"Saved the note on group {group_id}{also}")

                if opened.get(group_id) is window:  # not closed since
                    window.notes.kept(text, now)

            def failed(_) -> None:
                if opened.get(group_id) is window:
                    window.notes.kept(text, None)
                else:  # to copy from there
                    self.context.report("Note not saved", text)

            job = self.context.run(
                lambda db: keep_note(db, group_id, note, text, before),
                kept,
                f"save the note on group {group_id}",
                writes=True,
                one_lock=True,
            )
            job.failed.connect(failed)

        window.notes.read_only = bool(self.context.worker.read_only)
        window.notes.wrote.connect(keep)
        self.context.follow_changes(window, read)
        read()

    def _keep(self, group_id: int, user: str, step: int, draft: dict) -> None:
        """
        Keep the `draft` of `user` for `step` of the motion correction window
        of group `group_id`, as made after the claims recorded now.
        """
        path = cache.draft_path(
            self.main_folder, group_id, DRAFT_STEPS[step], user, self.context.cache_base
        )
        since = self.experiments.loc[group_id]["since"][step]
        self._write_draft(path, CHECK_DRAFT_VERSION, since, draft)

    def _write_draft(self, path: Path, version: int, since, draft: dict) -> None:
        """Keep `draft` at `path` (see `cache.write_draft`), or say why not."""
        try:
            cache.write_draft(path, version, since, draft)
        except OSError as error:
            self.context.status.emit(f"Could not keep the draft here: {error}")

    # ----------------------------------------------------------------------- #
    # The decisions
    # ----------------------------------------------------------------------- #

    def _decide(
        self,
        name: str,
        row: pd.Series,
        window: None | QWidget,
        title: str,
        question: str,
        button: str,
        then: Callable[[], str],
        before: None | Callable[[], None | str] = None,
        undo: Callable[[], None] = lambda: None,
        **details,
    ) -> None:
        """
        Once the user confirms `question`, claim the decision `name`
        (`claims.STEPS`) on the experiment in `row`, with the `details` the
        cluster records it from. `then()` does what follows, and says it.

        `before()` comes first, off this thread, and says why not to go on, if
        so. `undo()` takes it back when someone else decided already. The
        boxes go over `window`.
        """
        if not self.context.confirm(title, question, button, parent=window):
            return

        main, project = self.main_folder, self.context.worker.project
        user = self.context.user or get_user()

        def make():
            problem = None if before is None else before()

            if problem is not None:
                return problem

            try:
                claim(main, project, int(row["group_id"]), name, user, **details)
            except ClaimTaken as taken:
                undo()

                return (
                    f"The {STEPS[name]} of {row['path']}: {taken}, and "
                    "the cluster has not recorded it yet."
                )

            return None

        def made(problem):
            if problem is not None:
                self._tell(window or self.context.window, title, problem)
                return

            self.context.status.emit(then())
            self.reload()

        self._background(make, made)

    def _tell(
        self, over: QWidget, title: str, text: str, icon=QMessageBox.Icon.Warning
    ) -> None:
        """Say `text` in a box `over` a window, which can still be used."""
        box = QMessageBox(icon, title, text, parent=over)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def _check_raw(
        self, window: McorWindow, row: pd.Series, excluded: list[int]
    ) -> None:
        """
        The raw check, leaving out the acquisitions `excluded`
        (`Group.check_raw`). The reload after it moves the window on to the
        tests, once open.
        """
        listed = ", ".join(str(acq_id) for acq_id in excluded)
        leaving = (
            f"excluding acquisitions {listed}"
            if listed
            else "keeping every acquisition"
        )
        count = f" ({len(excluded)} excluded)" if excluded else ""
        self._decide(
            "raw",
            row,
            window,
            "Finished raw check",
            f"Finish the raw check of {row['path']}, {leaving}?",
            "Finish",
            lambda: f"Raw check of {row['path']} done{count}",
            excluded=sorted(set(excluded)),
        )

    def _pick(
        self, window: McorWindow, row: pd.Series, run: str, aside: list[str] = ()
    ) -> None:
        """
        The pick of test `run` to correct every acquisition with, and of the
        runs set `aside`, first to last (`cluster.pick_candidate`).
        """
        title, path = "Pick candidate", row["path"]
        folder = next((r.folder for r in row["finished"] if r.name == run), None)

        if folder is None:
            return

        if row["correcting"]:
            text = f"The last motion correction of every acquisition of {path} has "
            text += "not finished yet; pick again once it has."
            self._tell(window, title, text)
            return

        def picked():
            text = f"Sent to the cluster: {path}, corrected with {run}'s settings."
            text += "\n\nCheck back later for the final check."
            self._tell(window, title, text, QMessageBox.Icon.Information)

            return f"{path} will be corrected with {run} at the next cluster run"

        self._decide(
            "pick",
            row,
            window,
            title,
            f"Are you sure you want to pick {run}?\n\nEvery acquisition the raw "
            "check kept is corrected with it, replacing any corrected files.",
            "Pick",
            picked,
            run=run,
            folder=Path(folder).relative_to(self.main_folder).as_posix(),
            set_aside=list(aside),
        )

    def _approve(self, window: McorWindow, row: pd.Series, excluded: list[int]) -> None:
        """
        The approval of the motion corrected files, leaving out the
        acquisitions `excluded` (`Group.approve_mcor_files`). Its local copy is
        then deleted, as its checking is done.
        """
        listed = ", ".join(str(acq_id) for acq_id in excluded)
        leaving = (
            f"leaving out acquisitions {listed}" if listed else "every acquisition"
        )

        if not row["checked"]:
            leaving += " (the raw check is not finished)"

        def approved():
            window.close()  # its videos are about to go
            freed = self._delete(row)
            self.context.cache_changed.emit()

            return (
                f"{row['path']} approved; local copy deleted "
                f"({cache.human_size(freed)} freed)"
            )

        self._decide(
            "approve",
            row,
            window,
            "Approve",
            f"Approve the motion correction of {row['path']}, {leaving}?\n\n"
            "Its local copy is deleted from this computer.",
            "Approve",
            approved,
            excluded=list(excluded),
        )

    def run_again(self, group_id: int, stopped: list[tuple[str, str]]) -> None:
        """
        Run some of the `stopped` jobs of an experiment again
        (`Group.run_again`).
        """
        row = self.experiments.loc[group_id]
        listed = ", ".join(name for _, name in stopped)
        self._decide(
            "again",
            row,
            None,
            "Run again",
            f"Run again the stopped jobs of {row['path']}: {listed}?",
            "Run again",
            lambda: f"{row['path']}: {listed} will run again at the cluster's next run",
            runs=[job for job, _ in stopped],
        )

    def _submit_rois(
        self,
        window: CurationWindow,
        row: pd.Series,
        curated: Curated,
        counts: list[str],
    ) -> None:
        """
        The ROIs `curated` in `window`, with the `counts` listed: a new file
        beside its candidates, and the claim of it (`Group.import_mask`, and
        then their traces).
        """
        # A list, so a count too long for the box wraps under its own text,
        # and only after a comma (the spaces of each part do not break)
        listed = "".join(
            f"<li>{re.sub(r'(?<!,) ', '&nbsp;', escape(line))}</li>" for line in counts
        )
        main, group_id = self.main_folder, int(row["group_id"])
        user, now = self.context.user or get_user(), datetime.now()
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

        def write():
            try:
                with atomic_write(path) as hidden:
                    curated.write(hidden, **about)
            except OSError as error:
                return f"Could not create {path.name}: {error}"

            return None

        def submitted():
            window.close()

            return (
                f"ROIs of {row['path']} submitted ({len(curated.table)} kept); the "
                "cluster records them at its next run"
            )

        self._decide(
            "rois",
            row,
            window,
            "Submit ROIs",
            f"<p>Submit ROIs of {escape(str(row['path']))}?</p><ul>{listed}</ul>"
            "<p>Cluster will record them and extract traces.</p>",
            "Submit",
            submitted,
            before=write,
            # Never recorded then, so no window should start from it
            undo=lambda: path.unlink(missing_ok=True),
            path=path.relative_to(main).as_posix(),
            candidates=curated.candidates,
            rois=len(curated.table),
        )

    def _check_traces(self, window: CurationWindow, row: pd.Series, path: Path) -> None:
        """
        The check of the traces in the file `path` (`Group.check_traces`,
        unless newer ones were saved since).
        """

        def checked():
            window.close()

            return (
                f"Traces of {row['path']} checked; the cluster records it at its "
                "next run"
            )

        self._decide(
            "traces",
            row,
            window,
            "Check traces",
            f"Mark the traces of {row['path']} as checked?",
            "Mark checked",
            checked,
            path=Path(path).relative_to(self.main_folder).as_posix(),
        )

    # ----------------------------------------------------------------------- #
    # What is not a step of an experiment
    # ----------------------------------------------------------------------- #

    def add_now(self, row: pd.Series) -> None:
        """Have a draft of the `queue` added without waiting for its TIFFs."""
        self._queue_action(
            lambda: add_now(Path(row["path"])),
            f"{row['session']} will be added at the cluster's next run",
        )

    def submit_again(self, row: pd.Series) -> None:
        """Have a draft of the `queue` that failed looked at again."""
        self._queue_action(
            lambda: submit_again(Path(row["path"])),
            f"{row['session']} will be looked at again at the cluster's next run",
        )

    def edit_draft(self, row: pd.Series) -> None:
        """Take a draft of the `queue` back, among those of this computer."""
        if not self.context.confirm(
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

    def _queue_action(self, action, message: str) -> None:
        def done(_):
            self.context.status.emit(message)
            self.reload()

        self.context.run(lambda db: action(), done, "submission")

    def rerun_sync(self, exp_id: int, path: str) -> None:
        """Have the sync file of an experiment processed again."""
        user = self.context.user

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
