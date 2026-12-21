"""
Turning a draft into database rows: the app checks and submits it, the
cluster ingests it.

The checks come in two parts, saying which problems block and which are only
worth knowing:
- `check`: what the computer submitting can tell, from the form, the database
and its own folders (the olfactometer's, the recordings still on it). Quick,
and it reads nothing from the recordings on the share.
- `check_files`: what only the recordings on the share can tell (their TIFFs,
sync files, the acquisition numbers the conditions name).

`ingest` runs both, then does the day's work in order: the session row, its
annotations, each experiment (ingested, annotated, its sync file processed,
and a loop's vials recorded), then the z-stacks (each TIFF ingested, and the
notes of each z-stack listed given to its TIFF by order, `match_stacks`, then
linked to its experiment). The cluster runs it once the recordings are on the
share (`odyn.drafts.submissions`).

`submit` is the app's part: it copies the files only this computer has, runs
`check`, puts the draft in the cluster's queue, and moves it aside. It writes
nothing to the database.

Every step that writes is a recorded `Database` call, and ingesting skips what
is already in, so an ingest that failed halfway can be run again. What each
part or file became is remembered in the draft (`submitted_id`).

**USAGE**
```python
result = submit(db, draft)          # the app: refuses while `check` blocks
problems = check(db, draft) + check_files(db, draft)
result = ingest(db, draft)          # the cluster: refuses while either blocks
```

No Qt in here: the window calls these from a worker thread and shows what
comes back.
"""

from __future__ import annotations

from collections.abc import Container
from dataclasses import dataclass, field
from pathlib import Path

from ..database import OLFACTOMETER_FOLDER, SYNC_FOLDER, read_tiff
from ..utils import INFO_FOLDER, acquisition_number, logger, number_spans
from .draft import EXP_TYPES, KINDS, PART_SETTINGS, STACK_SETTINGS, Draft
from .fields import annotation_fields, form_fields, missing_required
from .olfactometer import OlfactometerFolders, copy_for_loop, loop_window
from .recordings import camera_pending, pending, sync_pending

RAW_FOLDER = "raw"
EVENTS_PATTERN = "*Events.csv"


@dataclass(frozen=True)
class Problem:
    """One thing wrong with a draft, and whether it stops the submit."""

    where: str  # 'session', 'e1', 'vials', ...
    message: str
    blocking: bool = True

    def __str__(self) -> str:
        kind = "" if self.blocking else ". (Not required to submit.)"

        return f"{self.where}: {self.message}{kind}"


@dataclass
class Written:
    """What one submit put in the database."""

    session_id: None | int = None
    experiments: dict[str, int] = field(default_factory=dict)  # by folder name
    zstacks: dict[str, int] = field(default_factory=dict)  # by TIFF name
    annotations: int = 0
    processed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    process_failed: dict[str, str] = field(default_factory=dict)


@dataclass
class SubmitResult:
    """
    The outcome of `submit` or `ingest`: what was wrong, and where the draft
    went (`queued`, by `submit`) or what it became (`written`, by `ingest`).
    """

    label: str
    problems: list[Problem] = field(default_factory=list)
    written: None | Written = None
    error: None | str = None
    queued: None | Path = None

    @property
    def blocked(self) -> bool:
        return any(problem.blocking for problem in self.problems)

    @property
    def submitted(self) -> bool:
        done = self.written is not None or self.queued is not None

        return done and self.error is None


# The Check tab's report is colored as the log is, with terminal codes (the
# panel shows them as colors): red for what stops a submit, yellow for what
# does not, blue for the report's own lines
RED, YELLOW, BLUE, RESET = "\033[1;31m", "\033[1;33m", "\033[1;34m", "\033[0m"

# The report's left column is at least this wide
LABEL_WIDTH = 7


def report(
    session: str,
    problems: list[Problem],
    parts: list[str],
    result: str,
    to_do: list[tuple[str, str]] = (),
) -> str:
    """
    The Check tab's report on `session`: a header counting errors (problems
    that stop a submit) and warnings, then the problems in one block per page
    (the user's, the session's with `vials`, then each experiment in the order of
    `parts`), then `result`, then, after a blank line, `to_do`: what the user
    still has to do for each part, `(part, text)`, the part in red.

    **USAGE**
    ```python
    report("m3 2026-10-07", problems, ["e1"], f"ready to submit {CHECK}")
    ```
    """
    blocks: dict[str, list[Problem]] = {}

    for problem in problems:
        page = problem.where.split("/")[0]
        blocks.setdefault("session" if page == "vials" else page, []).append(problem)

    order = ["user", "session", *parts]
    groups = sorted(
        blocks, key=lambda group: order.index(group) if group in order else len(order)
    )
    width = max(
        [
            LABEL_WIDTH,
            *(len(p.where.split("/")[0]) for p in problems),
            *(len(part) for part, _ in to_do),
        ]
    )

    def line(label: str, color: str, text: str) -> str:
        return f"{color}{label:>{width}}{RESET}  {text}"

    errors = sum(problem.blocking for problem in problems)
    warnings = len(problems) - errors
    counts = (
        f"({errors} {RED}error{'' if errors == 1 else 's'}{RESET}, "
        f"{warnings} {YELLOW}warning{'' if warnings == 1 else 's'}{RESET})"
    )
    lines = [line("CHECKED", BLUE, f"{session} {counts}"), ""]

    for group in groups:
        for problem in blocks[group]:
            page, _, file = problem.where.partition("/")
            text = problem.message + (f" ({file})" if file else "")
            lines.append(line(page, RED if problem.blocking else YELLOW, text))

        lines.append("")

    lines.append(line("RESULT", BLUE, result))

    if to_do:
        lines.append("")
        lines += [line(part, RED, text) for part, text in to_do]

    return "\n".join(lines)


def running(session: str, doing: str) -> str:
    """The Check tab's line while a check or a submit runs."""
    return f"{BLUE}{'RUNNING':>{LABEL_WIDTH}}{RESET}  {session} ({doing}...)"


# --------------------------------------------------------------------------- #
# Checking
# --------------------------------------------------------------------------- #


def check(
    db, draft: Draft, olfactometer: None | OlfactometerFolders = None
) -> list[Problem]:
    """
    What is wrong with a draft that this computer can tell, blocking problems
    first.

    Looks at the form, at the database (is the one submitting a user, is the
    mouse registered, are the vials real), at whether each part's folder is on
    the share, and, given `olfactometer`, at the olfactometer's folders on this
    computer (are there files to copy). The recordings themselves are left to
    `check_files`. Writes nothing.
    """
    problems: list[Problem] = []

    # The QC page lists a session under who submitted it, so that has to be
    # someone on the Users page (`db.user` is the computer's login until then)
    users = db.users
    active = users.loc[~users["retired"].astype(bool), "user_name"]

    if db.user not in set(active):
        problems.append(Problem("user", "didn't pick a user yet (Users page)"))

    if draft.mouse_id is None:
        problems.append(Problem("session", "didn't pick a mouse yet"))
        return problems

    if draft.mouse_id not in db.mice.index:
        problems.append(Problem("session", f"mouse {draft.mouse_id} is not registered"))

    session_fields = form_fields(db, "session")
    problems += _field_problems(
        "session",
        session_fields,
        {**draft.session, "mouse_id": draft.mouse_id, "session_date": draft.date},
    )

    folder = Path(db.main_folder) / draft.folder
    local_only = pending(draft)
    camera_left = camera_pending(draft)

    if not draft.parts:
        problems.append(
            Problem("session", "no experiments or z-stacks listed", blocking=False)
        )

    elif not folder.is_dir():
        problems.append(
            Problem(
                "session",
                f"folder '{draft.folder}' is not on the server (start copying the "
                "TIFFs first)",
            )
        )

    exp_fields = form_fields(db, "experiment")
    experiments = {str(e["name"]) for e in draft.parts if e.get("kind") == "experiment"}

    for entry in draft.parts:
        name = str(entry.get("name", ""))
        kind = entry.get("kind")
        where = name or "session"

        if not name:
            problems.append(Problem("session", "an experiment or z-stack has no name"))
            continue

        if kind not in KINDS:
            problems.append(Problem(where, f"kind must be one of {', '.join(KINDS)}"))

        loop = kind == "experiment" and entry.get("exp_type", "loop") == "loop"

        if kind == "experiment" and entry.get("exp_type", "loop") not in EXP_TYPES:
            problems.append(Problem(where, "the type must be loop or grab"))

        if entry.get("objective") in (None, ""):
            problems.append(Problem(where, "didn't pick an objective"))

        if kind == "experiment":
            problems += _field_problems(where, exp_fields, entry)
            problems += _condition_problems(where, entry)

        else:
            problems += _stack_problems(db, entry, experiments)

        if kind == "experiment" and entry.get("submitted_id") is not None:
            continue  # already in the database; the files were checked then

        if name in local_only:
            problems.append(
                Problem(
                    where,
                    f"sync file {local_only[name]['file']} was not copied to the "
                    "server (submit copies it)",
                    blocking=False,
                )
            )

        if name in camera_left:
            problems.append(
                Problem(
                    where,
                    f"camera videos of {camera_left[name]['file']} are not on the "
                    "server yet (submit converts and copies them)",
                    blocking=False,
                )
            )

        if folder.is_dir() and not (folder / name).is_dir():
            problems.append(Problem(where, f"folder '{name}' is not on the server yet"))

        # A grab never runs with the olfactometer
        if loop and (folder / name).is_dir():
            problems += _olfactometer_problems(
                where, entry, folder / name, db, olfactometer
            )

    if draft.vial_ids:
        known = set(db.vials.index)
        missing = sorted(set(draft.vial_ids) - known)

        if missing:
            problems.append(
                Problem("vials", f"no vials with ids {number_spans(missing)}")
            )

        else:
            panels = set(db.vials.loc[draft.vial_ids, "panel_id"])

            if len(panels) > 1:
                problems.append(
                    Problem("vials", "the vials come from more than one panel")
                )

    problems.sort(key=lambda problem: not problem.blocking)

    return problems


def _field_problems(where: str, fields, values: dict) -> list[Problem]:
    """Values that do not read as their type, and required ones left empty."""
    problems = []

    for field_ in fields:
        if not field_.editable or field_.key not in values:
            continue

        try:
            field_.parse(values[field_.key])
        except ValueError as error:
            problems.append(Problem(where, str(error)))

    for field_ in missing_required(fields, values):
        if field_.key == "objective":
            continue  # blocking above, since ingestion needs it

        problems.append(
            Problem(where, f"{field_.label} is not filled in", blocking=False)
        )

    return problems


def _stack_problems(db, entry: dict, experiments: set[str]) -> list[Problem]:
    """
    What is wrong with the notes on the z-stacks: values that do not read as
    their type, and an experiment that is not in the draft.
    """
    name, kind = str(entry["name"]), entry["kind"]
    fields = annotation_fields(db, kind)
    stacks = entry.get("stacks", [])
    problems = []

    if not stacks:
        problems.append(
            Problem(name, "no z-stacks listed (Add z-stack)", blocking=False)
        )

    for number, noted in enumerate(stacks, start=1):
        where = f"{name}/z-stack {number}"
        problems += _field_problems(where, fields, noted)
        experiment = noted.get("experiment")

        if experiment is not None and experiment not in experiments:
            problems.append(
                Problem(where, f"the z-stack's experiment {experiment} is not listed")
            )

    return problems


def match_stacks(
    stacks: list[dict], files: list[str]
) -> tuple[list[None | str], list[str]]:
    """
    The TIFF each z-stack goes with (`None` for one with no TIFF yet), and the
    TIFFs left over. A z-stack that names its `file` (matched before, or kept
    from an older draft) gets it; the others take the rest in the order of
    their numbers (`..._00001.tif` first).
    """
    order = sorted(
        files,
        key=lambda file: (
            acquisition_number(file) is None,
            acquisition_number(file) or 0,
            file,
        ),
    )
    named = {str(s["file"]) for s in stacks if s.get("file") in files}
    free = [file for file in order if file not in named]
    matched: list[None | str] = []

    for noted in stacks:
        file = noted.get("file")

        if file in files:
            matched.append(str(file))
        else:
            matched.append(free.pop(0) if free else None)

    return matched, free


def _tiff_numbers(raw: Path) -> None | set[int]:
    """The acquisition numbers in a raw folder, or None while it has none."""
    numbers = {acquisition_number(p) for p in raw.glob("[!.]?*.tif")} - {None}

    return numbers or None


def _condition_problems(where: str, entry: dict) -> list[Problem]:
    """
    Conditions that cannot be written: an end before its start, and ranges
    that overlap (an acquisition has one condition).
    """
    conditions = entry.get("conditions") or []

    if not conditions:
        return []

    if entry.get("kind", "experiment") != "experiment":
        return [Problem(where, "conditions can only be applied to experiments")]

    problems = []
    taken: dict[int, str] = {}

    for condition in conditions:
        start, end = int(condition["start"]), int(condition["end"])
        span = f"{condition['condition']} {start} to {end}"

        if end < start:
            problems.append(Problem(where, f"condition {span} ends before it starts"))
            continue

        overlap = sorted(set(range(start, end + 1)) & set(taken))

        if overlap:
            problems.append(
                Problem(
                    where,
                    f"condition {span} overlaps {taken[overlap[0]]} at "
                    f"acquisition {overlap[0]}",
                )
            )

        taken.update({n: span for n in range(start, end + 1)})

    return problems


def _condition_tiff_problems(
    where: str, entry: dict, numbers: None | set[int]
) -> list[Problem]:
    """Conditions naming acquisition numbers that no TIFF has (once some are there)."""
    if numbers is None:
        return []

    problems = []

    for condition in entry.get("conditions") or []:
        start, end = int(condition["start"]), int(condition["end"])
        missing = sorted(set(range(start, end + 1)) - numbers)

        if missing:
            span = f"{condition['condition']} {start} to {end}"
            problems.append(
                Problem(
                    where,
                    f"condition {span} names acquisitions with no TIFF: "
                    f"{number_spans(missing)}",
                )
            )

    return problems


def _olfactometer_problems(
    where: str,
    entry: dict,
    folder: Path,
    db,
    olfactometer: None | OlfactometerFolders,
) -> list[Problem]:
    """
    What a loop's olfactometer files are missing. Submit copies the runs that
    started while the loop's sync file was recording, so a loop is fine when
    it has its Events files already or there are runs to copy; and it then
    needs the day's program log, in the loop or on this computer.
    """
    window = loop_window(entry)
    runs = (
        olfactometer.runs_during(*window)
        if olfactometer is not None and window is not None
        else []
    )

    if not runs and not any(folder.rglob(EVENTS_PATTERN)):
        searched = olfactometer is not None and window is None
        why = " (no sync to match with the experiment)" if searched else ""
        return [
            Problem(where, f"no olfactometer Events file found{why}", blocking=False)
        ]

    day = window[0] if window is not None else None
    logs = list((folder / OLFACTOMETER_FOLDER / "log").glob("Program_*.txt"))

    if day is not None and not logs:
        name = f"Program_{day:%Y%m%d}.txt"
        shared = Path(db.main_folder) / INFO_FOLDER / f"{day:%Y%m}" / name
        here = olfactometer is not None and olfactometer.program_log(day).is_file()

        if not here and not shared.is_file():
            return [Problem(where, f"no olfactometer log for {day:%Y-%m-%d} ({name})")]

    return []


def _stack_count_problems(
    name: str, stacks: list[dict], files: list[str]
) -> list[Problem]:
    """The z-stacks with no TIFF, and the TIFFs with no z-stack."""
    if not stacks:
        return []

    matched, extra = match_stacks(stacks, files)
    problems = [
        Problem(
            f"{name}/z-stack {number}",
            "no TIFF for it on the server (its notes are left out)",
            blocking=False,
        )
        for number, file in enumerate(matched, start=1)
        if file is None
    ]

    if extra:
        problems.append(
            Problem(
                name,
                f"{len(extra)} more TIFF{'' if len(extra) == 1 else 's'} than "
                f"z-stacks listed, added without notes ({', '.join(extra)})",
                blocking=False,
            )
        )

    return problems


def _folder_problems(where: str, folder: Path, entry: dict) -> list[Problem]:
    """What a part folder on the share is missing, or has too many of."""
    problems = []

    if not folder.is_dir():
        return [Problem(where, f"folder '{folder.name}' is not on the server yet")]

    tiffs = sorted((folder / RAW_FOLDER).glob("[!.]?*.tif"))

    if not tiffs:
        problems.append(Problem(where, f"no TIFFs in '{folder.name}/{RAW_FOLDER}'"))

    if entry.get("kind") == "experiment":
        syncs = [
            p for p in (folder / SYNC_FOLDER).glob("*.h5") if not p.name.startswith(".")
        ]

        # A grab's sync recording (pupil, wheel, breathing) is optional
        if not syncs and entry.get("exp_type", "loop") == "loop":
            problems.append(
                Problem(
                    where,
                    f"no sync file in '{folder.name}/{SYNC_FOLDER}' (the odor "
                    "frames can be added later)",
                    blocking=False,
                )
            )

        elif len(syncs) > 1:
            problems.append(
                Problem(
                    where, f"{len(syncs)} sync files in '{folder.name}/{SYNC_FOLDER}'"
                )
            )

    return problems


def _type_problems(
    where: str, entry: dict, folder: Path, main_folder: Path
) -> list[Problem]:
    """An experiment's type against what ScanImage wrote in its first TIFF."""
    exp_type = entry.get("exp_type", "loop")
    tiffs = sorted((folder / RAW_FOLDER).glob("[!.]?*.tif"))

    try:
        read = read_tiff(tiffs[0], Path(main_folder)) if tiffs else None
    except Exception:  # a file still being copied; its own check says so
        return []

    if read is None:
        return []

    recording = read[0]

    if recording["stack"] is not None:
        return [Problem(where, "the TIFFs are z-stacks (add them to the z-stacks)")]

    if recording["acq_state"] != exp_type:
        return [
            Problem(
                where,
                f"the TIFFs were recorded as a {recording['acq_state']}, "
                f"not a {exp_type} (change the type)",
            )
        ]

    return []


def check_files(db, draft: Draft) -> list[Problem]:
    """
    What is wrong between a draft and its recordings on the share, blocking
    problems first: part folders that are missing, with no TIFFs or with
    more than one sync file, and conditions or notes that name TIFFs that are
    not there. It lists the share's folders, which is slow from far away, so
    it runs where the data is (when the cluster ingests). Writes nothing.
    """
    folder = Path(db.main_folder) / draft.folder
    problems: list[Problem] = []

    for entry in draft.parts:
        name, kind = str(entry.get("name", "")), entry.get("kind")
        part = folder / name

        if not name or kind not in KINDS:
            continue  # check says so

        # Conditions are written again on a resubmit, the experiment is not
        if kind == "experiment":
            problems += _condition_tiff_problems(
                name, entry, _tiff_numbers(part / RAW_FOLDER)
            )

            if entry.get("submitted_id") is not None:
                continue

        if not part.is_dir():
            problems.append(Problem(name, f"folder '{name}' is not on the server yet"))
            continue

        problems += _folder_problems(name, part, entry)

        if kind == "experiment":
            problems += _type_problems(name, entry, part, db.main_folder)

        else:
            on_share = [p.name for p in (part / RAW_FOLDER).glob("[!.]?*.tif")]
            problems += _stack_count_problems(name, entry.get("stacks", []), on_share)

    problems.sort(key=lambda problem: not problem.blocking)

    return problems


# --------------------------------------------------------------------------- #
# Submitting
# --------------------------------------------------------------------------- #


def submit(
    db,
    draft: Draft,
    *,
    force: bool = False,
    busy: Container[str] = (),
    olfactometer: None | OlfactometerFolders = None,
) -> SubmitResult:
    """
    Copy what only this computer has, then put the draft in the cluster's
    queue as `db.user`'s (`submissions.enqueue`) and move it aside. The
    cluster ingests it once the recordings are on the share.

    The copies are the sync recordings that are only on this computer, with
    their camera videos (converted first, see `finish_camera`), and, given
    `olfactometer`, each loop's olfactometer files (see `copy_olfactometer`).
    Recordings in `busy` (still being written, or their camera videos) are
    left, and block. A copy that fails blocks, as a blocking problem of
    `check` does, unless `force`.
    """
    from .submissions import enqueue  # it imports this module

    recording = [
        name for name, record in pending(draft).items() if record["local"] in busy
    ]
    converting = [
        name
        for name, record in camera_pending(draft).items()
        if record["local"] in busy and name not in recording
    ]
    not_copied = sync_pending(Path(db.main_folder), draft, busy)
    olfactometer_failed = (
        {} if olfactometer is None else copy_olfactometer(db, draft, olfactometer)
    )
    found = [
        *(Problem(name, "still recording (stop it first)") for name in recording),
        *(
            Problem(name, "camera videos still being written (wait for them)")
            for name in converting
        ),
        *(
            Problem(name, f"could not put the recording on the server: {why}")
            for name, why in not_copied.items()
        ),
        *(
            Problem(name, f"could not copy the olfactometer files: {why}")
            for name, why in olfactometer_failed.items()
        ),
        *check(db, draft, olfactometer),
    ]
    result = SubmitResult(
        draft.label, sorted(found, key=lambda problem: not problem.blocking)
    )

    if result.blocked and not force:
        return result

    try:
        result.queued = enqueue(draft, db.main_folder, db.project, user=db.user)

    except OSError as error:
        logger.exception(f"Submit of {draft.label} failed")
        result.error = f"could not put it in the cluster's queue: {error}"
        return result

    draft.archive()

    return result


def ingest(
    db,
    draft: Draft,
    *,
    force: bool = False,
    olfactometer: None | OlfactometerFolders = None,
) -> SubmitResult:
    """
    Put a finished draft in the database.

    Refuses while `check` or `check_files` finds a blocking problem, unless
    `force`.
    Otherwise creates (or finds) the session, writes its annotations, then
    each experiment and the z-stacks (see the module's description).
    Steps already done by an earlier attempt are skipped, so the call is safe
    to repeat after fixing what stopped it. Leaves the draft file where it is.
    """
    # Both checks report a part folder that is not there; it is said once
    found = [*check(db, draft, olfactometer), *check_files(db, draft)]
    result = SubmitResult(
        draft.label,
        sorted(dict.fromkeys(found), key=lambda problem: not problem.blocking),
    )

    if result.blocked and not force:
        return result

    written = Written()

    try:
        _submit(db, draft, written)

    except Exception as error:  # a failed step is reported, not raised
        logger.exception(f"Submit of {draft.label} failed")
        result.error = described(error)

    result.written = written

    return result


def described(error: Exception) -> str:
    """
    An error as the Check report shows it, without a final period. The ones
    ODyn raises to explain a refusal (`RuntimeError`, `ValueError`, `OSError`)
    read as they are; any other keeps its type, which is all a bare
    `KeyError: 'x'` says.
    """
    text = str(error).rstrip().rstrip(".")

    if isinstance(error, (RuntimeError, ValueError, OSError)) and text:
        return text

    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def copy_olfactometer(
    db, draft: Draft, olfactometer: OlfactometerFolders
) -> dict[str, str]:
    """
    Copy into each loop's folder not submitted yet the olfactometer files it
    needs (`olfactometer.copy_for_loop`), for the loops with a recording and a
    folder on the share. Returns why it failed, by experiment name.
    """
    failed = {}
    session = Path(db.main_folder) / draft.folder

    for entry in draft.parts:
        loop = entry.get("kind") == "experiment" and (
            entry.get("exp_type", "loop") == "loop"
        )

        if not loop or entry.get("submitted_id") is not None:
            continue

        name = str(entry["name"])
        window = loop_window(entry)

        if window is None or not (session / name).is_dir():
            continue

        try:
            copied = copy_for_loop(olfactometer, session / name, window)
            logger.info(
                f"Copied the olfactometer files of {name}: {len(copied.runs)} runs, "
                f"log {copied.log or 'not found'}, {len(copied.config)} config files."
            )

        except OSError as error:
            failed[name] = str(error)

    return failed


def _submit(db, draft: Draft, written: Written) -> None:
    assert draft.mouse_id is not None

    session_id = draft.session_id

    if session_id is None:
        session_id = db.session_for(draft.mouse_id, draft.date)

    if session_id is None:
        session_id = db.add_session(mouse_id=draft.mouse_id, session_date=draft.date)

    draft.identify(session_id=session_id)
    written.session_id = session_id

    values = _annotation_values(db, "session", draft.session)

    if values:
        db.add_annotations(target_type="session", target_id=session_id, values=values)
        written.annotations += len(values)

    experiments = [e for e in draft.parts if e.get("kind") == "experiment"]
    others = [e for e in draft.parts if e.get("kind") == "zstack"]

    for entry in experiments:
        _submit_experiment(db, draft, entry, session_id, written)

    # After the experiments, so a z-stack can be linked to the one it was for
    for entry in others:
        _submit_files(db, draft, entry, session_id, written)


def _submit_experiment(db, draft: Draft, entry: dict, session_id: int, written) -> None:
    """
    Ingest one experiment, annotate it, record a loop's vials and process its
    sync file.
    """
    exp_type = str(entry.get("exp_type", "loop"))
    name = str(entry["name"])
    exp_path = f"{draft.folder}/{name}"
    exp_id = entry.get("submitted_id")

    if exp_id is None:
        exp_id = db.add_experiment(
            session_id=session_id,
            exp_path=exp_path,
            objective=int(entry["objective"]),
            exp_type=exp_type,
        )

    if exp_id is None:
        # Already in the database (an earlier attempt, or someone else's)
        rows = db.from_query(
            "SELECT exp_id FROM experiments WHERE session_id = ? AND exp_path = ?;",
            [session_id, exp_path],
        )
        exp_id = None if rows.empty else int(rows["exp_id"].iloc[0])

    if exp_id is None:
        written.skipped.append(name)
        return

    draft.set_part(name, submitted_id=int(exp_id))
    written.experiments[name] = int(exp_id)

    values = _annotation_values(db, "experiment", entry)

    # The trial block is a loop's; a grab keeps none it was typed as a loop
    if exp_type == "grab":
        values = {k: v for k, v in values.items() if not k.startswith("block_")}

    if values:
        db.add_annotations(target_type="experiment", target_id=exp_id, values=values)
        written.annotations += len(values)

    written.annotations += _write_conditions(db, draft, name, exp_id, entry)

    if draft.vial_ids and exp_type == "loop":
        db.set_experiment_vials(exp_id=exp_id, vial_ids=draft.vial_ids)

    if _has_sync(db, exp_path):
        # The experiment is in either way; a sync file that is refused (a
        # burst count that does not match, say) is reported and can be rerun
        # once the file is sorted out.
        try:
            db.process_sync(exp_id=exp_id)
            written.processed.append(name)

        except Exception as error:
            logger.exception(f"Processing the sync file of {name} failed")
            written.process_failed[name] = described(error)


def _submit_files(db, draft: Draft, entry: dict, session_id: int, written) -> None:
    """
    Ingest every TIFF of the z-stacks folder (those already in are skipped),
    give each z-stack listed its TIFF (`match_stacks`), annotate it and link
    it to its experiment.
    """
    name, kind = str(entry["name"]), entry["kind"]
    folder = f"{draft.folder}/{name}"
    db.add_zstacks(
        session_id=session_id, folder=folder, objective=int(entry["objective"])
    )

    rows = db.from_query(
        f"SELECT {kind}_id AS id, raw_path FROM {kind}s WHERE session_id = ?;",
        [session_id],
    )
    ids = {Path(path).name: int(i) for i, path in zip(rows["id"], rows["raw_path"])}
    written.zstacks.update(ids)
    stacks = draft.stacks(name)
    matched, _ = match_stacks(stacks, list(ids))

    for index, (noted, file) in enumerate(zip(stacks, matched)):
        if file is None:
            continue  # no TIFF for it (check_files said so)

        row_id = ids[file]
        values = _annotation_values(db, kind, noted)

        if values:
            db.add_annotations(target_type=kind, target_id=row_id, values=values)
            written.annotations += len(values)

        experiment = noted.get("experiment")

        if experiment is not None and experiment in written.experiments:
            db.set_zstack_experiment(
                zstack_id=row_id, exp_id=written.experiments[experiment]
            )

        draft.set_stack(name, index, submitted_id=row_id, file=file)


def _write_conditions(db, draft: Draft, name: str, exp_id: int, entry: dict) -> int:
    """
    Each acquisition in a condition's range gets it as an annotation. Only
    when the conditions changed since the last submit, so a resubmit does
    not write them all again. Returns how many were written.
    """
    conditions = entry.get("conditions") or []

    if not conditions or conditions == entry.get("conditions_submitted"):
        return 0

    rows = db.from_query(
        "SELECT acq_id, raw_path FROM acquisitions WHERE exp_id = ?;", [int(exp_id)]
    )
    acq_ids = {
        acquisition_number(path): int(acq_id)
        for acq_id, path in zip(rows["acq_id"], rows["raw_path"])
    }
    written = 0

    for condition in conditions:
        for number in range(int(condition["start"]), int(condition["end"]) + 1):
            if number in acq_ids:  # (check refuses numbers with no TIFF)
                db.add_annotations(
                    target_type="acquisition",
                    target_id=acq_ids[number],
                    values={"condition": condition["condition"]},
                )
                written += 1

    draft.set_part(name, conditions_submitted=[dict(c) for c in conditions])

    return written


def _annotation_values(db, applies_to: str, values: dict) -> dict:
    """The typed values a draft section holds for the registry's keys."""
    parsed = {}

    for field_ in form_fields(db, applies_to):
        if field_.key in (*PART_SETTINGS, *STACK_SETTINGS) or not field_.editable:
            continue

        if field_.key in ("mouse_id", "session_date", "objective"):
            continue  # columns, not annotations

        if field_.key in values:
            parsed[field_.key] = field_.parse(values[field_.key])

    return parsed


def _has_sync(db, exp_path: str) -> bool:
    folder = Path(db.main_folder) / exp_path / SYNC_FOLDER

    return folder.is_dir() and any(
        p for p in folder.glob("*.h5") if not p.name.startswith(".")
    )
