"""
The pipeline of an experiment as one list of steps, and how far it is.

`STEPS` has the jobs of the cluster and the decisions of a person, each with
the steps it comes `after`. So the list holds a graph: Prepare starts both the
raw check and the sweep of tests, and a pick waits for the two. It goes
breadth first (`in_order`).

Nothing stores how far an experiment is. `progress` works it out from the last
records of each step (its call, its job), with one rule for all of them, and
`status` and `why_closed` say it in a few words.

**USAGE**
```python
records = step_records(summary, group_id, jobs)  # from the QC view (`odyn.qc`)
states = progress(records)  # {"prepare": "done", "raw": "open", ...}

status(MCOR, states)  # "ready for raw check"
why_closed("pick", states)  # "Finish the raw check first"
```

No Qt in here: the app and the cluster can share it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

# The parts of the pipeline, one after the other
RECORDING = "recording"
MCOR = "motion correction"
SEGMENTATION = "segmentation"

# How far a step is (`progress`)
DONE = "done"
OPEN = "open"  # for a person to do
RUNNING = "running"  # the cluster is at it, or will be at its next run
STOPPED = "stopped"  # its job ended without finishing
CLOSED = "closed"  # a step it comes after is not done

# The states of a record that did its work (a call, a job), and of one that
# ended without it (some are Slurm's)
FINISHED_STATES = ("done", "finished")
STOPPED_STATES = ("stopped", "failed", "timeout", "cancelled", "out_of_memory")


@dataclass(frozen=True)
class Step:
    """
    A step of one `part` of the pipeline, which waits for the steps it comes
    `after`. Those in `newer_than` put it out of date when they are done again
    (by default, all it comes after).
    """

    name: str
    part: str
    after: tuple[str, ...] = ()
    newer_than: None | tuple[str, ...] = None


@dataclass(frozen=True)
class Job(Step):
    """A step the cluster does."""


@dataclass(frozen=True)
class Decision(Step):
    """
    A step a person does. The cluster records it from a claim
    (`odyn.claims`), of the same name or named `claim`.
    """

    claim: None | str = None


def in_order(steps: Iterable[Step]) -> tuple[Step, ...]:
    """
    `steps` breadth first, level by level. The level of a step is one more than
    the highest of those it comes `after`, so it follows all the steps it waits
    for. Within a level, they stay as given.
    """
    left, ordered = list(steps), []

    while left:
        placed = {step.name for step in ordered}
        level = [step for step in left if placed.issuperset(step.after)]

        if not level:
            names = ", ".join(step.name for step in left)
            raise ValueError(f"Steps waiting for each other, or one not here: {names}")

        ordered += level
        left = [step for step in left if step not in level]

    return tuple(ordered)


STEPS = in_order(
    [
        Job("added", RECORDING),
        Job("sync", RECORDING, after=("added",)),
        Job("prepare", MCOR, after=("added",), newer_than=()),
        # A new Prepare puts it out of date only with another raw video, which
        # is seen where its calls are read (`groups.raw_check_standing`)
        Decision("raw", MCOR, after=("prepare",), newer_than=()),
        Job("sweep", MCOR, after=("prepare",), newer_than=()),
        # A new raw check, or a new test, leaves the pick as it is
        Decision("pick", MCOR, after=("raw", "sweep"), newer_than=()),
        Job("final", MCOR, after=("pick",)),
        # The final correction may have no record, if it was run by hand
        Decision("approve", MCOR, after=("pick", "final"), newer_than=("pick",)),
        Job("candidates", SEGMENTATION, after=("approve",)),
        Decision("rois", SEGMENTATION, after=("candidates",)),
        # They need the sync file, or annotations with the times of the odor
        Job("traces", SEGMENTATION, after=("rois",)),
        Decision("checked", SEGMENTATION, after=("traces",), claim="traces"),
    ]
)

TITLES = {
    "added": "Added",
    "sync": "Sync file",
    "prepare": "Prepare",
    "raw": "Raw check",
    "sweep": "Tests",
    "pick": "Pick",
    "final": "Final correction",
    "approve": "Final check",
    "candidates": "Candidates",
    "rois": "Curate ROIs",
    "traces": "Traces",
    "checked": "Check traces",
}

# What the status of an experiment says at each step, by how far the step is,
# and once a part is over
SAYS = {
    ("sync", RUNNING): "sync file not processed",
    ("sync", STOPPED): "sync file failed",
    ("prepare", RUNNING): "preparing",
    ("prepare", STOPPED): "prepare stopped",
    ("raw", OPEN): "ready for raw check",
    ("sweep", RUNNING): "testing",
    ("sweep", STOPPED): "sweep stopped",
    ("pick", OPEN): "ready to pick",
    ("final", RUNNING): "correcting with {run}",
    ("final", STOPPED): "correction with {run} stopped",
    ("approve", OPEN): "ready for final check",
    # Closed after it was done: a test was picked again since
    ("candidates", CLOSED): "motion correction checked again",
    ("candidates", RUNNING): "finding candidates",
    ("candidates", STOPPED): "candidates stopped",
    ("rois", OPEN): "ready to curate",
    ("traces", RUNNING): "extracting traces",
    ("traces", STOPPED): "traces stopped",
    ("checked", OPEN): "ready to check traces",
}
OVER = {RECORDING: "added", MCOR: "approved", SEGMENTATION: "done"}

# Why the steps after one are closed (a job "stopped", or "is still running")
FIRST = {
    "prepare": "Prepare",
    "raw": "Finish the raw check first",
    "sweep": "The sweep",
    "pick": "Pick a candidate first",
    "final": "The final correction",
}

# What the status says instead while a claim waits for the cluster, and once it
# was refused, by the name of the claim. A raw check counts at once
CLAIMED = {
    "pick": "{run} picked by {user}",
    "approve": "approved by {user}",
    "again": "run again by {user}",
    "rois": "submitted by {user}",
    "traces": "traces checked by {user}",
}
REFUSED = {
    "raw": "refused raw check: {failed}",
    "pick": "refused pick: {failed}",
    "approve": "refused approval: {failed}",
    "again": "refused rerun: {failed}",
    "rois": "refused submission: {failed}",
    "traces": "refused traces check: {failed}",
}


def progress(records: Mapping[str, Sequence[Mapping]]) -> dict[str, str]:
    """
    How far each step of `STEPS` is, from its last `records`: its call, its
    job, or both. Each has a `state` and, to tell which is newer, the
    `call_id` of the call or the time of the job (`since`).

    A record counts when it is newer than those of the steps in `newer_than`,
    which have to count themselves. The step is then
    - `DONE`, with a record that finished
    - `STOPPED` or `RUNNING`, for a job with any other record
    - `CLOSED`, while a step it comes after is not done
    - `OPEN` for a person to do, or `RUNNING` as the cluster is about to
    """
    states: dict[str, str] = {}
    done: dict[str, Mapping] = {}

    for step in STEPS:
        before = step.after if step.newer_than is None else step.newer_than
        current = [
            record
            for record in records.get(step.name, ())
            if all(name in done and _newer(record, done[name]) for name in before)
        ]
        finished = [one for one in current if one["state"] in FINISHED_STATES]
        stopped = any(one["state"] in STOPPED_STATES for one in current)

        if finished:
            states[step.name], done[step.name] = DONE, finished[0]
        elif current and isinstance(step, Job):
            states[step.name] = STOPPED if stopped else RUNNING
        elif not done.keys() >= set(step.after):
            states[step.name] = CLOSED
        else:
            states[step.name] = OPEN if isinstance(step, Decision) else RUNNING

    return states


def at_steps(states: Mapping[str, str]) -> list[str]:
    """
    The steps an experiment is at, from the `states` of all: those open for a
    person, and the jobs that stopped or are running. A part has none once its
    last step is done. Nor is it at a running job that no step waits for (a sync
    file may never be processed).
    """
    awaited = {name for step in STEPS for name in step.after}
    last = {step.part: step.name for step in STEPS}

    return [
        step.name
        for step in STEPS
        if states[last[step.part]] != DONE
        and (
            states[step.name] in (OPEN, STOPPED)
            or states[step.name] == RUNNING
            and step.name in awaited
        )
    ]


def _newer(record: Mapping, than: Mapping) -> bool:
    """Whether `record` came after `than`, or is about the same call."""
    if "since" in record:
        return record["since"] >= str(than.get("called_at") or "")

    return (record.get("call_id") or 0) >= (than.get("call_id") or 0)


def status(part: str, states: Mapping[str, str], run: str = "") -> str:
    """
    Where an experiment is in `part`, from the `states` of its steps: at the
    first one not done, or `OVER` once the last one is. `run` is the test
    picked.
    """
    names = [step.name for step in STEPS if step.part == part]

    if states[names[-1]] == DONE:
        return OVER[part]

    name = next(name for name in names if states[name] != DONE)

    return SAYS[name, states[name]].format(run=run)


def why_closed(name: str, states: Mapping[str, str]) -> None | str:
    """
    What the step `name` waits for, from the `states` of all: the first step
    it comes after that is not done. `None` once it waits for none.
    """
    steps = {step.name: step for step in STEPS}
    waiting = [steps[one] for one in steps[name].after if states[one] != DONE]

    if not waiting:
        return None

    step, state = waiting[0], states[waiting[0].name]

    if isinstance(step, Decision):
        return FIRST[step.name]

    if state == CLOSED:
        return why_closed(step.name, states)

    ends = "stopped" if state == STOPPED else "is still running"

    return f"{FIRST[step.name]} {ends}"


def claim_text(name: str, found: Mapping) -> str:
    """
    What is said of a claim (`found`, by its `name`): that it waits for the
    cluster, or why it was refused. Blank for one that counts at once.
    """
    if found.get("failed"):
        return REFUSED[name].format(**found)

    waits = f"{CLAIMED[name]} (waiting for cluster)" if name in CLAIMED else ""

    return waits.format(**found)


def claim_status(part: str, claimed: Mapping[str, Mapping]) -> None | str:
    """
    What the status of an experiment says instead of `status` while one of its
    decisions in `part` waits for the cluster, or was refused: that of the last
    one `claimed` (by name, from `odyn.claims.pending_claims`). `None` without
    one.
    """
    decisions = [step for step in STEPS if isinstance(step, Decision)]
    parts = {step.claim or step.name: step.part for step in decisions}

    for name in sorted(claimed, key=lambda name: claimed[name].get("at") or 0)[::-1]:
        text = claim_text(name, claimed[name])

        # Running stopped jobs again is no step, and only for motion correction
        if text and parts.get(name, MCOR) == part:
            return text

    return None
