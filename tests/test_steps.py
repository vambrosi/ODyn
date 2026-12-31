"""
The pipeline as a list: its order, and the rule that says how far each step of
an experiment is, from its last records.
"""

import pandas as pd
import pytest

from odyn.claims import STEPS as CLAIMS
from odyn.qc import step_records
from odyn.steps import (
    CLAIMED,
    MCOR,
    REFUSED,
    SEGMENTATION,
    STEPS,
    Job,
    at_steps,
    claim_status,
    in_order,
    progress,
    status,
    why_closed,
)


def job(name, *after):
    return Job(name, "analysis", after=after)


def test_a_step_follows_all_those_it_waits_for():
    names = [step.name for step in STEPS]
    assert names[:4] == ["added", "sync", "prepare", "raw"]  # two at once
    assert all(names.index(b) < names.index(s.name) for s in STEPS for b in s.after)

    # A step reached early by a short way waits for the long one. Those of a
    # level stay as given
    steps = [job("traces", "sync", "rois"), job("sync"), job("rois", "mean")]
    steps += [job("figure", "traces"), job("mean", "raw"), job("raw")]
    assert [step.name for step in in_order(steps)] == [
        *("sync", "raw"),
        "mean",
        "rois",
        "traces",
        "figure",
    ]

    with pytest.raises(ValueError, match="waiting for each other.*: a, b"):
        in_order([job("a", "b"), job("b", "a"), job("c")])


def test_the_motion_correction_goes_step_by_step():
    def at(prepare=None, runs=(), final=None, of=5, **found):
        """The status of an experiment, and why the tests are closed."""
        rows = [("sweep", state, None) for state in runs]
        rows += [] if prepare is None else [("prepare", prepare, None)]
        rows += [] if final is None else [("final", final, of)]
        jobs = pd.DataFrame(rows, columns=["step", "state", "pick_call_id"])
        summary = {name: {"1": one} for name, one in found.items()}
        states = progress(step_records(summary, 1, jobs))

        return status(MCOR, states, "s128"), why_closed("pick", states)

    raw = {"raw_checks": {"call_id": 4, "excluded": []}}
    picked = {**raw, "picks": {"call_id": 5, "run": "s128"}}
    first = "Finish the raw check first"

    # The raw check and the sweep both wait for Prepare, and a pick for both
    assert at("running") == ("preparing", first)
    assert at("timeout") == ("prepare stopped", first)
    assert at("running", **raw) == ("preparing", "Prepare is still running")
    assert at("finished") == ("ready for raw check", first)
    assert at("finished", ["finished"]) == ("ready for raw check", first)
    assert at("finished", **raw) == ("testing", "The sweep is still running")
    assert at("finished", ["stopped", "waiting"], **raw)[0] == "testing"
    ended = at("finished", ["stopped", "timeout"], **raw)
    assert ended == ("sweep stopped", "The sweep stopped")
    assert at("finished", ["finished", "running"], **raw) == ("ready to pick", None)

    # Before Prepare was a job of its own: its video is there
    assert at(None, ["finished"]) == ("ready for raw check", first)

    # The final correction of the pick, not of an earlier one
    done = "finished", ["finished"]
    assert at(*done, **picked)[0] == "correcting with s128"
    assert at(*done, "not finished", **picked)[0] == "correcting with s128"
    assert at(*done, "finished", of=3, **picked)[0] == "correcting with s128"
    assert at(*done, "finished", of=None, **picked)[0] == "correcting with s128"
    assert at(*done, "cancelled", **picked)[0] == "correction with s128 stopped"
    assert at(*done, "finished", **picked)[0] == "ready for final check"

    # An approval ends it, whatever came before, until another pick
    assert at(*done, **picked, approvals={"call_id": 7})[0] == "approved"
    assert at(approvals={"call_id": 7}, runs=["stopped"])[0] == "approved"
    again = {**picked, "picks": {"call_id": 9, "run": "s128"}}
    assert at(*done, **again, approvals={"call_id": 7})[0] == "correcting with s128"


def test_the_segmentation_goes_step_by_step():
    summary = {"approvals": {"1": {"call_id": 10, "called_at": "2026-11-17 10:00:00"}}}
    made = summary.setdefault("segmentation", {}).setdefault("1", {})

    def call(call_id, state="done", at="2026-11-17 11:00:00"):
        return {"call_id": call_id, "state": state, "called_at": at, "user": "bob"}

    def ended(state, since="2026-11-17 12:00:00"):
        return {"state": state, "since": since}

    def now():
        return status(SEGMENTATION, progress(step_records(summary, 1)))

    assert now() == "finding candidates"

    # Candidates of an earlier approval do not count. A failed call, or a job
    # that ended unfinished since the approval, stops them
    made["candidates"] = call(9)
    assert now() == "finding candidates"
    made["means"] = call(11, "failed")
    assert now() == "candidates stopped"
    made["means"] = call(11)
    made["jobs"] = {"cellpose": ended("timeout")}
    assert now() == "candidates stopped"
    made["jobs"] = {"cellpose": ended("timeout", since="2026-11-16 09:00:00")}
    assert now() == "finding candidates"
    made["candidates"] = call(12)
    assert now() == "ready to curate"

    # ROIs recorded: their traces, a check of them, then done
    made["rois"] = call(13, "failed")
    assert now() == "ready to curate"
    made["rois"] = call(13)
    assert now() == "extracting traces"
    made["jobs"] = {"traces": ended("out_of_memory")}
    assert now() == "traces stopped"
    made["traces"] = call(14, "failed")
    assert now() == "traces stopped"
    made["traces"] = call(15)
    assert now() == "ready to check traces"
    made["checked"] = call(16)
    assert now() == "done"

    # A step done again puts those after it out of date
    made["traces"] = call(17)
    assert now() == "ready to check traces"
    made["candidates"] = call(18)
    assert now() == "ready to curate"
    summary["picks"] = {"1": {"call_id": 19}}
    assert now() == "motion correction checked again"


def test_an_experiment_can_be_at_several_steps():
    def at(**states):
        """Where it is with these `states`, and every other step done."""
        done = {step.name: "done" for step in STEPS}

        return at_steps(done | states)

    after = {"final": "closed", "approve": "closed"}
    assert at() == []
    assert at(raw="open", sweep="running", pick="closed", **after) == ["raw", "sweep"]
    assert at(sync="stopped", final="stopped", approve="closed") == ["sync", "final"]

    # A sync file never processed keeps no other step waiting
    assert at(sync="running", checked="open") == ["checked"]

    # Approved, it needs no raw check anymore
    assert at(raw="open") == []
    assert at(raw="open", approve="open") == ["raw", "approve"]


def test_a_decision_shows_until_the_cluster_records_it():
    raw = {"user": "bob", "excluded": [4]}
    pick = {"user": "bob", "run": "rigid", "at": 5.0}
    refused = {"user": "carol", "run": "s64", "failed": "still correcting"}
    rois = {"user": "ana", "rois": 3, "at": 9.0}

    def says(part=MCOR, **claimed):
        return claim_status(part, claimed)

    # A raw check only changes what comes after it
    assert says(raw=raw) is None and says() is None
    assert says(raw=raw, pick=pick) == "rigid picked by bob (waiting for cluster)"
    assert says(pick=refused) == "refused pick: still correcting"
    again = says(again={"user": "dan", "runs": ["rigid"], "at": 1.0})
    assert again == "run again by dan (waiting for cluster)"

    # Each part shows its own, and the last one made
    checked = {"user": "bob", "path": "outputs/t.h5", "at": 7.0}
    assert says(rois=rois) is None and says(SEGMENTATION, pick=pick) is None
    submitted = "submitted by ana (waiting for cluster)"
    assert says(SEGMENTATION, rois=rois, traces=checked) == submitted
    waiting = "traces checked by bob (waiting for cluster)"
    assert says(SEGMENTATION, traces=checked) == waiting
    late = {**checked, "failed": "newer traces saved since"}
    why = "refused traces check: newer traces saved since"
    assert says(SEGMENTATION, traces=late) == why

    # Every claim has its words, and one of another version is left out
    assert set(REFUSED) == set(CLAIMS) == {"raw", *CLAIMED}
    assert says(deleted={"user": "ana"}) is None
