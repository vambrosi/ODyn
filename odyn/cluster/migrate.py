"""
`migrate-mcor`: what the earlier flow of motion correction left on the
share, in the shape of the three steps (`odyn.cluster.mcor`). Run it once
for each database, while none of the jobs of that flow runs; run again, it
finds nothing to do.

That flow kept one record per group in `mcor/<group_id>.json` (its last
test, whole test or whole correction after a pick, each replacing the one
before) and one in `sweeps/g<group_id>.json` (its last sweep). Each becomes
records in `mcor/<group_id>/` and then moves to `migrated/` in the cluster
folder:
- a whole correction (`whole`) becomes the record of a final correction,
  with the pick it ran, or the latest pick when that pick kept it
  (`{"correct": false}`);
- a sweep becomes the record of a sweep, each run with the job that ran it
  last;
- the report a test left at the top of the test folder moves into `rigid/`
  when it is of a rigid run and no sweep wrote `rigid/`, its record then
  also the record of a sweep of the rigid run alone; any other file at the
  top moves into `migrated/` of the test folder.
"""

from __future__ import annotations

from pathlib import Path

from ..database import Database
from ..groups import (
    FULL_FOLDER,
    PREPARE_FILE,
    RAW_PREVIEW_FOLDER,
    candidate_settings,
    mcor_test_folder,
)
from ..shared import read_json, write_json
from .config import (
    BASELINE_RUN,
    FINAL_STEP,
    MCOR_FOLDER,
    SWEEP_STEP,
    cluster_folder,
)
from .mcor import _record_path, _sweep_run
from .records import group_paths, latest_picks

MIGRATED_FOLDER = "migrated"
SWEEPS_FOLDER = "sweeps"  # where the sweeps were recorded


def migrate_mcor(
    main_folder: str | Path, project: None | str, *, dry_run: bool = False
) -> list[str]:
    """
    Turn the records and test folders of each group into the shape of the
    three steps (see above). Returns what was done (or would be, in a dry
    run, which changes nothing), a line per group with something to do, and
    what was left alone and why.
    """
    db = Database(main_folder, project=project)
    folder = cluster_folder(main_folder, project)
    tests = _old_records(folder / MCOR_FOLDER, "")
    sweeps = _old_records(folder / SWEEPS_FOLDER, "g")
    groups = set(db.group_experiments.index.astype(int))
    acquisitions = db.acquisitions
    kept = _picks_kept(db)
    lines = []

    for group_id in sorted(groups | set(tests) | set(sweeps)):
        if group_id not in groups:
            lines += [
                f"{path.relative_to(folder)}: left alone, no group {group_id}"
                for path in (tests.get(group_id), sweeps.get(group_id))
                if path is not None
            ]
            continue

        top = mcor_test_folder(db, group_id, acquisitions)
        done = _migrate_group(
            db,
            folder,
            group_id,
            tests.get(group_id),
            sweeps.get(group_id),
            top,
            kept.get(group_id),
            dry_run,
        )

        if done:
            lines.append(f"group {group_id} ({group_paths(db, group_id)}):")
            lines += [f"  {line}" for line in done]

    return lines or ["nothing to migrate"]


def _old_records(folder: Path, prefix: str) -> dict[int, Path]:
    """The files `<prefix><group_id>.json` in `folder`, by group."""
    return {
        int(path.stem[len(prefix) :]): path
        for path in folder.glob(f"{prefix}*.json")
        if path.stem[len(prefix) :].isdigit()
    }


def _picks_kept(db: Database) -> dict[int, int]:
    """
    The latest pick of each group that kept the last whole correction
    (`{"correct": false}`), by group: its call.
    """
    picks = latest_picks(db)

    if not picks:
        return {}

    outputs = db.calls["call_output"]

    return {
        group_id: pick["call_id"]
        for group_id, pick in picks.items()
        if outputs[pick["call_id"]].get("correct") is False
    }


def _migrate_group(
    db: Database,
    folder: Path,
    group_id: int,
    test: None | Path,
    sweep: None | Path,
    top: Path,
    kept: None | int,
    dry_run: bool,
) -> list[str]:
    """
    Migrate one group: its test record (`mcor/<group_id>.json`), its sweep
    record (`sweeps/g<group_id>.json`), the files at the top of its test
    folder `top`. `kept` is the call of its latest pick when that pick
    kept the last whole correction. Returns what was done, a line each.
    """
    records: list[tuple[str, dict]] = []  # each with where it comes from
    lines = []
    mine = folder / MCOR_FOLDER / str(group_id)
    recorded = [read_json(path) for path in sorted(mine.glob("*.json"))]
    files = sorted(
        path
        for path in (top.iterdir() if top.is_dir() else [])
        if path.is_file()
        and path.name != PREPARE_FILE
        and not path.name.startswith(".")
    )

    if (top / BASELINE_RUN).exists():
        why = "rigid/ is there"
    elif not _rigid_report(top):
        why = "no report of a rigid run at the top"
    else:
        why = ""

    if sweep is not None:
        swept = read_json(sweep)
        origin = sweep.relative_to(folder).as_posix()

        if "array_job" in swept:
            records.append((origin, _sweep_record(db, group_id, swept)))
        else:
            lines.append(f"{origin}: never submitted, nothing to record")

    if test is not None:
        old = read_json(test)
        origin = test.relative_to(folder).as_posix()
        common = {
            "group_id": group_id,
            "path": old.get("path") or group_paths(db, group_id),
            "job_name": f"odyn-mcor-{db.project or 'main'}-g{group_id}",
            "job_id": str(old["job_id"]),
            "user": old["user"],
            "submitted_at": old["submitted_at"],
        }
        state = old.get("state", "unknown")
        settings = old.get("settings") or {}
        again = {key: old[key] for key in ("rerun_call_id",) if key in old}

        if old.get("whole"):
            pick = old.get("pick_call_id")

            if kept is not None and kept > (pick or 0):
                pick = kept

            final = {
                "step": FINAL_STEP,
                **common,
                "state": state,
                "run": (old.get("label") or BASELINE_RUN).removesuffix(" (all)"),
                "settings": candidate_settings(settings),
                "pick_call_id": pick,
            }
            records.append((origin, final | again))

        # A test, or a whole test, wrote the report at the top; a pick did not
        if files and not why and not old.get("label"):
            rigid = _sweep_run(
                {"run": BASELINE_RUN}, settings.get("max_shift_um", [80, 80]), False
            )
            runs = [{**rigid, "job_id": common["job_id"], "state": state}]
            records.append(
                (origin, {"step": SWEEP_STEP, **common, "runs": runs} | again)
            )
        elif not old.get("whole"):
            lines.append(f"{origin}: a test alone, not recorded ({why or 'no files'})")

    numbers: dict[str, int] = {}

    for origin, record in sorted(records, key=lambda one: one[1]["submitted_at"]):
        step = record["step"]
        steps = [r for r in recorded if r["step"] == step]

        if any(r.get("migrated_from") == origin for r in steps):
            lines.append(f"{origin}: its {step} record is there already")
            continue

        if any("migrated_from" not in r for r in steps):
            lines.append(f"{origin}: no {step} record, the group has its own")
            continue

        n = numbers.get(step) or int(
            _record_path(folder, group_id, step).stem[len(step) + 1 :]
        )
        numbers[step] = n + 1
        path = mine / f"{step}-{n}.json"
        lines.append(
            f"{origin} -> {path.relative_to(folder).as_posix()}{_about(record)}"
        )

        if not dry_run:
            write_json(path, {**record, "migrated_from": origin})

    for path in (test, sweep):
        if path is not None:
            moved = folder / MIGRATED_FOLDER / path.relative_to(folder)
            lines.append(
                f"{path.relative_to(folder).as_posix()} -> "
                f"{moved.relative_to(folder).as_posix()}"
            )

            if not dry_run:
                moved.parent.mkdir(parents=True, exist_ok=True)
                path.rename(moved)

    if files:
        target = top / (MIGRATED_FOLDER if why else BASELINE_RUN)
        taken = [path.name for path in files if (target / path.name).exists()]
        line = f"{len(files) - len(taken)} files at the top of the test folder -> "
        line += f"{target.name}/" + (f" ({why})" if why else "")

        if taken:
            line += f"; left at the top, as {target.name}/ has them: {', '.join(taken)}"

        lines.append(line)

        if not dry_run:
            target.mkdir(exist_ok=True)

            for path in files:
                if path.name not in taken:
                    path.rename(target / path.name)

    # Folders no job of the group wrote, as far as its records say
    named = {RAW_PREVIEW_FOLDER, FULL_FOLDER, MIGRATED_FOLDER}
    named |= {
        run["run"]
        for record in [*recorded, *(record for _, record in records)]
        if record["step"] == SWEEP_STEP
        for run in record["runs"]
    }
    others = sorted(
        f"{path.name}/"
        for path in (top.iterdir() if top.is_dir() else [])
        if path.is_dir() and path.name not in named
    )

    if others and lines:
        lines.append(f"left alone, no job recorded: {', '.join(others)}")

    return lines


def _sweep_record(db: Database, group_id: int, sweep: dict) -> dict:
    """
    A sweep of `sweeps/g<group_id>.json` as the record of a sweep: each run
    with the job that ran it last (`reruns`) and its state. The rigid run
    was a job apart (`baseline_job`, the others from task 1), or task 0.
    """
    runs = list(sweep["runs"])
    array = sweep["array_job"]
    jobs = [f"{array}_{task}" for task in range(len(runs))]

    if "baseline_job" in sweep:
        runs.insert(0, {"run": BASELINE_RUN})
        jobs = [
            str(sweep["baseline_job"]),
            *(f"{array}_{n}" for n in range(1, len(runs))),
        ]

    reruns = sweep.get("reruns") or {}
    jobs = [str(reruns.get(run["run"], job)) for run, job in zip(runs, jobs)]
    states = sweep.get("states") or {}
    shift = sweep.get("max_shift_um", [80, 80])
    keep = sweep.get("keep_patch_shifts", False)
    record = {
        "step": SWEEP_STEP,
        "group_id": group_id,
        "path": group_paths(db, group_id),
        "job_name": f"odyn-sweep-{db.project or 'main'}-g{group_id}",
        "job_id": str(array),
        "user": sweep["user"],
        "submitted_at": sweep["submitted_at"],
        "runs": [
            {
                **_sweep_run(run, shift, keep),
                "job_id": job,
                "state": states.get(job, "unknown"),
            }
            for run, job in zip(runs, jobs)
        ],
    }

    return record | {key: sweep[key] for key in ("rerun_call_id",) if key in sweep}


def _rigid_report(top: Path) -> bool:
    """Whether the report at the top of a test folder is of a rigid run."""
    try:
        return read_json(top / "metrics.json")["settings"]["pw_rigid"] is False
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _about(record: dict) -> str:
    """A few words on a record, for the lines of `migrate_mcor`."""
    if record["step"] == FINAL_STEP:
        pick = record["pick_call_id"]
        return f" ({record['run']}, {'no pick' if pick is None else f'pick {pick}'})"

    return f" ({', '.join(run['run'] for run in record['runs'])})"
