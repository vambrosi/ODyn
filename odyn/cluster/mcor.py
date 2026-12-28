"""
Submitting the three steps of motion correction (and what their jobs run):
Prepare, the sweep of test motion corrections, and the final correction
after a pick; runs asked again, and the mean images and Cellpose
candidates after an approval.
"""

from __future__ import annotations

import re
import shlex

from datetime import datetime
from pathlib import Path
from typing import Any

from ..database import Database
from ..groups import candidate_settings
from ..shared import read_json, write_json
from ..utils import logger
from .config import (
    BASELINE_RUN,
    CORRECTION_RUN,
    ClusterConfig,
    FINAL_STEP,
    JOBS_FOLDER,
    MCOR_FOLDER,
    PREPARE_STEP,
    SWEEPS_FOLDER,
    TIME_FORMAT,
    TickReport,
    cluster_folder,
)
from .records import (
    _step_records,
    experiment_owner,
    group_objective,
    group_paths,
    latest_approvals,
    latest_picks,
    latest_reruns,
    mcor_sweep_runs,
    step_jobs,
    sweep_tasks,
)
from .slurm import _mcor_script, _odyn_command, _sbatch


def sweep_grid_for(config: ClusterConfig, objective: None | int) -> None | dict:
    """
    The sweep grid for an experiment through `objective` (10, 20, ...): the
    one grid for all, or that objective's (`ClusterConfig.sweep_grid`), or
    `None` without one.
    """
    grid = config.sweep_grid

    if not grid:
        return None

    if "runs" in grid:  # one grid for every objective
        return grid

    return None if objective is None else grid.get(str(int(objective)))


def mcor_backfill(
    main_folder: str | Path,
    project: None | str,
    *,
    batch: int,
    objective: None | int = None,
    dry_run: bool = False,
) -> list[str]:
    """
    Submit Prepare (`submit_prepare`) for the next `batch` experiments of the
    database without one and not approved, oldest first. The tick then sends
    the sweep of each once its Prepare finished, as for a new experiment.
    `objective` keeps those through it. Each is recorded as its owner's
    (`experiment_owner`), whose QC page lists it. Returns what was done (or
    would be), a line each.

    Run it again for the next batch: what was submitted is not again.
    """
    db = Database(main_folder, project=project)
    prepared = step_jobs(main_folder, project, PREPARE_STEP)
    approved = latest_approvals(db)
    links = db.group_experiments
    sizes = links.index.value_counts()
    paths = db.experiments["exp_path"]
    done: list[str] = []
    sent = waiting = 0

    for group_id, exp_id in sorted(
        zip(links.index, links["exp_id"].astype(int)),
        key=lambda pair: str(paths[pair[1]]),
    ):
        group_id, where = int(group_id), str(paths[exp_id])

        if sizes[group_id] != 1 or group_id in prepared or group_id in approved:
            continue

        seen = group_objective(db, group_id)

        if objective is not None and seen != objective:
            continue

        if sent >= batch:
            waiting += 1
            continue

        what = f"{where} ({seen}x, group {group_id})"

        if dry_run:
            done.append(f"{what}: would submit Prepare")
            sent += 1
            continue

        try:
            job = submit_prepare(main_folder, project, group_id)
        except Exception as error:  # said, and the next one is tried
            done.append(f"{what}: {type(error).__name__}: {error}")
            continue

        sent += 1
        done.append(f"{what}: Prepare job {job}")

    if waiting:
        done.append(f"{waiting} more waiting for the next batch")

    return done


def _sweep_sent(folder: Path, group_id: int) -> bool:
    """Whether a sweep of `group_id` was submitted (its jobs recorded)."""
    try:
        sweep = read_json(folder / SWEEPS_FOLDER / f"g{group_id}.json")
    except (OSError, ValueError):
        return False

    return "array_job" in sweep


def submit_reruns(
    db: Database, project: None | str, report: TickReport, dry_run: bool
) -> None:
    """
    Submit again the jobs a `Group.run_again` call asked for, once each: the
    last final correction of the experiment (`CORRECTION_RUN`, with its
    pick; it goes on from where it stopped), and runs of its sweep. Each
    record keeps the call it ran (`rerun_call_id`), so a call is never run
    twice.
    """
    folder = cluster_folder(db.main_folder, project)
    finals = step_jobs(db.main_folder, project, FINAL_STEP)

    for group_id, rerun in sorted(latest_reruns(db).items()):
        call_id, names = rerun["call_id"], set(rerun["runs"])
        sweep_path = folder / SWEEPS_FOLDER / f"g{group_id}.json"
        last = finals.get(group_id)

        try:
            if (
                CORRECTION_RUN in names
                and last is not None
                and last.get("rerun_call_id") != call_id
            ):
                what = f"group {group_id}: final correction with {last['run']} again"

                if dry_run:
                    report.tests.append(f"would submit {what}")
                else:
                    job_id = submit_final(
                        db.main_folder,
                        project,
                        group_id,
                        {
                            "call_id": last["pick_call_id"],
                            "user": last["user"],
                            "run": last["run"],
                            "settings": last["settings"],
                        },
                        rerun_call_id=call_id,
                    )
                    report.tests.append(f"{what} submitted (job {job_id})")

            if names - {CORRECTION_RUN} and sweep_path.is_file():
                sweep = read_json(sweep_path)

                if sweep.get("rerun_call_id") != call_id:
                    what = f"group {group_id}: sweep runs again"

                    if dry_run:
                        report.tests.append(f"would submit {what}")
                    else:
                        jobs = rerun_sweep(db.main_folder, project, sweep, names)
                        sweep = read_json(sweep_path)
                        write_json(
                            sweep_path,
                            sweep
                            | {
                                "reruns": (sweep.get("reruns") or {}) | jobs,
                                "rerun_call_id": call_id,
                            },
                        )
                        report.tests.append(
                            f"{what} submitted ({', '.join(sorted(jobs))})"
                        )

        except Exception as error:  # the next tick tries again
            report.errors.append(
                f"group {group_id}: run again: {type(error).__name__}: {error}"
            )


def rerun_sweep(
    main_folder: str | Path, project: None | str, sweep: dict, names: set[str]
) -> dict[str, str]:
    """
    Submit again the runs `names` of `sweep` with its own job script, as one
    array of their tasks (see `sweep_tasks`). Returns each new job id, by
    run.
    """
    folder = cluster_folder(main_folder, project)
    script = folder / JOBS_FOLDER / f"mcor-sweep-g{sweep['group_id']}.sh"
    tasks = [
        (task, run["run"])
        for task, run in enumerate(sweep_tasks(sweep))
        if run["run"] in names
    ]

    if not tasks:
        return {}

    array = _sbatch(
        [
            f"--array={','.join(str(task) for task, _ in tasks)}",
            f"--output={folder.resolve() / JOBS_FOLDER}/%x-%A_%a.out",
            str(script),
        ],
        dry_run=False,
    )

    return {run: f"{array}_{task}" for task, run in tasks}


def submit_picks(
    db: Database, project: None | str, report: TickReport, dry_run: bool
) -> None:
    """
    Submit the final correction (`submit_final`) of each group whose latest
    pick (`latest_picks`) has none yet, with the picked settings, as the job
    of the user who picked them. A final correction names the pick it runs
    (`pick_call_id`), as a whole correction of `mcor/<group_id>.json` does;
    a pick that kept the last whole correction (`correct` false) needs none.
    """
    finals = step_jobs(db.main_folder, project, FINAL_STEP)
    folder = cluster_folder(db.main_folder, project) / MCOR_FOLDER

    for group_id, pick in sorted(latest_picks(db).items()):
        try:
            whole = read_json(folder / f"{group_id}.json")
        except (OSError, ValueError):
            whole = {}

        ran = [job.get("pick_call_id") for job in (finals.get(group_id, {}), whole)]

        if not pick["correct"] or pick["call_id"] in ran:
            continue

        what = f"final correction of group {group_id} with {pick['run']}"

        if dry_run:
            report.tests.append(f"would submit {what}")
            continue

        try:
            job_id = submit_final(db.main_folder, project, group_id, pick)
            report.tests.append(f"{what} submitted (job {job_id})")

        except Exception as error:  # the next tick tries again
            report.errors.append(f"{what}: {type(error).__name__}: {error}")


def submit_final(
    main_folder: str | Path,
    project: None | str,
    group_id: int,
    pick: dict,
    *,
    rerun_call_id: None | int = None,
    dry_run: bool = False,
) -> None | str:
    """
    Submit the final correction of `group_id`
    (`Group.final_motion_correction`) as a job, with the settings of `pick`
    (as `latest_picks` has it: its `call_id`, `run`, `settings`, and `user`,
    whose job it is): with `whole_time`, or `whole_pw_time` for piecewise
    rigid, and `whole_disk_gb` of scratch. Refused before
    `Group.prepare_mcor` ran. Writes the script to `jobs/` and the job to
    `mcor/<group_id>/final-<n>.json`, with the pick (`run`, `settings`,
    `pick_call_id`) and, for a job run again, `rerun_call_id`. Returns the
    job id (`None` in a dry run, which only writes and shows the script).
    """
    db = Database(main_folder, project=project)
    db.groups[group_id]._prepared()  # raises before Prepare
    config = ClusterConfig.read(main_folder)
    settings = candidate_settings(pick["settings"])
    job_id = _submit_group_job(
        main_folder,
        project,
        group_id,
        user=pick["user"],
        kind=FINAL_STEP,
        what=f"final motion correction with {pick['run']}",
        commands=("run-final",),
        dry_run=dry_run,
        resources={
            "time": config.whole_pw_time if settings["pw_rigid"] else config.whole_time,
            "disk_gb": config.whole_disk_gb,
        },
    )

    if job_id is not None:
        _record_job(
            db,
            group_id,
            FINAL_STEP,
            job_id,
            pick["user"],
            run=pick["run"],
            settings=settings,
            pick_call_id=pick["call_id"],
            **({} if rerun_call_id is None else {"rerun_call_id": rerun_call_id}),
        )

    return job_id


def run_final(
    main_folder: str | Path, project: None | str, group_id: int, user: str
) -> Path:
    """
    What the job of `submit_final` runs: `Group.final_motion_correction`
    with the pick of the last final correction recorded for `group_id`,
    `whole_batch_acqs` at a time when set, recorded as `user`. Returns
    `full/` of its test folder.
    """
    db = Database(main_folder, project=project, user=user)
    config = ClusterConfig.read(main_folder)
    folder = cluster_folder(main_folder, project)
    job = read_json(_step_records(folder, FINAL_STEP)[group_id])
    given = {**job["settings"], "label": f"{job['run']} (all)"}

    if config.whole_batch_acqs:
        given["batch_acqs"] = int(config.whole_batch_acqs)

    return db.groups[group_id].final_motion_correction(**given)


def submit_prepare(
    main_folder: str | Path,
    project: None | str,
    group_id: int,
    *,
    user: None | str = None,
    dry_run: bool = False,
) -> None | str:
    """
    Submit the first step of motion correction of `group_id`
    (`Group.prepare_mcor`) as a job, recorded as `user`'s: by default whoever
    added the experiment. It reads the raw TIFFs and writes videos, with
    `prepare_cpus`, `prepare_memory` and `prepare_time`, and no scratch disk.
    Writes the script to `jobs/` and the job to
    `mcor/<group_id>/prepare-<n>.json` (`n` counts the jobs sent). Returns
    the job id (`None` in a dry run, which only writes and shows the script).
    """
    db = Database(main_folder, project=project)

    if user is None:
        user = experiment_owner(db, group_id)

    config = ClusterConfig.read(main_folder)
    job_id = _submit_group_job(
        main_folder,
        project,
        group_id,
        user=user,
        kind=PREPARE_STEP,
        what="preparation for motion correction",
        commands=("run-prepare",),
        dry_run=dry_run,
        resources={
            "time": config.prepare_time,
            "cpus": config.prepare_cpus,
            "memory": config.prepare_memory,
            "scratch": False,
        },
    )

    if job_id is not None:
        _record_job(db, group_id, PREPARE_STEP, job_id, user)

    return job_id


def _record_job(
    db: Database, group_id: int, step: str, job_id: str, user: str, **more: Any
) -> None:
    """
    Record job `job_id` of `step` of `group_id`, for `user`, with `more`:
    in `mcor/<group_id>/<step>-<n>.json`, `n` one more than the last.
    """
    folder = cluster_folder(db.main_folder, db.project) / MCOR_FOLDER / str(group_id)
    sent = [
        int(found[1])
        for path in folder.glob(f"{step}-*.json")
        if (found := re.fullmatch(rf"{re.escape(step)}-(\d+)\.json", path.name))
    ]
    write_json(
        folder / f"{step}-{max(sent, default=0) + 1}.json",
        {
            "step": step,
            "group_id": group_id,
            "path": group_paths(db, group_id),
            "job_id": job_id,
            "user": user,
            "submitted_at": datetime.now().strftime(TIME_FORMAT),
            "state": "pending",
            **more,
        },
    )


def run_prepare(
    main_folder: str | Path, project: None | str, group_id: int, user: str
) -> Path:
    """
    What the job of `submit_prepare` runs: `Group.prepare_mcor`, with
    `by_condition`, recorded as `user`. Returns the path of `prepare.json`.
    """
    db = Database(main_folder, project=project, user=user)
    config = ClusterConfig.read(main_folder)

    return db.groups[group_id].prepare_mcor(by_condition=config.by_condition)


def submit_cellpose(
    main_folder: str | Path,
    project: None | str,
    group_id: int,
    *,
    user: str,
    dry_run: bool = False,
) -> None | str:
    """
    Submit what follows an approval of group `group_id` as one job, its calls
    recorded as made by `user`: the mean images of its approved acquisitions
    (`Group.save_mean_images`), then the Cellpose candidates in them
    (`Group.save_cellpose_candidates`, with the default model). Writes the
    script to `jobs/` and returns the job id (`None` in a dry run, which only
    writes and shows the script).
    """
    return _submit_group_job(
        main_folder,
        project,
        group_id,
        user=user,
        kind="cellpose",
        what="mean images and Cellpose candidates",
        commands=("mean-images", "cellpose"),
        dry_run=dry_run,
    )


def submit_traces(
    main_folder: str | Path,
    project: None | str,
    group_id: int,
    *,
    user: str,
    dry_run: bool = False,
) -> None | str:
    """
    Submit the ROI traces of group `group_id` as a job, on the last mask
    imported (`Group.save_roi_traces`), its call recorded as made by `user`.
    Writes the script to `jobs/` and returns the job id (`None` in a dry
    run, which only writes and shows the script).
    """
    return _submit_group_job(
        main_folder,
        project,
        group_id,
        user=user,
        kind="traces",
        what="ROI traces",
        commands=("traces",),
        dry_run=dry_run,
    )


def _submit_group_job(
    main_folder: str | Path,
    project: None | str,
    group_id: int,
    *,
    user: str,
    kind: str,
    what: str,
    commands: tuple[str, ...],
    dry_run: bool,
    resources: None | dict[str, Any] = None,
) -> None | str:
    """
    One job that runs the odyn `commands` on group `group_id` in turn, as
    `user`: the script `jobs/<kind>-g<id>.sh`, the job named
    `odyn-<kind>-<project>-g<id>`, with `resources` (`_mcor_script` options;
    by default the time of a whole correction, as it reads every
    acquisition, and nothing on scratch). Its job id, or `None` in a dry run.
    """
    db = Database(main_folder, project=project)
    config = ClusterConfig.read(main_folder)
    path = group_paths(db, group_id)
    where = f"group {group_id}" + (f" ({path})" if path else "")
    steps = [
        [*_odyn_command(main_folder, project), step, "--group", str(group_id)]
        + ["--user", user]
        for step in commands
    ]
    script = (
        cluster_folder(main_folder, project) / JOBS_FOLDER / f"{kind}-g{group_id}.sh"
    )
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        _mcor_script(
            main_folder,
            project,
            config,
            name=f"odyn-{kind}-{project or 'main'}-g{group_id}",
            about=f"{what[:1].upper()}{what[1:]} of {where} for {user}",
            command="\n".join(shlex.join(step) for step in steps),
            **(resources or {"time": config.whole_time, "disk_gb": 1}),
        )
    )
    job_id = _sbatch([str(script)], dry_run)

    if job_id is None:
        print(script.read_text())
        return None

    logger.info(f"Submitted the {what} of group {group_id} as job {job_id}.")

    return job_id


def submit_mcor_sweep(
    main_folder: str | Path,
    project: None | str,
    group_id: int,
    grid: None | dict[str, Any],
    *,
    user: None | str = None,
    time: None | str = None,
    dry_run: bool = False,
) -> None | str:
    """
    Submit a sweep of test motion corrections of `group_id`, to compare
    piecewise rigid settings: a rigid run (named "rigid") and every
    piecewise run of `grid` (none without one), all at once as one array
    job, the rigid run its task 0. Slurm runs as many as it allows and keeps
    the rest waiting. Refused before `Group.prepare_mcor` ran. The rigid run
    is left out when the last sweep of the experiment has it finished, which
    the record then keeps.

    Every run is a test on the test acquisitions of `prepare_mcor`, aligned
    to its reference, and writes its test video in the frames and the black
    and white of its raw video, so all the videos compare. No run writes
    `side_by_side.tif`, and the patches' shifts are kept in `shifts.npz` only
    with `"keep_patch_shifts": true` (for looking into the patches afterwards;
    large at small patches). Each run has its folder in the experiment's test
    folder (`Group.mcor_test_folder`).

    `grid` is (as a JSON file for the command line):
    ```json
    {"max_shift_um": [80, 80],
     "runs": [{"strides_um": [128, 128], "overlap_um": [64, 64],
               "max_deviation_um": 6}, ...]}
    ```
    A run is named from its settings (`s128_o64_d6`), or by its own `"run"`.

    Writes the job script to `jobs/` and the sweep to `sweeps/g<group>.json`,
    which the jobs read. Returns the job id (`None` in a dry run).
    """
    grid = grid or {}
    runs = [{"run": BASELINE_RUN}, *(sweep_runs(grid) if grid else [])]
    db = Database(main_folder, project=project)

    if user is None:
        user = experiment_owner(db, group_id)

    db.groups[group_id]._prepared()  # raises before Prepare
    config = ClusterConfig.read(main_folder)
    folder = cluster_folder(main_folder, project)
    sweep = folder / SWEEPS_FOLDER / f"g{group_id}.json"
    rigid = next(
        (
            run["job_id"]
            for run in mcor_sweep_runs(main_folder, project)
            if run["group_id"] == group_id
            and run["run"] == BASELINE_RUN
            and run["state"] == "finished"
        ),
        None,
    )
    first = 0 if rigid is None else 1

    if first == len(runs):
        raise ValueError(
            f"Group {group_id} has a finished rigid run, and the grid has no other run."
        )

    name = f"odyn-sweep-{project or 'main'}-g{group_id}"
    command = [
        *_odyn_command(main_folder, project),
        "run-mcor-sweep",
        "--sweep",
        str(sweep.resolve()),
    ]
    script = folder / JOBS_FOLDER / f"mcor-sweep-g{group_id}.sh"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        _mcor_script(
            main_folder,
            project,
            config,
            name=name,
            about=(
                f"One run of the sweep of group {group_id} "
                f"({group_paths(db, group_id)}), for {user}"
            ),
            command=shlex.join(command) + ' --task "${SLURM_ARRAY_TASK_ID}"',
            time=time or config.mcor_time,
        )
    )

    arguments = [
        f"--array={first}-{len(runs) - 1}",
        f"--output={folder.resolve() / JOBS_FOLDER}/%x-%A_%a.out",
        str(script),
    ]

    # Nothing recorded: the sweep before stays as it is
    if dry_run:
        _sbatch(arguments, dry_run)
        print(script.read_text())
        return None

    content = {
        "main_folder": str(Path(main_folder).resolve()),
        "project": project,
        "group_id": group_id,
        "user": user,
        "max_shift_um": list(grid.get("max_shift_um", [80, 80])),
        "keep_patch_shifts": bool(grid.get("keep_patch_shifts", False)),
        "runs": runs,
        # The finished rigid run of the sweep before, as if run again here
        **(
            {}
            if rigid is None
            else {"reruns": {BASELINE_RUN: rigid}, "states": {rigid: "finished"}}
        ),
    }
    write_json(sweep, content)  # before the jobs read it
    array = _sbatch(arguments, dry_run)
    write_json(
        sweep,
        content
        | {"array_job": array, "submitted_at": datetime.now().strftime(TIME_FORMAT)},
    )
    logger.info(
        f"Submitted the sweep of group {group_id}, {len(runs) - first} runs, as job "
        f"{array}."
    )

    return array


def sweep_runs(grid: dict[str, Any]) -> list[dict[str, Any]]:
    """
    The piecewise runs of a sweep's `grid`, each with its name, checked. A
    run needs its patches (`strides_um`, `overlap_um`, `max_deviation_um`)
    and may add `gsig_filt_um` (named `_g<um>`) or `shifts_opencv` (`_cv`).
    """
    required = {"strides_um", "overlap_um", "max_deviation_um"}
    known = required | {"run", "gsig_filt_um", "shifts_opencv"}
    runs = []

    for given in grid.get("runs", []):
        unknown = sorted(set(given) - known)

        if unknown:
            raise ValueError(
                f"Unknown run settings {', '.join(unknown)}. The known ones are "
                f"{', '.join(sorted(known))}."
            )

        missing = sorted(required - set(given))

        if missing:
            raise ValueError(f"A run has no {', '.join(missing)}: {given}.")

        run = {
            "strides_um": list(given["strides_um"]),
            "overlap_um": list(given["overlap_um"]),
            "max_deviation_um": given["max_deviation_um"],
        }
        name = (
            f"s{_short(run['strides_um'])}_o{_short(run['overlap_um'])}"
            f"_d{_short([run['max_deviation_um']])}"
        )

        if given.get("gsig_filt_um") is not None:
            run["gsig_filt_um"] = given["gsig_filt_um"]
            name += f"_g{_short([run['gsig_filt_um']])}"
        elif given.get("shifts_opencv"):
            run["shifts_opencv"] = True
            name += "_cv"

        run["run"] = given.get("run") or name
        runs.append(run)

    if not runs:
        raise ValueError("The grid has no runs.")

    names = [run["run"] for run in runs]
    repeated = sorted(
        {n for n in names if names.count(n) > 1} | {BASELINE_RUN} & set(names)
    )

    if repeated:
        raise ValueError(
            f"Run names must differ, and not be {BASELINE_RUN!r}: "
            f"{', '.join(repeated)}."
        )

    return runs


def _short(values: list[float]) -> str:
    """`[128, 128]` as "128", `[128, 96]` as "128x96", `[2.5]` as "2.5"."""
    text = [f"{v:g}" for v in values]

    return text[0] if len(set(text)) == 1 else "x".join(text)


def run_mcor_sweep(sweep: str | Path, task: int) -> Path:
    """
    What a sweep's job runs: run `task` of the sweep in `sweep` (see
    `sweep_tasks`), recorded as the sweep's user. Returns its folder.
    """
    content = read_json(sweep)
    db = Database(
        content["main_folder"], project=content["project"], user=content["user"]
    )
    settings = dict(sweep_tasks(content)[task])
    run = settings.pop("run")

    return db.groups[int(content["group_id"])].test_motion_correction(
        **settings,
        run=run,
        pw_rigid=bool(settings),  # the rigid run has only its name
        max_shift_um=content["max_shift_um"],
        keep_patch_shifts=bool(content.get("keep_patch_shifts", False)),
    )
