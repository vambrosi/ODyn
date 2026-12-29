"""
The cluster side: requests from other computers, and the `tick` that applies
them and does what the database is waiting for.

Workstations cannot start cluster jobs (logging in takes a password and Duo),
so anything that has to run there is left as a request file on the share,
and a short `tick` on the cluster applies it. A tick also adds the submitted
drafts whose recordings finished copying (`odyn.drafts.submissions`),
submits the first step of motion correction of each experiment it added
(`submit_prepare`) and, once that finished, its sweep of test motion
corrections (`submit_mcor_sweep`), and a final correction for each test
picked in the app (`submit_final`), records the QC decisions made in the app
(after an approval, it submits the mean images and Cellpose candidates of
the group as one job, `submit_cellpose`, and after ROIs their traces,
`submit_traces`), processes the sync files that arrived since their
experiment was added, writes a heartbeat, and (as a chain) submits the next
tick. Everything a tick does is safe to repeat, so a tick that ran twice, or
not at all for a day, only delays work.

Files, per database (`main` or the project's name), in
`<main_folder>/.odyn/cluster/<name>/`:
- `requests/` holds the requests waiting, `requests/done/` the applied ones
and `requests/failed/` the refused ones, each with the reason;
- `submissions/` holds the submitted drafts not added yet, each with its
state, and `submissions/done/` the ones added;
- `heartbeat.json` says when the last tick ran and what it did (and, after
a crash, the error: `record_crash`), and `tick.log` keeps a line per tick;
- `claims/` holds the QC decisions made in the app, waiting for the tick to
record them (`odyn.claims`), and `claims/done/` the recorded ones;
- `qc.json` is what the QC page shows (`odyn.qc`), rebuilt by each tick and
as each test or sweep job ends;
- `seen.json` is what each sync folder looked like when a tick last tried it;
- `jobs/` holds the job scripts and their output;
- `mcor/` has a folder per group with a record of each job of a step of its
motion correction (`<group_id>/<step>-<n>.json`, for `prepare`, `sweep` and
`final`: the job, who it is for, when, its state, for a sweep each run with
its settings, job and state, and for a final correction the pick it runs);
- `migrated/` keeps the records of the earlier flow (`mcor/<group_id>.json`,
`sweeps/g<group_id>.json`) once `migrate-mcor` turned them into these;
- `STOP` stops the chain (the running tick does not submit the next one).

The cluster's own settings (partition and account, conda environment, chain
interval) are in `<main_folder>/.odyn/cluster.json`, see `ClusterConfig`.

**COMMAND LINE**
```
python -m odyn.cluster <main_folder> [--project NAME] tick [--dry-run]
python -m odyn.cluster <main_folder> start [--every MINUTES] [--dry-run]
python -m odyn.cluster <main_folder> stop
python -m odyn.cluster <main_folder> status
python -m odyn.cluster <main_folder> request process_sync exp_id=12
python -m odyn.cluster <main_folder> prepare --group 7 [--dry-run]
python -m odyn.cluster <main_folder> mcor-sweep --group 7 --grid grid.json
python -m odyn.cluster <main_folder> mcor-backfill --batch 4 [--objective 20]
python -m odyn.cluster <main_folder> migrate-mcor [--dry-run]
python -m odyn.cluster <main_folder> full-previews --group 7 --user ana
python -m odyn.cluster <main_folder> full-report --group 7 [--group 8 ...]
python -m odyn.cluster <main_folder> full-report --missing
python -m odyn.cluster <main_folder> mean-images --group 7 [--group 8 ...] [--all-saved]
python -m odyn.cluster <main_folder> mean-images --missing
python -m odyn.cluster <main_folder> cellpose --group 7 [--model cpsam] [--tile-um 200]
python -m odyn.cluster <main_folder> cellpose --missing
python -m odyn.cluster <main_folder> traces --group 7 [--group 8 ...]
python -m odyn.cluster <main_folder> traces --stale [--submit]
```
`prepare` submits the first step of motion correction of a group as a job
(`Group.prepare_mcor`: its test acquisitions, reference and raw videos),
which every test of a sweep (`mcor-sweep`) and the final correction need;
`mcor-backfill` submits it for the next experiments without one, and the
tick then sweeps them. A final correction follows a pick in the app.
`migrate-mcor` turns the records and test folders of the earlier flow into
those of the three steps, once (`odyn.cluster.migrate`).
`full-previews` writes the full run's videos of a group corrected before
they were written (`Group.save_full_previews`), and `full-report` the
report on every acquisition (`Group.full_report`; `--missing` lists the
groups without one), and `mean-images` the mean image of each corrected
acquisition and their average (`Group.save_mean_images`; `--missing` lists
the groups without them, `--all-saved` takes the acquisitions not approved
yet too); run them on a node (`srun`), as they read every acquisition.
`cellpose` finds the cell candidates in the mean image of a group
(`Group.save_cellpose_candidates`; `--missing` lists the groups with a mean
image and none), with the model weights in `.odyn/segmentation/` of the main
folder: `cpsam` for a group of experiments annotated deep, `cpdino` for the
others, unless `--model` says. Run it on a node too (a GPU is not needed).
After an approval in the app, the tick runs both for the group, as one job.
`traces` saves the ROI traces of a group, on the last mask imported
(`Group.save_roi_traces`); the tick runs it after it records ROIs submitted
in the app. `--stale` lists the groups whose newest traces an older version
saved (`TRACES_VERSION`), and `--submit` sends a job for each group given or
listed instead of running here.

The code, by part: `config` (folders and settings), `slurm` (jobs and
their states), `messages` (requests and claims), `records` (the job
records, and the decisions in the database), `mcor` (submitting Prepare,
sweeps and final corrections), `tick` (the tick, its chain and `status`),
`migrate` (`migrate-mcor`) and `cli` (the command line). The names below come
from here, whichever part holds them.

**PYTHON**
```python
from odyn.cluster import send_request, tick

send_request(main_folder, "process_sync", project="main-sync", exp_id=12)
report = tick(main_folder, project="main-sync")
```
"""

from .config import (
    BASELINE_RUN,
    ClusterConfig,
    ENDED,
    FINAL_STEP,
    PREPARE_STEP,
    SHARE_UMASK,
    STEPS,
    SWEEP_STEP,
    TIME_FORMAT,
    TickReport,
    cluster_folder,
)
from .messages import apply_claims, pending_requests, send_request
from .records import (
    archive_approved,
    experiment_owner,
    groups_with_stale_traces,
    groups_without_cellpose_candidates,
    groups_without_full_report,
    groups_without_mean_images,
    last_runs,
    latest_approvals,
    latest_candidates,
    latest_picks,
    pick_candidate,
    record_job_states,
    record_rois,
    segmentation_states,
    step_jobs,
)
from .mcor import (
    mcor_backfill,
    run_final,
    run_mcor_sweep,
    run_prepare,
    submit_cellpose,
    submit_final,
    submit_mcor_sweep,
    submit_prepare,
    submit_reruns,
    submit_traces,
    sweep_grid_for,
    sweep_runs,
)
from .migrate import migrate_mcor
from .tick import (
    crashed,
    heartbeat,
    record_crash,
    start_chain,
    status,
    stop_chain,
    tick,
    tick_script,
)
from .cli import main

__all__ = [
    "BASELINE_RUN",
    "ClusterConfig",
    "ENDED",
    "FINAL_STEP",
    "PREPARE_STEP",
    "SHARE_UMASK",
    "STEPS",
    "SWEEP_STEP",
    "TIME_FORMAT",
    "TickReport",
    "apply_claims",
    "archive_approved",
    "cluster_folder",
    "crashed",
    "experiment_owner",
    "groups_with_stale_traces",
    "groups_without_cellpose_candidates",
    "groups_without_full_report",
    "groups_without_mean_images",
    "heartbeat",
    "last_runs",
    "latest_approvals",
    "latest_candidates",
    "latest_picks",
    "main",
    "mcor_backfill",
    "migrate_mcor",
    "pending_requests",
    "pick_candidate",
    "record_crash",
    "record_job_states",
    "record_rois",
    "run_final",
    "run_mcor_sweep",
    "run_prepare",
    "segmentation_states",
    "send_request",
    "start_chain",
    "status",
    "step_jobs",
    "stop_chain",
    "submit_cellpose",
    "submit_final",
    "submit_mcor_sweep",
    "submit_prepare",
    "submit_reruns",
    "submit_traces",
    "sweep_grid_for",
    "sweep_runs",
    "tick",
    "tick_script",
]
