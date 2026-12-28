"""
Where the cluster keeps its files, its settings (`ClusterConfig`), and
what a tick reports (`TickReport`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

from ..shared import read_json
from ..utils import ODYN_FOLDER, database_path

CLUSTER_FOLDER = "cluster"
CONFIG_FILE = "cluster.json"
REQUESTS_FOLDER = "requests"
JOBS_FOLDER = "jobs"
HEARTBEAT_FILE = "heartbeat.json"
LOG_FILE = "tick.log"
STOP_FILE = "STOP"
SEEN_FILE = "seen.json"
MCOR_FOLDER = "mcor"
# The step of motion correction a job record in `mcor/<group_id>/` is of
PREPARE_STEP = "prepare"
SWEEPS_FOLDER = "sweeps"
# The rigid run of a sweep (its task 0), which every other run is compared
# with
BASELINE_RUN = "rigid"

# The name `Group.run_again` gives the whole correction of the experiment,
# as opposed to the runs of its sweep
CORRECTION_RUN = "correction"

# A sync file this recent may still be arriving (one copied by hand has no
# temporary name), so it waits for the next tick
SETTLE_S = 300

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

# Files written on the share from the cluster must stay writable by the lab's
# group: the computers in the lab reach the share through it (SMB), and a
# file the group cannot write (a database, a request) breaks the app there.
# A umask of 0027 (a common default) leaves the group read-only
SHARE_UMASK = 0o007


def cluster_folder(main_folder: str | Path, project: None | str = None) -> Path:
    """The folder of one database's requests, heartbeat and jobs."""
    database_path(main_folder, project)  # checks the project name

    return Path(main_folder) / ODYN_FOLDER / CLUSTER_FOLDER / (project or "main")


@dataclass
class ClusterConfig:
    """
    How jobs run on the cluster, read from `.odyn/cluster.json` (every key is
    optional; what is left out keeps the default below).

    **EXAMPLE** `cluster.json`
    ```json
    {"partition": "batch", "conda_env": "caiman", "every_minutes": 30}
    ```

    On an account of its own, saving long acquisitions one at a time:
    ```json
    {"partition": "basic", "account": "basic", "qos": "basic",
     "whole_batch_acqs": 1}
    ```
    """

    partition: str = "batch"
    # The Slurm account and QOS every job is charged to (`--account`,
    # `--qos`), ticks included. Left out, Slurm uses the default of whoever
    # submits, which may be none
    account: None | str = None
    qos: None | str = None
    conda_sh: str = "$HOME/miniforge3/etc/profile.d/conda.sh"
    conda_env: str = "caiman"
    every_minutes: int = 30
    # Read and not used, so that a `cluster.json` naming them still reads
    whole_new_experiments: bool = True
    test_new_experiments: bool = True
    # The grid of the sweep the tick submits once Prepare of a group
    # finished (as `submit_mcor_sweep` takes it; without one, the rigid run
    # alone), each run with `sweep_time` (default: `mcor_time`). The sizes
    # depend on the objective, so it can be one grid per objective instead:
    # {"20": grid, "10": grid} (see `sweep_grid_for`)
    sweep_grid: None | dict = None
    sweep_time: None | str = None
    # Prepare takes the test acquisitions, and the reference its frames,
    # from every condition alike (the acquisition annotation `condition`, as
    # before and after anesthesia): a share of each, spread over it, and so
    # does a whole correction for its report. Experiments with one
    # condition, or none, are not affected
    by_condition: bool = True
    # Days after an approval its tests are kept on the share, before the tick
    # keeps their numbers in `processed/mcor/report/` and deletes the rest
    keep_tests_days: float = 7.0
    tick_cpus: int = 1
    tick_memory: str = "8G"
    tick_time: str = "0:30:00"
    mcor_cpus: int = 12
    mcor_memory: str = "96G"
    mcor_time: str = "4:00:00"
    mcor_disk_gb: int = 128  # the node's scratch disk, for caiman's temporary files
    # A whole correction: longer, and more scratch (a batch of 40 acquisitions
    # and the 24 the report reads, about 2.5 GB each at 1200 x 1200 px)
    whole_time: str = "6:00:00"
    whole_pw_time: str = "12:00:00"  # piecewise rigid, slower
    whole_disk_gb: int = 200
    # How many acquisitions a whole correction corrects and saves at a time
    # (`Group.test_motion_correction`, 40 by default). A job that stops goes
    # on from the last batch saved, so fewer per batch lose less to a time
    # limit; long acquisitions (grabs of thousands of frames) want 1. A
    # correction stopped partway starts over when this changes
    whole_batch_acqs: None | int = None
    scratch: str = "/mnt/scratch"
    # The first step of motion correction (`submit_prepare`) reads the raw
    # TIFFs and writes videos, with no scratch disk; the raw video of every
    # acquisition is in memory while it is written
    prepare_cpus: int = 2
    prepare_memory: str = "64G"
    prepare_time: str = "4:00:00"
    # Nodes motion correction jobs are not sent to, as Slurm writes them
    # ("cnode-07-[21-29],cnode-08-[24-27,29-35]"): caiman ran about 4 times
    # slower on those (2026-11-06), and whole corrections ran out of time.
    # Every name must exist, or Slurm refuses the job
    exclude_nodes: None | str = None

    @classmethod
    def read(cls, main_folder: str | Path) -> ClusterConfig:
        path = Path(main_folder) / ODYN_FOLDER / CONFIG_FILE

        if not path.is_file():
            return cls()

        given = read_json(path)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(given) - known)

        if unknown:
            raise ValueError(
                f"Unknown settings in '{path}': {', '.join(unknown)}. The known "
                f"ones are {', '.join(sorted(known))}."
            )

        return cls(**given)


@dataclass
class TickReport:
    """What one tick did (or, in a dry run, would do)."""

    started_at: str = ""
    dry_run: bool = False
    applied: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    claims: list[str] = field(default_factory=list)
    submissions: list[str] = field(default_factory=list)
    tests: list[str] = field(default_factory=list)
    processed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    next_tick: None | str = None

    def summary(self) -> str:
        """One line for `tick.log`."""
        parts = [
            f"{len(self.applied)} requests applied",
            f"{len(self.rejected)} rejected",
            f"{len(self.claims)} QC decisions recorded",
            f"{len(self.submissions)} submissions looked at",
            f"{len(self.tests)} tests submitted",
            f"{len(self.processed)} sync files processed",
            f"{len(self.errors)} errors",
        ]

        if self.next_tick:
            parts.append(f"next tick {self.next_tick}")

        return f"{self.started_at}  " + ", ".join(parts)


# A job in these states is over (see `mcor_tests`)
ENDED = ("finished", "stopped", "failed", "cancelled", "timeout")
