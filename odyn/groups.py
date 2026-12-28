from __future__ import annotations

import hashlib
import json
import os
import re

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum, IntFlag
from typing import cast, Final, TYPE_CHECKING

from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import tifffile

from matplotlib import colormaps
from tqdm.auto import tqdm

from .utils import (
    ACQUISITION_TRIALS,
    ACQUISITIONS,
    CHECK,
    CROSS,
    EVENTS,
    EXPERIMENT_VIALS,
    EXPERIMENTS,
    MCOR_FILES,
    METHOD_CALLS,
    ODYN_FOLDER,
    OUTPUTS,
    OUTPUTS_FOLDER,
    PROGRAMS,
    PROJECTS_FOLDER,
    SESSIONS,
    STREAMS,
    SYNC_BLOCKS,
    TRIALS,
    CallFrame,
    CallRecorder,
    Object,
    TableSpec,
    clamp,
    jsonable,
    logger,
    memorize_params,
    record_call,
    um_to_pixels,
)
from .utils import _method_calls_dataframe, _read_table
from .shared import atomic_write, read_json, write_json
from .sync import ENCODER_CHANNEL, WHEEL_SPEED, frame_means

# caiman is imported where it is used, since it is slow to import.
if TYPE_CHECKING:
    import caiman as cm

    from .database import Database

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

# Default motion-correction parameters (in um). Single source shared by
# run_motion_correction and pick_mcor_parameters so the two never drift.
DEFAULT_STRIDES_UM = [128.0, 128.0]

# The reference every acquisition is aligned to is built from this many
# acquisitions (around the middle of the experiment), about this many frames in all
REFERENCE_ACQS = 4
REFERENCE_FRAMES = 200

# A test motion correction runs on this many acquisitions, spread over the experiment
TEST_ACQS = 24

# A final correction runs on this many acquisitions at a time: caiman's
# temporary copies take about 2.5 GB each for 1200 x 1200 px and 433 frames
FINAL_BATCH_ACQS = 40

# A test's videos are half the movies' size: a quarter of the file
TEST_MOVIE_SIZE = 0.5

# Where `test_motion_correction` writes, in the files folder: files that can
# be made again, so the whole `cache` folder can be deleted at any time
CACHE_FOLDER = "cache"
MCOR_TESTS_FOLDER = "mcor-tests"

# In an experiment's test folder: the raw video every test is compared with,
# and the black and white its videos share
RAW_PREVIEW_FOLDER = "raw"
RAW_LEVELS_FILE = "levels.json"
PREPARE_FILE = "prepare.json"  # what `prepare_mcor` wrote, at the top
FULL_FOLDER = "full"  # the full run: every acquisition, previews and plots
PARTS_FOLDER = "parts"  # in it: each saved batch's numbers, to resume
# The edge a report on a correction from before leaves out, without its own
DEFAULT_REPORT_MARGIN_PX = 20
FULL_SIZE = 0.5  # the full run's videos, from the movies' size
DEFAULT_OVERLAP_UM = [96.0, 96.0]
DEFAULT_MAX_SHIFT_UM = [80.0, 80.0]

# The test settings a whole correction uses once a test is picked: the
# `test_motion_correction` arguments, as in the test `metrics.json`
CANDIDATE_SETTINGS = (
    "pw_rigid",
    "max_shift_um",
    "strides_um",
    "overlap_um",
    "max_deviation_um",
    "gsig_filt_um",
    "shifts_opencv",
)
DEFAULT_MAX_DEVIATION_UM = 12.0

# Preview movie overlay text parameters
TEXT_CORE_THICKNESS = 1
TEXT_OUTLINE_OFFSET = 1

# Limit used by tifffile.imwrite to switch to BigTIFF.
# Classic TIFF 32-bit offsets overflow past this limit.
BIGTIFF_BYTES = 2**32 - 2**25


class MovieType(Enum):
    RAW = "raw"
    MCOR = "mcor"
    TEST = "test"


class McorSource(Enum):
    """
    What motion corrected an `mcor_files` row.

    Must mirror the CHECK on `mcor_files.source` in `create.sql`.
    """

    CAIMAN = "caiman"
    PATCHWARP = "patchwarp"


# mcor files folder, relative to the experiment folder, and what the library appends
# to the raw file name. Should mirror McorSource enum and mcor_files.source CHECK.
MCOR_LAYOUT = {
    McorSource.CAIMAN: ("processed/mcor", "_mcor.tif"),
    McorSource.PATCHWARP: ("processed/patchwarp/post_warp", "_corrected_warped.tif"),
}


class McorFlag(IntFlag):
    """
    call_flag bits for the `Group` methods that write `mcor_files`
    (bit 0 reserved by `CallFlag.RAISED`).

    One enum for all of them because they share `_check_mcor_group`, so its
    bits have to mean the same thing whichever method set them.
    """

    ALREADY_HAS_FILES = 1 << 1  # group was not empty, nothing added
    REPLACED_EXISTING = 1 << 2  # previous files were dropped for these ones
    OWNED_BY_OTHER_GROUP = 1 << 3  # another group motion corrected these files
    SHARED_WITH_OTHER_GROUPS = 1 << 4  # other groups will see the change
    FILE_NOT_FOUND = 1 << 5  # no motion corrected file where one was expected
    WRONG_SHAPE = 1 << 6  # frame size does not match the experiment
    WRONG_FRAME_COUNT = 1 << 7  # frame count does not match the experiment
    UNREADABLE = 1 << 8  # file is there but its header could not be read
    NOTHING_TO_APPROVE = 1 << 9  # group has no mcor files at all
    SOME_NOT_APPROVED = 1 << 10  # approval left some acquisitions out


# The neuropil of a ROI: the pixels of no cell nearest to it, past a gap, as
# many as cover an area (um and um2; suite2p has 2 px and 350 px, at about
# 1 um/px, and grows a square around the ROI instead)
NEUROPIL_GAP_UM = 2.0
NEUROPIL_AREA_UM2 = 350.0

# How much of its neuropil `RoiTraces.corrected` takes out of a ROI unless
# told (as suite2p does)
NEUROPIL_FACTOR = 0.7

# Frames read at a time when saving traces, so no movie is ever whole in RAM
TRACE_CHUNK_FRAMES = 32

# What a traces file holds, by version: 1 the traces of the ROIs and of their
# neuropil, the ROI table, and the odors; 2 also the wheel speed during each
# frame, when each odor stopped, and the program of each acquisition; 3 also
# the condition of each acquisition. Files without a version are 1. A new one
# goes in docs/roi-traces.md too, which says how to read them from other code
TRACES_VERSION = 3

# The experiment annotations that time a stimulus with no sync file to mark
# it: when it comes on, in seconds from the first frame, and how long it lasts
# (see `Group._stimulus_frames`)
STIMULUS_KEYS = ("stim_onset_s", "stim_duration_s")

# How near the edge of a frame a time counts as on that edge, in frames, so
# rounding does not move a time on an edge (60 s at 30 Hz) to the frame next
# to it
FRAME_EDGE = 1e-6


def neuropil_masks(
    labels_image: np.ndarray,
    labels: Sequence[int],
    cells: None | np.ndarray = None,
    *,
    gap: float,
    area: float,
    sampling: tuple[float, float] = (1.0, 1.0),
) -> list[np.ndarray]:
    """
    The neuropil of each ROI of `labels` in `labels_image`: the pixels of no
    ROI and of no cell of `cells` (a mask of the other cells, those not kept
    too) nearest to the ROI but farther than `gap` from it, as many as cover
    `area`, and any as near as the last of them (or all there are). Lengths
    and areas are in the units of `sampling`, the height and width of a
    pixel, so in pixels by default. One array of indices into the flattened
    image per ROI (empty for a label missing).
    """
    from scipy import ndimage as ndi

    height, width = labels_image.shape
    free = labels_image == 0

    if cells is not None:
        free &= ~np.asarray(cells, bool)

    # Rounded first, so an area of a whole number of pixels takes no more
    needed = max(1, int(np.ceil(round(area / (sampling[0] * sampling[1]), 6))))
    boxes = ndi.find_objects(labels_image.astype(np.intp, copy=False))
    masks = []

    for label in labels:
        box = boxes[label - 1] if 0 < label <= len(boxes) else None

        if box is None:
            masks.append(np.zeros(0, np.int64))
            continue

        # Every pixel within `reach` of the ROI is in its box grown by `reach`,
        # so the box is grown until the pixels that near are enough, or it is
        # the image (first by what a disk of `area` past the gap would need)
        reach = gap + float(np.sqrt(area / np.pi))

        while True:
            down, across = (int(np.ceil(reach / size)) for size in sampling)
            y0, x0 = max(0, box[0].start - down), max(0, box[1].start - across)
            y1 = min(height, box[0].stop + down)
            x1 = min(width, box[1].stop + across)
            outside = labels_image[y0:y1, x0:x1] != label
            distance = ndi.distance_transform_edt(outside, sampling=sampling)
            usable = free[y0:y1, x0:x1] & (distance > gap)
            whole = (y0, x0, y1, x1) == (0, 0, height, width)

            if not whole:
                usable &= distance <= reach

            if np.count_nonzero(usable) >= needed or whole:
                break

            reach *= 2

        nearest = distance[usable]

        if len(nearest) > needed:
            usable &= distance <= np.partition(nearest, needed - 1)[needed - 1]

        rows, columns = np.nonzero(usable)
        masks.append((rows + y0).astype(np.int64) * width + columns + x0)

    return masks


def _averaging(pixel_sets: Sequence[np.ndarray], size: int):
    """
    A sparse matrix whose row `i` averages the pixels `pixel_sets[i]` of an
    image of `size` pixels, flattened (a row of zeros for no pixel). In
    float64, so means of many pixels lose nothing to rounding.
    """
    from scipy import sparse

    counts = np.array([len(pixels) for pixels in pixel_sets], np.int64)
    rows = np.repeat(np.arange(len(pixel_sets)), counts)
    columns = np.concatenate([np.zeros(0, np.int64), *pixel_sets])
    weights = np.repeat(1 / np.maximum(counts, 1), counts)

    return sparse.csr_matrix((weights, (rows, columns)), shape=(len(pixel_sets), size))


@dataclass
class RoiTraces:
    """
    Return type of `Group.roi_traces` and `RoiTraces.read`.

    - `F`: brightness, with shape acquisition x frame x ROI;
    - `times`: when each frame happened, in seconds from the odor onset;
    - `roi_labels`: the ROI numbers, in the order of the last axis;
    - `acquisitions`: odor, program, condition, and outcome of each
    acquisition, in the order of the first axis;
    - `Fneu`: the brightness of the neuropil around each ROI, as `F` (see
    `neuropil_masks`), `None` in files saved without it. `corrected` takes
    it out (suite2p uses `F - 0.7 * Fneu`);
    - `rois`: the table of the ROIs the mask file had (from the curation:
    kind, pixels, area, seed), with how many pixels each neuropil has, or
    `None`;
    - `wheel`: the wheel speed during each frame (cm/s), acquisition x frame,
    NaN where the sync file has none, `None` in files saved before it;
    - `odor_off`: when the odor stopped, in seconds from its onset, one per
    acquisition, `None` in files saved before it;
    - `programs`: the olfactometer programs, by `program_id`, in the order
    they ran (`program_name`, `program_start`), `None` in files saved before
    them;
    - `group_id`, and `version`, that of the file (`TRACES_VERSION`);
    - `neuropil`: how the neuropil was found (`gap_um`, `area_um2`, and
    `um_per_px`, as `neuropil_masks` takes them), `None` in files saved
    without it.

    **EXAMPLE**
    ```python
        z = traces.z_scores()
        flat_z = z.reshape(-1, len(traces.roi_labels))
    ```

    Rows of `flat_z` are all frames (from all acquisitions) in the order
    they were recorded, and columns are ROIs. This is what a PCA over a whole
    session would need as input.
    """

    F: np.ndarray
    times: np.ndarray
    roi_labels: np.ndarray
    acquisitions: pd.DataFrame
    frame_rate: float
    mask_path: str
    method_call_id: int
    Fneu: None | np.ndarray = None
    rois: None | pd.DataFrame = None
    wheel: None | np.ndarray = None
    odor_off: None | np.ndarray = None
    programs: None | pd.DataFrame = None
    group_id: None | int = None
    version: int = 1
    neuropil: None | dict = None

    @classmethod
    def read(cls, path: str | Path) -> RoiTraces:
        """
        The ROI traces in the file `path` (`Group.save_roi_traces`), read
        without the database: the odor (`odor_id` and `odor`), the
        `program_id`, and the `condition` of each acquisition are as the file
        has them, from when it was saved (`Group.roi_traces` reads them from
        the database).

        **USAGE**
        ```python
            traces = RoiTraces.read("projects/main/outputs/Group_7_...h5")
        ```
        """
        from .segmentation import read_table

        def optional(name: str) -> None | np.ndarray:
            return np.asarray(handle[name]) if name in handle else None

        with h5py.File(path, "r") as handle:
            acq_ids = np.asarray(handle["acq_ids"])
            # The ids of the odors and programs are -1 for none
            odor_ids = optional("odor_ids")
            odors = handle["odors"].asstr()[()] if "odors" in handle else None
            program_ids = optional("program_ids")
            programs = read_table(handle["programs"]) if "programs" in handle else None
            conditions = (
                handle["conditions"].asstr()[()] if "conditions" in handle else None
            )
            neuropil = handle.attrs.get("neuropil")

            traces = cls(
                F=np.asarray(handle["F"]),
                times=np.asarray(handle["times"]),
                roi_labels=np.asarray(handle["roi_labels"]),
                acquisitions=pd.DataFrame(
                    {
                        "odor_id": _known(odor_ids, len(acq_ids)),
                        "odor": (
                            [None] * len(acq_ids)
                            if odors is None
                            else [str(odor) or None for odor in odors]
                        ),
                        "program_id": _known(program_ids, len(acq_ids)),
                        "condition": (
                            [None] * len(acq_ids)
                            if conditions is None
                            else [str(condition) or None for condition in conditions]
                        ),
                    },
                    index=pd.Index(acq_ids, name="acq_id"),
                ),
                frame_rate=float(handle.attrs["frame_rate"]),
                mask_path=str(handle.attrs["mask_path"]),
                method_call_id=int(handle.attrs["method_call_id"]),
                Fneu=optional("Fneu"),
                rois=read_table(handle["rois"]) if "rois" in handle else None,
                wheel=optional("wheel"),
                odor_off=optional("odor_off"),
                group_id=int(handle.attrs["group_id"]),
                version=int(handle.attrs.get("version", 1)),
                neuropil=None if neuropil is None else json.loads(neuropil),
            )

        if programs is not None:
            programs["program_start"] = pd.to_datetime(programs["program_start"])
            traces.programs = programs.set_index("program_id")

        return traces

    @property
    def acq_ids(self) -> np.ndarray:
        """The acquisition of each row of the first axis."""
        return self.acquisitions.index.to_numpy()

    def corrected(self, neuropil: float = NEUROPIL_FACTOR) -> np.ndarray:
        """
        `F - neuropil * Fneu`: the brightness of each ROI with that much of
        the neuropil around it taken out (NaN for a ROI with no neuropil),
        or a copy of `F` for none. Same shape as `F`.
        """
        if not neuropil:
            return self.F.copy()

        if self.Fneu is None:
            raise ValueError(
                f"These traces have no neuropil to take {neuropil} of. Save them "
                "again ('save_roi_traces()')."
            )

        return self.F - np.float32(neuropil) * self.Fneu

    def z_scores(
        self, baseline: None | np.ndarray = None, neuropil: float = 0.0
    ) -> np.ndarray:
        """
        `F` in units of how much it usually varies before the odor

        **USAGE**
        ```python
            z = traces.z_scores()
            rows = z.reshape(-1, len(traces.roi_labels))    # for a PCA
        ```

        **PARAMETERS**
        - `baseline`: which frames to compare against, as a mask over `times`.
        Every frame before the odor by default.
        - `neuropil`: how much of `Fneu` to take out of `F` first
        (`corrected`). None by default.

        Each acquisition and each ROI is compared to its own baseline, so a
        value of 2 means twice the usual wobble of that ROI in that
        acquisition, whatever the brightness of the acquisition. Same shape as
        `F`.
        """
        if baseline is None:
            baseline = self.times < 0

        signal = self.corrected(neuropil) if neuropil else self.F

        return baseline_z_scores(signal, baseline)


def baseline_z_scores(signal: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """
    `signal` (acquisition x frame x ...) in units of how much it varies over
    the frames in `baseline` (a mask over the frames), from its mean then:
    each acquisition, and each ROI (or whatever the last axes hold), against
    its own (see `RoiTraces.z_scores`). Same shape as `signal`.
    """
    before = signal[:, baseline]

    if before.shape[1] < 2:
        raise ValueError(
            f"{before.shape[1]} baseline frames is not enough to measure "
            "how much a ROI varies. Widen 'baseline'."
        )

    middle = before.mean(axis=1, keepdims=True)
    spread = before.std(axis=1, ddof=1, keepdims=True)

    # A ROI that never moves would divide by zero, and it has no wobble to
    # measure against, so it stays at its own distance from the middle
    return (signal - middle) / np.where(spread > 0, spread, 1)


def _known(ids: None | np.ndarray, count: int) -> pd.arrays.IntegerArray:
    """`ids` with -1 (none) missing, or `count` missing ones without them."""
    if ids is None:
        return pd.array([None] * count, dtype="Int64")

    return pd.array([int(i) if i >= 0 else None for i in ids], dtype="Int64")


def newest_roi_traces(
    main_folder: str | Path, project: None | str, group_id: int
) -> None | Path:
    """
    The newest ROI traces file of group `group_id`, by the call that saved
    it (`Group.save_roi_traces` puts its id in the name), in the outputs
    folder of `project` (`Database.outputs_folder`), or `None` without one:
    for the app, which finds them without the database.
    """
    folder = Path(main_folder)

    if project:
        folder = folder / PROJECTS_FOLDER / project

    name = re.compile(rf"Group_{int(group_id)}_.+_roi_traces_(\d+)\.h5")
    found = [
        (int(match.group(1)), path)
        for path in (folder / OUTPUTS_FOLDER).glob(
            f"Group_{int(group_id)}_*_roi_traces_*.h5"
        )
        if (match := name.fullmatch(path.name))
    ]

    return max(found)[1] if found else None


# --------------------------------------------------------------------------- #
# Main Data Processing\Analysis Class
# --------------------------------------------------------------------------- #


class Group(CallRecorder):
    """
    Class that runs data processing/analysis.

    **USAGE**
    ```python
    db    = Database(main_folder)
    group = db.groups[some_index]
    ```

    **RELEVANT PROPERTIES**
    ```python
        group.acquisitions      # `DataFrame` with acquisition metadata
        group.events            # `DataFrame` with olfactometer events
        group.experiments             # `DataFrame` with experiment metadata
        group.mcor_files        # `DataFrame` with mcor files metadata
        group.method_calls      # `DataFrame` with `@record_call` functions
        group.programs          # `DataFrame` with one entry per _Event.csv_ file
        group.trials            # `DataFrame` with all olfactometer trials
    ```

    **RELEVANT METHODS**
    ```python
        group.latest_calls(method_name)

        group.pick_mcor_parameters(...)
        group.run_motion_correction(...)

        group.delete_temp_files()
        group.save_preview_movie(...)
    ```
    """

    def __init__(self, group_id: int, db: Database) -> None:
        self.group_id: Final[int] = group_id
        self.db = db

        # Initialize "private" variables
        self._tables: dict[str, pd.DataFrame] = {}

        self._call_stack: list[CallFrame] = []

        # The .mmap files of the last test this object ran, if any
        self.test_mmap_paths: list[Path] = []

    def __repr__(self):
        msg = f"Group {self.group_id}"

        # Show the experiment's folder if there is only one
        if len(self.experiments) == 1:
            msg += f" ({self.experiments['exp_path'].iloc[0]})"

        return msg

    @property
    def main_folder(self):
        return self.db.main_folder

    # ----------------------------------------------------------------------- #
    # SQLite Tables as DataFrames
    # ----------------------------------------------------------------------- #

    def _table(self, spec: TableSpec) -> pd.DataFrame:
        """The cached DataFrame of `spec`, restricted to this group."""
        assert spec.in_group is not None, f"{spec.name} has no per-group view"

        with self.db._locked() as con:
            self.db._refresh_if_stale()

            if spec.name not in self._tables:
                self._tables[spec.name] = _read_table(
                    con, spec, spec.in_group, [self.group_id]
                )

            return self._tables[spec.name]

    @property
    def acquisitions(self) -> pd.DataFrame:
        """
        `DataFrame` with acquisition metadata

        The `sync_*` columns come from the processed sync file and are empty
        until `process_sync` has run for the experiment.
        """
        return self._table(ACQUISITIONS)

    @property
    def acquisition_trials(self) -> pd.DataFrame:
        """
        `DataFrame` with each acquisition and the associated trial data.

        `sync_*` columns come from the DAQ sync file and `trial_*` ones from
        the olfactometer event files. Acquisitions that are not associated
        with a trial are kept, just with null entries.

        To compute `events` timedeltas use the trial (olfactometer) timings.
        """
        return self._table(ACQUISITION_TRIALS)

    @property
    def events(self) -> pd.DataFrame:
        """`DataFrame` with olfactometer events"""
        return self._table(EVENTS)

    @property
    def experiments(self) -> pd.DataFrame:
        """`DataFrame` with experiment metadata"""
        return self._table(EXPERIMENTS)

    @property
    def exp_names(self) -> pd.Series:
        """
        Each experiment's TIFF name without its acquisition number (e.g.
        `20260811_m357_e1`), by `exp_id`: what caiman names its temp files
        after, and how output files say which experiment they came from.
        """
        return exp_names(self.acquisitions)

    @property
    def sessions(self) -> pd.DataFrame:
        """`DataFrame` with the sessions of this group's experiments"""
        return self._table(SESSIONS)

    @property
    def streams(self) -> pd.DataFrame:
        """`DataFrame` with the whole-file recordings (sync H5, videos)"""
        return self._table(STREAMS)

    @property
    def sync_blocks(self) -> pd.DataFrame:
        """`DataFrame` with the decoded frame bursts of the sync files"""
        return self._table(SYNC_BLOCKS)

    @property
    def experiment_vials(self) -> pd.DataFrame:
        """`DataFrame` with which vials each experiment ran"""
        return self._table(EXPERIMENT_VIALS)

    @property
    def mcor_files(self) -> pd.DataFrame:
        """`DataFrame` with mcor files metadata"""
        return self._table(MCOR_FILES)

    @property
    def approved_mcor_files(self) -> pd.DataFrame:
        """
        `DataFrame` with the mcor files approved for analysis

        Use this unless you are doing motion-correction specific analysis.
        Use `mcor_files` if you want ALL files from the latest mcor run.

        Empty once a test is picked after the latest approval: the motion
        correction is checked again, and nothing counts as approved until it
        is approved again (as the QC page says).
        """
        approved = self.mcor_files[self.mcor_files["approved"].astype(bool)]

        if approved.empty or not self._picked_since_approval():
            return approved

        return approved.iloc[0:0]

    def _picked_since_approval(self) -> bool:
        """
        Whether a test was picked after the latest approval that approved
        anything (read from the database, not from the cached calls).
        """
        with self.db._locked() as con:
            latest = dict(
                con.execute(
                    """
                    SELECT method_name = 'Group.approve_mcor_files'
                         , MAX(method_call_id)
                        FROM method_calls
                        WHERE group_id = ? AND call_output IS NOT NULL
                          AND ( method_name LIKE '%pick_mcor_candidate'
                             OR ( method_name = 'Group.approve_mcor_files'
                              AND json_array_length(call_output, '$.approved') > 0
                                )
                              )
                        GROUP BY 1;
                    """,
                    [self.group_id],
                ).fetchall()
            )

        approval, pick = latest.get(1), latest.get(0)

        return approval is not None and pick is not None and pick > approval

    @property
    def method_calls(self) -> pd.DataFrame:
        """`DataFrame` with `@record_call` functions"""
        return self._table(METHOD_CALLS)

    @property
    def outputs(self) -> pd.DataFrame:
        """`DataFrame` with output files of functions"""
        return self._table(OUTPUTS)

    @property
    def programs(self) -> pd.DataFrame:
        """`DataFrame` with one entry per olfactometer run"""
        return self._table(PROGRAMS)

    @property
    def trials(self) -> pd.DataFrame:
        """`DataFrame` with all olfactometer trials"""
        return self._table(TRIALS)

    # ----------------------------------------------------------------------- #
    # Database Queries
    # ----------------------------------------------------------------------- #

    def latest_calls(self, method_name: str) -> pd.DataFrame:
        """Return DataFrame with all calls to `method_name`."""

        query = """
            SELECT * FROM method_calls
                WHERE group_id = ? AND method_name LIKE ?
                ORDER BY method_call_id DESC
            """
        with self.db._locked() as con:
            return _method_calls_dataframe(
                con, query, [self.group_id, f"%{method_name}"]
            )

    def latest_output(self, method_name: str) -> None | Object:
        """Return output of the most recent call to 'method_name'."""

        with self.db._locked() as con:
            row = con.execute(
                """
                SELECT method_call_id, call_output FROM method_calls
                    WHERE group_id = ? AND method_name = ? AND call_output IS NOT NULL
                    ORDER BY method_call_id DESC LIMIT 1
                """,
                [self.group_id, method_name],
            ).fetchone()

        if row is None:
            return None

        # Links this value to the call reading it
        self.note_consumed(row["method_call_id"])

        return json.loads(row["call_output"])

    # ----------------------------------------------------------------------- #
    # Private Methods
    # ----------------------------------------------------------------------- #

    def _output_name(
        self, description: str, extension: str, call_id: None | int = None
    ) -> str:
        """
        File name for something this group produced.

        **FORMAT**: `Group_<id>_<first_exp_name>_<description>.<extension>`

        **RATIONALE**

        - The group comes first so a folder sorts by group;
        - The experiment's name (see `exp_names`) is included because it is
        recognizable at a glance;
        - `call_id` not `None` if older copies are needed for comparison;
        - `call_id=None` if each rerun should overwrite (most common).
        """
        exp_name = self.exp_names.iloc[0]
        stem = f"Group_{self.group_id}_{exp_name}_{description}"

        if call_id is not None:
            stem = f"{stem}_{call_id}"

        return f"{stem}.{extension}"

    def _latest_test_movies(
        self,
    ) -> tuple[list[int], list[Path], list[Path], list[None | int]]:
        """
        Raw files and their .mmap files, from the last test motion correction.

        Returns `(acq_ids, raw_paths, mmap_paths, first_frames)`, matched by
        file name and in acquisition order (a segment of a long acquisition
        with the copy of it and where it starts, see `_pair_with_raw`). Read
        from `call_output` using `get_tempdir()`.

        This lets `save_preview_movie` show a test run even after a kernel
        crash, as long as all relevant .mmap files are present. A test this
        object just ran comes first, so tests run at once on the cluster (a
        sweep's) each show their own.
        """
        from caiman.paths import get_tempdir

        temp_folder = Path(get_tempdir())

        if self.test_mmap_paths:
            return self._pair_with_raw(temp_folder, self.test_mmap_paths)

        calls = self.latest_calls("Group.run_motion_correction")

        # These columns will only appear in future calls, so we guard against it.
        # `latest_calls` only has a column for a parameter or an output some
        # call actually recorded, so neither is there until one has.
        if {"input_is_test", "output_mmap_names"} <= set(calls.columns):
            tests = calls[
                calls["input_is_test"].eq(True) & calls["output_mmap_names"].notna()
            ]

        # Otherwise, make it empty to fail below.
        else:
            tests = calls.iloc[:0]

        if tests.empty:
            raise RuntimeError(f"{self!r} has no test motion correction. ")

        mmap_paths = [temp_folder / name for name in tests.iloc[0]["output_mmap_names"]]

        return self._pair_with_raw(temp_folder, mmap_paths)

    def _pair_with_raw(
        self, temp_folder: Path, mmap_paths: list[Path]
    ) -> tuple[list[int], list[Path], list[Path], list[None | int]]:
        """
        Each of the .mmap files of a test with its acquisition, the file
        caiman read for it, and where that file starts in the acquisition.
        That is the raw file and `None` for a whole acquisition, and the copy
        of a segment of a long one and its first frame, as their names say
        (see `segment_file_name`).
        """
        # Pair .mmap with the raw file it came from by name
        acq_ids: list[int] = []
        raw_paths: list[Path] = []
        matched: list[Path] = []
        first_frames: list[None | int] = []

        for acq_id, raw_name in self.acquisitions["raw_path"].items():
            raw_path = Path(cast(str, raw_name))

            for path in mmap_paths:
                if not (path.name.startswith(f"{raw_path.stem}_") and path.is_file()):
                    continue

                acq_ids.append(int(cast(int, acq_id)))
                matched.append(path)
                cut = segment_in_name(path.name, raw_path.stem)

                # Every segment of the acquisition, each from its copy
                if cut is not None:
                    raw_paths.append(
                        temp_folder / segment_file_name(raw_path.stem, *cut)
                    )
                    first_frames.append(cut[0])
                    continue

                # Otherwise the first with the right name
                raw_paths.append(self.db.main_folder / raw_path)
                first_frames.append(None)
                break

        # A test run only covers some of the acquisitions, so the ones left over
        # are expected. An .mmap with nothing to pair it to is not: either it
        # was deleted or it belongs somewhere else.
        if len(matched) != len(mmap_paths):
            raise RuntimeError(
                f"Some .mmap files are missing from '{temp_folder}'. "
                "Rerun 'run_motion_correction(is_test=True)'."
            )

        return acq_ids, raw_paths, matched, first_frames

    def _reset_caches(self) -> None:
        # Both views of the same tables
        self._tables.clear()
        self.db._tables.clear()

    # ----------------------------------------------------------------------- #
    # ROI masks
    # ----------------------------------------------------------------------- #

    @record_call
    def import_mask(
        self,
        *,
        mask_path: None | str = None,
        dataset: str = "masks/labels",
    ) -> None:
        """
        Register a segmentation mask with this group

        **USAGE**
        ```python
            group = db.groups[some_index]
            group.import_mask()
        ```

        **PARAMETERS**
        - `mask_path`: the mask file, relative to the main folder or absolute.
        By default, it uses `outputs/Group_<group_id>_roi_masks.h5`.
        - `dataset`: which dataset inside the file holds the labels

        The mask is a "labeled mask": `0` outside every ROI, and the ROI's own
        number inside it. Functions that need ROIs use the last mask imported.

        **ALERT**: the file has to be somewhere inside the `main_folder`.
        """
        if mask_path is None:
            # Not '_output_name', because the segmentation tool writes this file.
            path = self.db.outputs_folder / f"Group_{self.group_id}_roi_masks.h5"
        else:
            path = Path(mask_path)

        if not path.is_absolute():
            path = self.db.main_folder / path

        path = path.resolve()

        if not path.is_file():
            raise FileNotFoundError(f"No mask file at '{path}'.")

        if not path.is_relative_to(self.db.main_folder):
            raise ValueError(
                f"mask_path needs to be inside the main_folder. But '{path}' "
                f"is not. Copy the mask to a subfolder of main_folder first."
            )

        with h5py.File(path, "r") as handle:
            if dataset not in handle:
                raise KeyError(
                    f"'{path.name}' has no '{dataset}' dataset. "
                    f"It holds {list(handle)}."
                )

            labels_image = np.asarray(handle[dataset])

        if labels_image.ndim != 2:
            raise ValueError(
                f"Expected one picture, but '{dataset}' has {labels_image.ndim} axes."
            )

        # The likeliest mistake is importing another group's mask, and every
        # later function would then read the wrong pixels without complaining
        experiment = self.experiments.iloc[0]
        shape = (int(experiment["height_px"]), int(experiment["width_px"]))

        if labels_image.shape != shape:
            raise ValueError(
                f"Mask is {labels_image.shape} but {self!r} was recorded at "
                f"{shape}. This mask probably belongs to another group."
            )

        labels = np.unique(labels_image)
        labels = labels[labels != 0]

        if not labels.size:
            raise ValueError(f"'{path.name}' has no ROIs, only zeros.")

        relative = path.relative_to(self.db.main_folder).as_posix()

        self.set_output(
            {
                "mask_path": relative,
                "dataset": dataset,
                "shape": list(shape),
                "labels": [int(label) for label in labels],
            }
        )
        self.add_output_file(path)

        logger.info(f"Imported {len(labels)} ROIs from '{relative}'.")

    def mask_labels(self) -> tuple[np.ndarray, Object]:
        """
        Labeled picture of the last mask imported, and how it was recorded

        **USAGE**
        ```python
            group = db.groups[some_index]
            labels_image, mask = group.mask_labels()
        ```

        `mask["labels"]` holds the ROI numbers in the order every other
        function uses them.
        """
        mask = self.latest_output("Group.import_mask")

        if not mask:
            raise RuntimeError(f"{self!r} has no mask. Run 'import_mask()' first.")

        path = self.db.main_folder / cast(str, mask["mask_path"])

        with h5py.File(path, "r") as handle:
            labels_image = np.asarray(handle[cast(str, mask["dataset"])])

        return labels_image, mask

    # ----------------------------------------------------------------------- #
    # Motion Correction functions
    # ----------------------------------------------------------------------- #

    def delete_temp_files(self) -> None:
        """
        \033[1;35mDELETE_TEMP_FILES**
        Deletes all temp files associated with this group's experiments

        **USAGE*
            group = db.groups[group_id]
            group.delete_temp_files()

        **EXAMPLES*
            group.delete_temp_files()
        """
        from caiman.paths import get_tempdir

        path = Path(get_tempdir())

        # Get file paths for mmaps in the temp folder, and for the copies of
        # segments of long acquisitions that tests read
        exp_movies = []
        for exp_name in self.exp_names:
            exp_movies.append(
                (
                    exp_name,
                    sorted(path.glob(f"{exp_name}*.mmap"))
                    + sorted(path.glob(f"{exp_name}*_f[0-9]*-[0-9]*.tif")),
                )
            )

        # Remove files
        for exp_name, movie_paths in exp_movies:
            logger.info(f"Removing temporary files that start with {exp_name}...")
            if movie_paths:
                total_size = 0.0  # in bytes
                for movie_path in movie_paths:
                    total_size += movie_path.stat().st_size
                    movie_path.unlink(missing_ok=True)

                total_size = total_size / (1_000_000_000)  # in GBs
                ending = "s" if len(movie_paths) > 1 else ""
                logger.info(
                    f"Deleted {len(movie_paths)} file{ending} ({total_size:.1f} GB)."
                )

            else:
                logger.info("No temporary files found.")

    @record_call
    def pick_mcor_parameters(
        self, *, frame_fraction: float = 0.1, image_type: str = "avg"
    ) -> None:
        """
        Open a GUI to pick motion-correction parameters

        **PARAMETERS**
        - `frame_fraction`: percentage of frames (of the first raw file) to
        use in the preview.
        - `image_type`: "avg" for average projection and "corr" for local correlations.
        """
        import sys

        import numpy as np
        import bokeh.plotting as bpl

        from threading import Thread
        from bokeh.io import output_notebook
        from bokeh.io.state import curstate
        from bokeh.events import MouseMove
        from bokeh.models import (
            Button,
            ColumnDataSource,
            CustomJS,
            Div,
            LinearColorMapper,
            PointDrawTool,
            RadioButtonGroup,
            Spinner,
            TapTool,
        )
        from bokeh.palettes import Greys256
        import caiman as cm
        from caiman.motion_correction import sliding_window_dims

        if "ipykernel" in sys.modules and not curstate().notebook:
            import os

            os.environ["BOKEH_ALLOW_WS_ORIGIN"] = "*"  # HACK: render inside VSCode
            output_notebook()

        # Metadata from the database
        experiment = self.experiments.iloc[0]
        dims = (
            int(experiment["height_px"]),
            int(experiment["width_px"]),
        )  # (rows, cols) = (y, x)
        um_per_px = (
            experiment["height_um"] / dims[0],
            experiment["width_um"] / dims[1],
        )
        raw_path = self.db.main_folder / self.acquisitions["raw_path"].iloc[0]
        step = max(1, round(1 / frame_fraction))

        # Initial values from the last pick or the shared defaults
        prev = self.latest_output("Group.pick_mcor_parameters") or {}

        # Anything read back out of a call_output is only known to be JSON, so
        # these say what was written rather than making the reader work it out.
        strides_um = cast(list[float], prev.get("strides_um", DEFAULT_STRIDES_UM))
        overlap_um = cast(list[float], prev.get("overlap_um", DEFAULT_OVERLAP_UM))
        max_shift_um = cast(list[float], prev.get("max_shift_um", DEFAULT_MAX_SHIFT_UM))
        max_deviation_um = cast(
            float, prev.get("max_deviation_um", DEFAULT_MAX_DEVIATION_UM)
        )

        # Check if it is one of the supported options
        if image_type not in ["avg", "corr"]:
            raise ValueError("image_type must be 'avg' or 'corr'.")

        # @record_call writes call_output=NULL on return, and Save button
        # updates the records with the chosen parameters.
        call_id = self.current_call_id
        db = self.db

        # Shift limits are capped at dim/4 (caiman needs 2 * max_shift < dim, and
        # run_motion_correction clamps max_shift to dim/4 anyway).
        init = {
            "sy": clamp(int(strides_um[0] / um_per_px[0]), 1, dims[0] // 2),
            "sx": clamp(int(strides_um[1] / um_per_px[1]), 1, dims[1] // 2),
            "oy": clamp(int(overlap_um[0] / um_per_px[0]), 1, dims[0] // 2),
            "ox": clamp(int(overlap_um[1] / um_per_px[1]), 1, dims[1] // 2),
            "my": clamp(int(max_shift_um[0] / um_per_px[0]), 1, dims[0] // 4),
            "mx": clamp(int(max_shift_um[1] / um_per_px[1]), 1, dims[1] // 4),
            "dev": clamp(int(max_deviation_um / min(um_per_px)), 1, min(dims) // 4),
        }

        def patch_data(sy, sx, oy, ox):
            # Same tiling caiman uses, so the drawing follows it rather than
            # copying it, and breaks loudly if that API ever changes
            xs, ys, ws, hs = [], [], [], []
            for _inds, (r0, c0), (h, w) in sliding_window_dims(
                dims, (oy, ox), (sy, sx)
            ):
                ys.append(r0 + h / 2)
                xs.append(c0 + w / 2)
                hs.append(h)
                ws.append(w)
            return dict(x=xs, y=ys, w=ws, h=hs)

        def modify_doc(doc):
            # render immediately and the background is added later
            p = bpl.figure(
                x_range=(0, dims[1]),
                y_range=(dims[0], 0),
                height=800,
                aspect_ratio="auto",
            )
            p.xaxis.visible = p.yaxis.visible = False

            cmap = LinearColorMapper(palette=Greys256, low=0.0, high=1.0)
            img = ColumnDataSource(data=dict(image=[np.zeros(dims, dtype="float32")]))
            p.image(
                image="image",
                source=img,
                x=0,
                y=0,
                dw=dims[1],
                dh=dims[0],
                color_mapper=cmap,
            )

            def empty():
                return dict(x=[], y=[], w=[], h=[])

            # Patches-view layers
            grid = ColumnDataSource(data=empty())  # full faint patch grid
            grid_r = p.rect(
                "x",
                "y",
                width="w",
                height="h",
                source=grid,
                alpha=0.1,
                line_color="white",
            )

            # Select-view layer (click to highlight)
            select_r = p.rect(
                "x",
                "y",
                width="w",
                height="h",
                source=grid,
                alpha=0.2,
                line_color="white",
                selection_color="red",
            )

            overlap = ColumnDataSource(data=empty())  # shaded patch overlap
            overlap_r = p.rect(
                "x",
                "y",
                width="w",
                height="h",
                source=overlap,
                fill_color="orange",
                fill_alpha=0.35,
                line_alpha=0,
            )

            # Shifts-view layers
            band = ColumnDataSource(data=empty())  # max_shift border strip
            band_r = p.rect(
                "x",
                "y",
                width="w",
                height="h",
                source=band,
                fill_color="red",
                fill_alpha=0.12,
                line_alpha=0,
            )

            halo = ColumnDataSource(data=empty())  # max_deviation wiggle room
            halo_r = p.rect(
                "x",
                "y",
                width="w",
                height="h",
                source=halo,
                fill_alpha=0,
                line_color="lime",
                line_dash="dashed",
            )

            # Patches view: the solid color patch
            anchor = ColumnDataSource(data=empty())
            anchor_r = p.rect(
                "x",
                "y",
                width="w",
                height="h",
                source=anchor,
                fill_alpha=0,
                line_color="yellow",
                line_width=2,
            )

            # Shifts view: same patch dashed at its actual position, plus a solid
            # copy shifted so its top-left sits on the red max_shift handle.
            actual_r = p.rect(
                "x",
                "y",
                width="w",
                height="h",
                source=anchor,
                fill_alpha=0,
                line_color="yellow",
                line_dash="dashed",
            )
            moved = ColumnDataSource(data=empty())
            moved_r = p.rect(
                "x",
                "y",
                width="w",
                height="h",
                source=moved,
                fill_alpha=0,
                line_color="yellow",
                line_width=2,
            )

            def handle(color):
                src = ColumnDataSource(data=dict(x=[0], y=[0]))
                r = p.scatter(
                    "x", "y", source=src, size=12, fill_color=color, line_color="black"
                )
                return src, r

            h_size, r_sz = handle("yellow")  # corner: size = stride + overlap (x, y)
            h_overlap, r_ov = handle("orange")  # interior: overlap (x, y)
            h_shift, r_ms = handle("red")  # corner: max_shift (x, y)

            drag = PointDrawTool(renderers=[r_sz, r_ov, r_ms], add=False)
            tap = TapTool(renderers=[select_r])
            p.add_tools(drag, tap)
            p.toolbar.active_drag = drag

            # Spinners for fine-tuning and readout
            def spinner(value, hi, step, title):
                return Spinner(
                    low=0, high=hi, step=step, value=value, title=title, width=110
                )

            sp_sx = spinner(
                init["sx"] * um_per_px[1],
                dims[1] * um_per_px[1],
                um_per_px[1],
                "Stride x (µm)",
            )
            sp_sy = spinner(
                init["sy"] * um_per_px[0],
                dims[0] * um_per_px[0],
                um_per_px[0],
                "Stride y (µm)",
            )
            sp_ox = spinner(
                init["ox"] * um_per_px[1],
                dims[1] * um_per_px[1],
                um_per_px[1],
                "Overlap x (µm)",
            )
            sp_oy = spinner(
                init["oy"] * um_per_px[0],
                dims[0] * um_per_px[0],
                um_per_px[0],
                "Overlap y (µm)",
            )
            sp_mx = spinner(
                init["mx"] * um_per_px[1],
                (dims[1] // 2) * um_per_px[1],
                um_per_px[1],
                "Max shift x (µm)",
            )
            sp_my = spinner(
                init["my"] * um_per_px[0],
                (dims[0] // 2) * um_per_px[0],
                um_per_px[0],
                "Max shift y (µm)",
            )
            sp_dev = spinner(
                init["dev"] * min(um_per_px),
                (min(dims) // 4) * min(um_per_px),
                max(um_per_px),
                "Max deviation (µm)",
            )

            view = RadioButtonGroup(labels=["Patches", "Shifts", "Select"], active=0)
            save = Button(label="Save Parameters", button_type="success")
            status = Div(text="<i>Loading background image…</i>")

            def apply_view():
                # 0 = Patches, 1 = Shifts, 2 = Select
                mode = view.active

                grid_r.visible = overlap_r.visible = mode == 0
                r_sz.visible = r_ov.visible = mode == 0  # size / overlap handles

                anchor_r.visible = mode == 0  # solid patch (Patches only)
                actual_r.visible = moved_r.visible = mode == 1  # dashed + shifted
                band_r.visible = halo_r.visible = r_ms.visible = mode == 1

                select_r.visible = mode == 2  # click-to-highlight grid

                # Select -> tap tool
                if mode == 2:
                    p.toolbar.active_drag = None
                    p.toolbar.active_tap = tap

                # Patches/Shifts -> drag tool
                else:
                    p.toolbar.active_drag = drag
                    p.toolbar.active_tap = None

            view.on_change("active", lambda attr, old, new: apply_view())

            # All relevant data (in pixels)
            S = {k: init[k] for k in ("sx", "sy", "ox", "oy", "mx", "my", "dev")}
            flags = {"sync": False}

            def clamp_state():
                S["sx"] = clamp(S["sx"], 1, dims[1])
                S["sy"] = clamp(S["sy"], 1, dims[0])
                S["ox"] = clamp(S["ox"], 0, dims[1] - S["sx"])
                S["oy"] = clamp(S["oy"], 0, dims[0] - S["sy"])
                S["mx"] = clamp(S["mx"], 1, dims[1] // 2 - 1)
                S["my"] = clamp(S["my"], 1, dims[0] // 2 - 1)
                S["dev"] = clamp(S["dev"], 0, min(dims) // 4)

            def redraw():
                clamp_state()
                ww, wh = S["sx"] + S["ox"], S["sy"] + S["oy"]
                H, W = dims

                grid.data = patch_data(S["sy"], S["sx"], S["oy"], S["ox"])
                anchor.data = dict(x=[ww / 2], y=[wh / 2], w=[ww], h=[wh])

                ov = empty()  # overlap rects only when overlap is positive
                if S["ox"] > 0:
                    ov["x"].append((S["sx"] + ww) / 2)
                    ov["y"].append(wh / 2)
                    ov["w"].append(S["ox"])
                    ov["h"].append(wh)
                if S["oy"] > 0:
                    ov["x"].append(ww / 2)
                    ov["y"].append((S["sy"] + wh) / 2)
                    ov["w"].append(ww)
                    ov["h"].append(S["oy"])
                overlap.data = ov

                # shifted copy: top-left on the max_shift handle (mx, my)
                mxc, myc = S["mx"] + ww / 2, S["my"] + wh / 2
                moved.data = dict(x=[mxc], y=[myc], w=[ww], h=[wh])
                halo.data = dict(
                    x=[mxc],
                    y=[myc],
                    w=[ww + 2 * S["dev"]],
                    h=[wh + 2 * S["dev"]],
                )
                band.data = dict(
                    x=[W / 2, W / 2, S["mx"] / 2, W - S["mx"] / 2],
                    y=[S["my"] / 2, H - S["my"] / 2, H / 2, H / 2],
                    w=[W, W, S["mx"], S["mx"]],
                    h=[S["my"], S["my"], H, H],
                )

                flags["sync"] = True  # programmatic updates must not re-fire
                h_size.data = dict(x=[ww], y=[wh])  # lower-right corner of anchor
                h_overlap.data = dict(x=[S["sx"]], y=[S["sy"]])  # neighbor onsets
                h_shift.data = dict(x=[S["mx"]], y=[S["my"]])
                sp_sx.value = S["sx"] * um_per_px[1]
                sp_sy.value = S["sy"] * um_per_px[0]
                sp_ox.value = S["ox"] * um_per_px[1]
                sp_oy.value = S["oy"] * um_per_px[0]
                sp_mx.value = S["mx"] * um_per_px[1]
                sp_my.value = S["my"] * um_per_px[0]
                sp_dev.value = S["dev"] * min(um_per_px)
                flags["sync"] = False

            # handle drags
            def on_size(attr, old, new):
                # corner sets size (stride + overlap); stride stays, overlap absorbs
                if flags["sync"]:
                    return
                cx = clamp(round(h_size.data["x"][0]), S["sx"], dims[1])
                cy = clamp(round(h_size.data["y"][0]), S["sy"], dims[0])
                S["ox"] = cx - S["sx"]
                S["oy"] = cy - S["sy"]
                redraw()

            def on_overlap(attr, old, new):
                # interior sets neighbor onset (stride); size stays, overlap absorbs
                if flags["sync"]:
                    return
                ww, wh = S["sx"] + S["ox"], S["sy"] + S["oy"]
                ix = clamp(round(h_overlap.data["x"][0]), 1, ww)
                iy = clamp(round(h_overlap.data["y"][0]), 1, wh)
                S["sx"], S["ox"] = ix, ww - ix
                S["sy"], S["oy"] = iy, wh - iy
                redraw()

            def on_shift(attr, old, new):
                if flags["sync"]:
                    return
                S["mx"] = round(h_shift.data["x"][0])
                S["my"] = round(h_shift.data["y"][0])
                redraw()

            h_size.on_change("data", on_size)
            h_overlap.on_change("data", on_overlap)
            h_shift.on_change("data", on_shift)

            # --- Preview while dragging ---
            # PointDrawTool only emits its 'data' change on release, but MouseMove
            # fires continuously and the handle coordinates are mutated in place,
            # so we read them on every move and redraw just the dragged primitives.
            # The full grid and spinners still settle on release (Python
            # callbacks), so the same geometry exists in Python and in JS:
            # change one and change the other.

            p.js_on_event(
                MouseMove,
                CustomJS(
                    args=dict(
                        size=h_size,
                        inter=h_overlap,
                        shift=h_shift,
                        dev=sp_dev,
                        view=view,
                        anchor=anchor,
                        overlap=overlap,
                        moved=moved,
                        halo=halo,
                        band=band,
                        H=dims[0],
                        W=dims[1],
                        minfac=min(um_per_px),
                    ),
                    code="""
                const mode = view.active;  // 0 Patches, 1 Shifts, 2 Select
                if (mode === 2) return;

                // geometry straight from the (live) handle positions, in pixels
                let sx = Math.round(inter.data['x'][0]);
                let sy = Math.round(inter.data['y'][0]);
                const ww = Math.max(sx, Math.min(Math.round(size.data['x'][0]), W));
                const wh = Math.max(sy, Math.min(Math.round(size.data['y'][0]), H));
                sx = Math.max(1, Math.min(sx, ww));
                sy = Math.max(1, Math.min(sy, wh));
                const mx = Math.max(1, Math.min(Math.round(shift.data['x'][0]), Math.floor(W/2)-1));
                const my = Math.max(1, Math.min(Math.round(shift.data['y'][0]), Math.floor(H/2)-1));
                const devpx = Math.round(dev.value / minfac);

                // skip redundant work (e.g. plain hover, no handle moved)
                const sig = mode+':'+ww+','+wh+','+sx+','+sy+','+mx+','+my+','+devpx;
                if (view.__sig === sig) return;
                view.__sig = sig;

                if (mode === 0) {  // Patches: anchor + overlap shading
                    anchor.data = {x:[ww/2], y:[wh/2], w:[ww], h:[wh]};
                    anchor.change.emit();
                    const xs=[], ys=[], ws=[], hs=[];
                    if (ww - sx > 0) { xs.push((sx+ww)/2); ys.push(wh/2); ws.push(ww-sx); hs.push(wh); }
                    if (wh - sy > 0) { xs.push(ww/2); ys.push((sy+wh)/2); ws.push(ww); hs.push(wh-sy); }
                    overlap.data = {x:xs, y:ys, w:ws, h:hs};
                    overlap.change.emit();
                } else {  // Shifts: shifted copy + halo + border band
                    const cx = mx + ww/2, cy = my + wh/2;
                    moved.data = {x:[cx], y:[cy], w:[ww], h:[wh]};
                    moved.change.emit();
                    halo.data = {x:[cx], y:[cy], w:[ww+2*devpx], h:[wh+2*devpx]};
                    halo.change.emit();
                    band.data = {x:[W/2, W/2, mx/2, W-mx/2], y:[my/2, H-my/2, H/2, H/2],
                                 w:[W, W, mx, mx], h:[my, my, H, H]};
                    band.change.emit();
                }
                """,
                ),
            )

            # Spinner edits (um -> pixels)
            def on_spinner(key, factor):
                def cb(attr, old, new):
                    if flags["sync"] or new is None:
                        return
                    S[key] = round(new / factor)
                    redraw()

                return cb

            sp_sx.on_change("value", on_spinner("sx", um_per_px[1]))
            sp_sy.on_change("value", on_spinner("sy", um_per_px[0]))
            sp_ox.on_change("value", on_spinner("ox", um_per_px[1]))
            sp_oy.on_change("value", on_spinner("oy", um_per_px[0]))
            sp_mx.on_change("value", on_spinner("mx", um_per_px[1]))
            sp_my.on_change("value", on_spinner("my", um_per_px[0]))
            sp_dev.on_change("value", on_spinner("dev", min(um_per_px)))

            def save_callback():
                output = {
                    "strides_um": [
                        float(S["sy"] * um_per_px[0]),
                        float(S["sx"] * um_per_px[1]),
                    ],
                    "overlap_um": [
                        float(S["oy"] * um_per_px[0]),
                        float(S["ox"] * um_per_px[1]),
                    ],
                    "max_shift_um": [
                        float(S["my"] * um_per_px[0]),
                        float(S["mx"] * um_per_px[1]),
                    ],
                    "max_deviation_um": float(S["dev"] * min(um_per_px)),
                }
                with db._locked() as con, con:
                    con.execute(
                        "UPDATE method_calls SET call_output = ? WHERE method_call_id = ?",
                        [json.dumps(output), call_id],
                    )
                status.text = (
                    "Saved! run_motion_correction() will use these parameters "
                    "by default (use_gui_parameters=False to override)."
                )

            save.on_click(save_callback)

            redraw()  # initialise every glyph, handle and spinner from S
            apply_view()  # set initial layer visibility for the active view

            doc.add_root(
                bpl.column(
                    view,
                    bpl.row(
                        p,
                        bpl.column(
                            bpl.row(sp_sy, sp_sx),
                            bpl.row(sp_oy, sp_ox),
                            bpl.row(sp_my, sp_mx),
                            sp_dev,
                            save,
                            status,
                        ),
                    ),
                )
            )

            # Load the subsampled movie in a different thread
            def load_background():
                cache = (
                    self.db.main_folder
                    / ODYN_FOLDER
                    / "previews"
                    / f"{image_type}_{raw_path.stem}_{step}.npy"
                )

                if cache.exists():
                    bg_image = np.load(cache)

                else:
                    # subindices reads every Nth page
                    movie = cm.load(str(raw_path), subindices=slice(None, None, step))

                    bg_image = (
                        cm.local_correlations(movie, swap_dim=False)
                        if image_type == "corr"
                        else movie.mean(axis=0)
                    )
                    bg_image[np.isnan(bg_image)] = 0

                    cache.parent.mkdir(exist_ok=True)
                    np.save(cache, bg_image)

                lo, hi = float(np.quantile(bg_image, 0.01)), float(
                    np.quantile(bg_image, 0.99)
                )

                def apply():
                    img.data = dict(image=[bg_image])
                    cmap.low, cmap.high = lo, hi
                    status.text = "Ready."

                doc.add_next_tick_callback(apply)  # thread-safe UI update

            doc.add_next_tick_callback(
                lambda: Thread(target=load_background, daemon=True).start()
            )

        bpl.show(modify_doc)

    @record_call
    def save_preview_movie(
        self,
        *,
        grid: list[str] = ["raw", "mcor"],
        downsample_ratio: float = 0.03,
        downsample_type: str = "skip",
        raw_of_test: bool = False,
        parts: None | Sequence[Sequence[int]] = None,
        save_folder: str = r"./movies",
        frame_rate: float = 30,
        q_min: float = 1.0,
        q_max: float = 99.5,
        levels: None | Sequence[float] = None,
        title: None | str = None,
        codec: str = "MJPG",
        extension: str = "avi",
        size: float = 1.0,
    ) -> Path:
        """
        Save a preview video of this group's movies, side by side

        **USAGE**
        ```python
            group = db.groups[some_index]
            group.save_preview_movie()
            group.save_preview_movie(grid=["raw"], downsample_ratio=0.1)
        ```

        **PARAMETERS**
        *What goes in the movie*
        - `grid`: which movies to show, one or two of "raw", "test", "mcor"
        - `downsample_ratio`: fraction of frames to keep
        - `downsample_type`: how to drop frames ("average" or "skip")
        - `raw_of_test`: raw movies of the latest test's acquisitions only,
        the same frames as its "test" panel (always so with "test" in `grid`)
        - `parts`: "raw" or "mcor" movies of these parts only, in order, as
        `[acq_id, first frame, frames]` (a part that is all of its acquisition
        is read whole, as a test reads it), so the video shows the frames of
        a test video

        **ALERT:** "average" reads every frame and averages them down, which
        looks less noisy but smooths away residual motion. "skip" (the default)
        reads only the frames it keeps, which is much faster over the network.

        *How it is saved*
        - `save_folder`: where to write it. A path starting with `"."` is taken
          from the project's folder, or from the main folder when the database
          has no project. Any
          other path is used as given. (r is to use \\ in the path)
        - `frame_rate`: how fast to play the video (frames/s)
        - `q_min`, `q_max`: percentiles shown as black and white
        - `levels`: the values shown as black and white instead, so several
        videos compare (the ones used are left in `preview_levels`)
        - `title`: a label in the top right corner (a test's name, say)
        - `codec`, `extension`: how to encode
        - `size`: the video's size from the movies' (0.5: half as wide and
        high, a quarter of the file)

        **EXAMPLES**
        - Every raw movie of the group, one after the other
        ```python
        group.save_preview_movie(grid=["raw"])
        ```

        - Raw on the left, motion corrected on the right
        ```python
        group.save_preview_movie(grid=["raw", "mcor"])
        ```
        """
        # Two panels are for comparing against raw movies
        # So it must be "raw" and ("mcor" or "test")
        if not (
            len(grid) == 1
            or (
                len(grid) == 2
                and MovieType.RAW.value in grid
                and (MovieType.MCOR.value in grid or MovieType.TEST.value in grid)
            )
        ):
            raise ValueError(
                "'grid' must be one of ['raw'], ['mcor'], ['test'], "
                "['raw', 'test'], ['raw', 'mcor'], ['test', 'raw'], "
                f"['mcor', 'raw'], but instead got {grid!r}."
            )

        if downsample_type not in ("average", "skip"):
            raise ValueError(
                "'downsample_type' must be 'average' or 'skip', "
                f"but instead got {downsample_type!r}."
            )

        if parts is not None and (raw_of_test or MovieType.TEST.value in grid):
            raise ValueError("'parts' are of raw or mcor movies, not of a test.")

        movie_types = tuple(MovieType(name) for name in grid)

        folder = (
            (self.db.files_folder / save_folder).resolve()
            if save_folder[0] == "."
            else Path(save_folder).resolve()
        )
        folder.mkdir(parents=True, exist_ok=True)

        path = folder / self._output_name(
            "_".join(t.value for t in movie_types), extension
        )

        logger.info(f"Saving movie to {path}")

        movie, frame_acq, frame_in_acq, frame_labels, frames_in = (
            self._load_preview_movie(
                movie_types, downsample_ratio, downsample_type, raw_of_test, parts
            )
        )

        # The experiments shown (np.unique: frame_acq repeats acq_ids)
        acq_ids = np.unique(frame_acq)
        shown = self.acquisitions.loc[acq_ids]
        experiments = self.experiments.loc[shown["exp_id"]]

        # Speed relative to real-time is more informative than downsample_ratio
        # when viewing the movie. However, the latter is a better control of
        # how long this function will take to run, so we keep it as an parameter.
        speed = frame_rate * frames_in / (experiments["frame_rate"].mean() * len(movie))

        # Groups are assumed to have only one um/px, so we use only the first
        # experiment to compute the ratio. Ratio can be direction-dependent, so
        # we use width_um / width_px because the scale bar is horizontal.
        first = self.experiments.iloc[0]
        um_per_px = float(first["width_um"]) / int(first["width_px"])

        self.preview_levels = _write_preview_movie(
            path,
            movie,
            frame_rate=frame_rate,
            panels=[movie_type.value for movie_type in movie_types],
            frame_labels=frame_labels,
            um_per_px=um_per_px,
            speed=speed,
            q_min=q_min,
            q_max=q_max,
            levels=levels,
            title=title,
            codec=codec,
            size=size,
        )

        # Which frame of which acquisition each video frame is, beside it
        write_frame_map(frame_map_path(path), frame_acq, frame_in_acq)

        # outputs table stores paths relative to main_folder, so a save_folder
        # somewhere else cannot be recorded (it would not be useful).
        if path.is_relative_to(self.db.main_folder):
            self.add_output_file(path)

        self.set_output(
            {
                "grid": list(grid),
                "file": path.name,
                "speed": round(speed, 1),
                "levels": list(self.preview_levels),
            }
        )
        logger.info(f"{CHECK} Wrote {len(movie)} frames at {speed:.0f}x real time.")

        return path

    def _movie_paths(
        self,
        movie_types: tuple[MovieType, ...],
        raw_of_test: bool = False,
        parts: None | Sequence[Sequence[int]] = None,
    ) -> dict[MovieType, list[tuple[int, Path, None | int, None | int]]]:
        """
        Every file each panel needs, checked before anything is loaded, as
        `(acq_id, path, first, frames)`. `first` is `None` for a whole
        acquisition, else where its frames start in the acquisition; `frames`
        is `None` when `path` has just those frames (a test reads a segment
        of a long acquisition from a copy, see `_pair_with_raw`), else how
        many frames of `path` to read from `first` (one of `parts`, see
        `save_preview_movie`).

        This is to do checks upfront, since files can be very slow to load.
        """
        test_acq_ids: list[int] = []
        raw_paths: list[Path] = []
        test_paths: list[Path] = []
        first_frames: list[None | int] = []

        of_test = MovieType.TEST in movie_types or raw_of_test

        # Raises if the test files are missing
        if of_test:
            test_acq_ids, raw_paths, test_paths, first_frames = (
                self._latest_test_movies()
            )

        paths_by_type: dict[
            MovieType, list[tuple[int, Path, None | int, None | int]]
        ] = {}

        for movie_type in movie_types:
            if movie_type == MovieType.TEST:
                pairs = [
                    (acq_id, path, first, None)
                    for acq_id, path, first in zip(
                        test_acq_ids, test_paths, first_frames
                    )
                ]

            # A test uses a slice of the raw files, so only pick those
            elif of_test:
                pairs = [
                    (acq_id, path, first, None)
                    for acq_id, path, first in zip(
                        test_acq_ids, raw_paths, first_frames
                    )
                ]

            else:
                stored = (
                    self.acquisitions["raw_path"]
                    if movie_type == MovieType.RAW
                    else self.mcor_files["mcor_path"]
                )
                pairs = [
                    (
                        int(cast(int, acq_id)),
                        self.db.main_folder / cast(str, path),
                        None,
                        None,
                    )
                    for acq_id, path in stored.items()
                ]

                if parts is not None:
                    pairs = self._parts_of(pairs, parts, movie_type)

            if not pairs:
                raise RuntimeError(
                    f"{self!r} has no {movie_type.value} files to put in a movie."
                )

            missing = [path for _, path, *_ in pairs if not path.is_file()]

            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} of {len(pairs)} {movie_type.value} files are "
                    f"not where the database says, starting with '{missing[0]}'."
                )

            paths_by_type[movie_type] = pairs

        return paths_by_type

    def _parts_of(
        self,
        pairs: list[tuple[int, Path, None | int, None | int]],
        parts: Sequence[Sequence[int]],
        movie_type: MovieType,
    ) -> list[tuple[int, Path, None | int, None | int]]:
        """
        The files of `pairs` (every acquisition, see `_movie_paths`) for each
        of `parts` (`[acq_id, first, frames]`): the whole file for a part
        that is all of its acquisition, else its frames.
        """
        files = {acq_id: path for acq_id, path, _, _ in pairs}
        counts = self.acquisitions["frame_count"]
        chosen: list[tuple[int, Path, None | int, None | int]] = []

        for acq_id, first, frames in ((int(a), int(f), int(n)) for a, f, n in parts):
            if acq_id not in files:
                raise RuntimeError(
                    f"{self!r} has no {movie_type.value} file of acquisition {acq_id}."
                )

            whole = first == 0 and frames == int(counts[acq_id])
            chosen.append(
                (acq_id, files[acq_id], *((None, None) if whole else (first, frames)))
            )

        return chosen

    def _load_preview_movie(
        self,
        movie_types: tuple[MovieType, ...],
        downsample_ratio: float,
        downsample_type: str,
        raw_of_test: bool = False,
        parts: None | Sequence[Sequence[int]] = None,
    ) -> tuple[cm.movie, np.ndarray, np.ndarray, list[str], int]:
        """
        Load and downsample the movies for `movie_types`, side by side (of
        `raw_of_test` and `parts` as `save_preview_movie` takes them).

        Frames go along time and the types along width, so a two-type grid is
        one movie with the panels next to each other.

        Returns `(movie, frame_acq, frame_in_acq, frame_labels, frames_in)`:
        `frame_acq` says which acquisition each frame came from,
        `frame_in_acq` which frame of it (the middle of the frames averaged,
        for "average"), `frame_labels` what the video calls it (`acq 12`, or
        `acq 12  frames 501-1000` for a segment of a long acquisition), and
        `frames_in` how many frames the files of a panel have in all. Panels
        share the time axis, so one of each is enough.

        NOTE:
        - We check that the frame -> acq_id map is the same for all panels.
        - We don't assume that acquisitions have the same number of frames.
        - Given the last constraint we must compute `frame_acq` here.
        """
        import caiman as cm

        movie_chains = []
        labels: list[np.ndarray] = []
        within: list[np.ndarray] = []
        named: list[list[str]] = []
        frames_in = 0
        paths_by_type = self._movie_paths(movie_types, raw_of_test, parts)

        for movie_type in movie_types:
            movie_paths = paths_by_type[movie_type]

            logger.info(
                f"Adding {len(movie_paths)} {movie_type.value} files to the movie."
            )

            # "skip" reads only the frames it keeps, rather than reading a whole
            # movie to average it away. Same number of frames out either way.
            movie_chain = None
            frame_acq = []
            frame_in_acq = []
            frame_labels: list[str] = []
            total_frames = 0

            for acq_id, path, first, count in tqdm(
                movie_paths, desc=f"Loading {movie_type.value} movies"
            ):
                # Some frames of the file (a part of a long acquisition), from
                # the first of them
                start = 0 if count is None else int(cast(int, first))

                if downsample_type == "skip":
                    # This should be equal for all acquisitions in the movie.
                    # We recompute every time, though, to always match what the
                    # "else" path would produce.
                    if count is None:
                        frames_to_keep, total = _frames_to_keep(path, downsample_ratio)
                    else:
                        frames_to_keep = _spread_frames(count, downsample_ratio)
                        total = count

                    movie = cm.load(path, subindices=start + frames_to_keep)

                    # Reading a single frame drops the time axis, and the movies
                    # are stacked along it. Happens whenever the ratio is small
                    # enough to keep one frame per file.
                    if movie.ndim == 2:
                        movie = movie[np.newaxis]

                    frame_in_acq.append((first or 0) + np.asarray(frames_to_keep, int))

                else:
                    movie = (
                        cm.load(path)
                        if count is None
                        else cm.load(path, subindices=np.arange(start, start + count))
                    )
                    total = len(movie)
                    movie = movie.resize(1, 1, downsample_ratio)
                    bins = total / len(movie)
                    frame_in_acq.append(
                        (first or 0)
                        + ((np.arange(len(movie)) + 0.5) * bins).astype(int)
                    )

                total_frames += total

                frame_acq.append(np.full(len(movie), acq_id))
                frame_labels += [
                    (
                        f"acq {acq_id}"
                        if first is None
                        else f"acq {acq_id}  frames {first + 1}-{first + total}"
                    )
                ] * len(movie)

                movie_chain = (
                    movie
                    if movie_chain is None
                    else cm.concatenate([movie_chain, movie], axis=0)
                )

                logger.info(f"  {path}")

            movie_chains.append(movie_chain)
            labels.append(np.concatenate(frame_acq))
            within.append(np.concatenate(frame_in_acq))
            named.append(frame_labels)
            frames_in = frames_in or total_frames

        # frame -> acq_id map represented by frame_acq must be the same
        # for all panels, or else something upstream failed.
        if any(not np.array_equal(labels[0], other) for other in labels[1:]):
            raise RuntimeError(
                f"Could not match frames from "
                f"{' and '.join(t.value for t in movie_types)} files."
            )

        movie_chain = cm.concatenate(movie_chains, axis=2)

        return movie_chain, labels[0], within[0], named[0], frames_in

    @memorize_params
    @record_call
    def run_motion_correction(
        self,
        *,
        use_gui_parameters: bool = True,
        is_test: bool = True,
        test_acqs: int = TEST_ACQS,
        test_segments: None | Sequence[Sequence[int]] = None,
        reference_acqs: int = REFERENCE_ACQS,
        border_nan: bool | str = "copy",
        nonneg_movie: bool = False,
        pw_rigid: bool = True,
        shifts_opencv: bool = False,
        max_deviation_um: float = DEFAULT_MAX_DEVIATION_UM,
        max_shift_um: list[float] = DEFAULT_MAX_SHIFT_UM,
        overlap_um: list[float] = DEFAULT_OVERLAP_UM,
        strides_um: list[float] = DEFAULT_STRIDES_UM,
        gsig_filt_um: None | float = None,
        reuse_reference: bool = False,
        batch_acqs: int = FINAL_BATCH_ACQS,
        report_positions: Sequence[int] = (),
        resume: bool = True,
        by_condition: bool = True,
    ) -> None:
        """
        Method that does test/final motion correction

        **USAGE**
        ````python
        db    = Database(main_folder)
        group = db.groups[some_index]
        group.run_motion_correction(...)
        ```

        **LIST OF PARAMETERS**

        *Basic Parameters*
        - `use_gui_parameters`: Override parameters with latest `pick_mcor_parameters()` values
        - `use_last_parameters`: Use parameters from last run as the defaults
        - `is_test`: Whether to run on a few acquisitions only
        - `test_acqs`: how many acquisitions to use in a test. (Ignored if
        `is_test == False`.) Picks will be evenly spread over the experiment and
        centered on its middle. All acquisitions in both test and final motion
        corrections are aligned to the same template. A long acquisition (a
        grab of thousands of frames) counts as its segments of about
        `SEGMENT_FRAMES` frames (see `odyn.registration.segments`), so a test
        reads about as much whatever the files. The segments picked are
        copied to the caiman temporary folder, and the reference takes its
        frames from segments too.
        - `test_segments`: the segments a test runs on instead, as
        `[acq_id, first frame, frames]` (those of `prepare_mcor`)
        - `by_condition`: take the test acquisitions and the reference from
        every condition alike (the acquisition annotation `condition`): a
        share of each, spread over that condition. Acquisitions with no
        condition count as one more; with one condition, or none annotated,
        it changes nothing.

        *Reference*
        - `reference_acqs`: how many acquisitions, spread around the middle of
        the experiment (of each condition, with `by_condition`), the reference
        image is built from. Every acquisition is
        aligned to that one image (saved as `reference_group_<id>.tif` in the
        `processed/mcor` folder of the first). `0` leaves it to caiman, which
        aligns each acquisition to the template of the one before, starting
        from the first.
        - `reuse_reference`: align to the reference saved by an earlier run,
        when there is one, instead of building it again (runs that should be
        compared, like a sweep's, then share the same one)
        - `batch_acqs`: a final correction corrects and saves this many
        acquisitions at a time, so caiman's temporary files (float32 copies
        of the movies) fit the scratch disk; with a reference this changes
        nothing in the result
        - `report_positions`: in a final correction, the acquisitions (by
        position) a report is written from afterwards: their temporary files
        are kept, and their files and every frame's shift are left in
        `report_parts` (see `test_motion_correction(whole=True)`)
        - `resume`: a final correction stopped partway (a job time limit,
        say) goes on from the batch after the last one saved, when it runs
        again with the same settings and reference. Each batch, once saved,
        is written down in `progress_group_<id>.json` beside the reference,
        with the frame shifts in `full/parts/` of the test folder, which a
        resumed run picks up. Every batch saved (the job stopped after them,
        while writing the previews, say): only the steps after the batches
        run again. `False` starts over.

        *CaImAn motion correction parameters (before metadata adjustments)*
        - `border_nan`: copy along the boundary (if `True`, fill in with NaN)
        - `nonneg_movie`: make SAVED movie mostly non-negative
        - `pw_rigid`: Piecewise-rigid (`True`) or rigid motion correction
        - `shifts_opencv`: `True` = bicubic, `False` = FFT (True is faster)
        - `max_deviation_um`: max deviation for patch with respect to rigid shifts
        - `max_shift_um`: max allowed rigid shift
        - `overlap_um`: overlap between patches (patch = strides + overlaps)
        - `strides_um`: start a new patch every x or y um (only for pw-rigid)
        - `gsig_filt_um`: register on frames high-pass filtered with a
        Gaussian this wide (caiman's `gSig_filt`, here in um), so patches
        follow cells rather than the dim background; the movie saved is not
        filtered. The reference is filtered the same way, and caiman needs
        `shifts_opencv`, so it is turned on

        **EXAMPLES**
        ```python
        group.run_motion_correction(
            is_test=False,
            use_gui_parameters=False,
            overlap = [48.0, 48.0]
        )
        ```
        """
        import caiman as cm
        from caiman.motion_correction import MotionCorrect

        from .mcor_report import FullReport

        # --- Optionally override parameters with GUI-picked values --- #
        # These override both the passed arguments and use_last_parameters.

        if use_gui_parameters:
            gui = self.latest_output("Group.pick_mcor_parameters")

            if gui is None:
                logger.warning(
                    "use_gui_parameters=True but no saved parameters found; "
                    "run pick_mcor_parameters() first. Using provided values."
                )
            else:
                logger.info("Loaded motion-correction parameters from the GUI.")
                max_deviation_um = cast(
                    float, gui.get("max_deviation_um", max_deviation_um)
                )
                max_shift_um = cast(list[float], gui.get("max_shift_um", max_shift_um))
                overlap_um = cast(list[float], gui.get("overlap_um", overlap_um))
                strides_um = cast(list[float], gui.get("strides_um", strides_um))

        # --- Validate and adjust parameters to reasonable values --- #

        # caiman filters the frames, not a template it is given, and only
        # shifts filtered piecewise runs with OpenCV
        if gsig_filt_um is not None:
            shifts_opencv = True

        # A test runs on segments: whole acquisitions, and pieces of long
        # ones (see `odyn.registration.segments`)
        cut = self._segments()
        picked: list[int] = []

        if is_test and test_segments is None:
            picked = self._test_segments(test_acqs, by_condition)
        elif is_test:
            picked = self._segment_positions(test_segments)

        chosen = [cut[i] for i in picked]
        positions = (
            [position for position, _, _ in chosen]
            if is_test
            else list(range(len(self.acquisitions)))
        )
        acquisitions_slice = self.acquisitions.iloc[positions]

        max_shift_um = self._max_shift_um(max_shift_um)

        # Record the values actually used (after GUI overrides, is_test
        # adjustments, and clamping) so the run is reproducible from
        # parameters_used, even if it fails below.
        self.update_parameters_used(
            {
                "acq_ids": [int(i) for i in acquisitions_slice.index],
                "max_deviation_um": max_deviation_um,
                "max_shift_um": max_shift_um,
                "overlap_um": overlap_um,
                "strides_um": strides_um,
                "gsig_filt_um": gsig_filt_um,
                "shifts_opencv": shifts_opencv,
            }
        )

        if self._partial(chosen):
            self.update_parameters_used({"segments": self._segment_rows(chosen)})

        # --- Get settings for CaImAn MotionCorrection class --- #

        # Get raw paths
        raw_paths = [self.db.main_folder / p for p in acquisitions_slice["raw_path"]]

        assert raw_paths, "The group has no acquisitions."

        # A test reads the raw file of a segment that is a whole acquisition,
        # and a copy of the frames of any other, beside the caiman temporary
        # files
        if is_test:
            raw_paths = self._segment_files(chosen, raw_paths)

        # CaImAn only uses pixels as units, so we make the conversion
        factor = self._um_per_px()

        settings = {
            "border_nan": border_nan,
            "pw_rigid": pw_rigid,
            "shifts_opencv": shifts_opencv,
            "nonneg_movie": nonneg_movie,
            "max_deviation_rigid": float(max_deviation_um) / min(factor),
            "max_shifts": um_to_pixels(max_shift_um, factor),
            "overlaps": um_to_pixels(overlap_um, factor),
            "strides": um_to_pixels(strides_um, factor),
        }

        if gsig_filt_um is not None:
            width_px = max(1, round(gsig_filt_um / min(factor)))
            settings["gSig_filt"] = [width_px, width_px]

        # --- Run the motion correction --- #

        logger.info("Starting motion correction...")

        n_processes = _worker_count()
        logger.info(f"Using {n_processes} workers.")
        self.update_parameters_used({"n_processes": n_processes})

        template = None
        saved = self._reference_path()

        # A final correction stopped partway (or after its last batch) was
        # aligned to the saved reference: so are the batches left
        resuming = not is_test and resume and self._saved_with(saved)

        if reference_acqs > 0 and (reuse_reference or resuming) and saved.is_file():
            logger.info(f"Using the reference saved in {saved.name}.")
            template = tifffile.imread(saved)
            self.update_parameters_used(
                {"reference_reused": saved.relative_to(self.db.main_folder).as_posix()}
            )

        elif reference_acqs > 0:
            template = self._reference_template(
                reference_acqs, settings["max_shifts"], by_condition
            )

        # A final correction goes in batches of acquisitions, each saved and
        # its temporary files deleted before the next: caiman's float32 copies
        # of a whole experiment would not fit the node's scratch disk. With a
        # reference every acquisition is aligned to the same image, so batches
        # change nothing; without one caiman carries its template from file to
        # file, so it then runs on all of them at once.
        batch = len(raw_paths) if is_test or template is None else max(1, batch_acqs)
        batches = [
            list(range(start, min(start + batch, len(raw_paths))))
            for start in range(0, len(raw_paths), batch)
        ]

        if not is_test:
            self.update_parameters_used({"batch_acqs": batch})

        _, dview, _ = cm.cluster.setup_cluster(
            backend="multiprocessing", n_processes=n_processes, single_thread=False
        )

        # caiman adds an offset (minus the movie's minimum) to every frame while
        # aligning it and takes it off after, finding it in the first file it is
        # given. The batches after the first are given the first's, as one run
        # on every file would have, or rounding makes them differ slightly.
        min_mov = None
        self.clipped_values = self.saved_values = 0
        kept = set(report_positions)

        # Every frame's shift and match with the reference, for the full run
        # page (`_write_full_summary`); the matches are measured as each
        # acquisition is saved
        self.full_parts: dict[str, list] = {}
        self.full_reference = template
        self.full_margin = max(int(v) for v in settings["max_shifts"]) + 2
        # The report on every acquisition, built as each is saved
        self._full_report = (
            None
            if is_test or template is None
            else FullReport(template, self.full_margin)
        )
        self.full_positions = {
            int(acq_id): position
            for position, acq_id in enumerate(self.acquisitions.index)
        }
        self.report_parts: dict[str, list] = {
            "raw": [],
            "mmap": [],
            "shifts": [],
            "patch_dy": [],
            "patch_dx": [],
        }

        # A final correction stopped partway goes on from where it stopped
        done = 0
        self.resumed_files: set[Path] = set()

        if not is_test and template is not None:
            done = self._start_progress(
                {
                    "settings": jsonable(settings),
                    "reference_sha1": _sha1(saved),
                    "acq_ids": [int(i) for i in acquisitions_slice.index],
                    "batch_acqs": batch,
                },
                len(batches),
                resume,
            )

            if done:
                min_mov = self.progress.get("min_mov")
                logger.info(
                    f"Resuming: batches 1 to {done} of {len(batches)} were saved "
                    "before."
                    + (
                        " Only the steps after them run."
                        if done == len(batches)
                        else ""
                    )
                )
                self.update_parameters_used({"resumed_after_batch": done})

        try:
            for number, positions_in in enumerate(batches, start=1):
                if number <= done:
                    continue

                if len(batches) > 1:
                    logger.info(
                        f"Batch {number} of {len(batches)}: acquisitions "
                        f"{positions_in[0] + 1} to {positions_in[-1] + 1}"
                    )

                paths = [raw_paths[i] for i in positions_in]
                offset = {} if min_mov is None else {"min_mov": min_mov}
                self.mc = MotionCorrect(paths, dview=dview, **settings, **offset)
                self.mc.motion_correct(
                    template=_filtered(template, settings.get("gSig_filt")),
                    save_movie=True,
                )
                min_mov = getattr(self.mc, "min_mov", None)

                # What it was aligned to (None: caiman's own), and the file
                # it is saved in, for test reports
                self.mc_reference = template
                self.mc_reference_file = None if template is None else saved

                if not is_test:
                    mmaps = list(self.mc.mmap_file)
                    marks = self._part_marks()
                    self._keep_for_report(positions_in, acquisitions_slice, kept)
                    self._keep_full_shifts(positions_in, acquisitions_slice)
                    self._save_mcor_files(
                        [acquisitions_slice.index[i] for i in positions_in],
                        mmaps,
                        paths,
                        keep={
                            mmaps[k] for k, i in enumerate(positions_in) if i in kept
                        },
                    )

                    if template is not None:
                        self._batch_saved(number, positions_in, marks, min_mov)

            # Every batch saved before: what the steps after them read of
            # the correction (its settings as caiman sets them, the
            # reference), without correcting anything
            if done == len(batches):
                offset = {} if min_mov is None else {"min_mov": min_mov}
                self.mc = MotionCorrect(
                    [raw_paths[i] for i in batches[-1]],
                    dview=dview,
                    **settings,
                    **offset,
                )
                self.mc_reference = template
                self.mc_reference_file = None if template is None else saved

        # Always stop the server after motion correction
        finally:
            cm.stop_server(dview=dview)

        logger.info("Finished motion correction")

        if not is_test:
            share = 100 * self.clipped_values / max(1, self.saved_values)
            logger.info(
                f"Saved as int16; {self.clipped_values} values ({share:.4f}%) "
                "clipped to the raw frames' range."
            )
            self.set_output(
                {
                    "saved_dtype": "int16",
                    "clipped_values": int(self.clipped_values),
                    "clipped_pct": round(share, 6),
                }
            )
            self._write_full_summary()

            if self._full_report is not None:
                self._write_full_report(settings)

            if template is not None:
                self._progress_finished()

        if is_test:
            # Record what caiman wrote so save_preview_movie can find it after a restart
            self.set_output({"mmap_names": [Path(p).name for p in self.mc.mmap_file]})
            self.test_mmap_paths = [Path(p) for p in self.mc.mmap_file]

    # --- Resuming a final correction (see `run_motion_correction`) --- #

    def _progress_path(self) -> Path:
        """Where a final correction writes down its batches: by the reference."""
        return self._reference_path().with_name(f"progress_group_{self.group_id}.json")

    def _parts_folder(self) -> Path:
        """Each saved batch's per-frame numbers, for a resumed run."""
        return self.mcor_test_folder() / FULL_FOLDER / PARTS_FOLDER

    def _saved_with(self, reference: Path) -> bool:
        """
        Whether a final correction saved batches aligned to `reference` as it
        is now (its SHA-1 unchanged since), finished or not.
        """
        try:
            before = read_json(self._progress_path())
        except (OSError, ValueError):
            return False

        return (
            bool(before.get("done"))
            and reference.is_file()
            and before.get("key", {}).get("reference_sha1") == _sha1(reference)
        )

    def _start_progress(self, key: dict, batches: int, resume: bool) -> int:
        """
        Pick up what an earlier run of the same correction (`key`: settings,
        reference, acquisitions, batch size) saved, when `resume`, and return
        how many batches it saved: their numbers are put back in `full_parts`
        and `report_parts`. Finished too, so a run again after a job stopped
        past the last batch (or to write the videos again) does not correct
        everything again. Otherwise start over: a new progress file, no parts.
        Kept when finished, as a record.
        """
        path = self._progress_path()

        try:
            before = read_json(path)
        except (OSError, ValueError):
            before = None

        if (
            resume
            and before is not None
            and before.get("key") == key
            and before.get("batches") == batches
            and before.get("done")
            and all(
                (self._parts_folder() / batch["parts"]).is_file()
                for batch in before["done"]
            )
        ):
            self.progress = before | {"finished": False}

            for batch in before["done"]:
                self._load_batch(batch)

            self._write_progress()

            return len(before["done"])

        for old in self._parts_folder().glob("batch_*.npz"):
            old.unlink(missing_ok=True)

        self.progress = {
            "group_id": self.group_id,
            "key": key,
            "batches": batches,
            "done": [],
            "min_mov": None,
            "finished": False,
            "started_at": _now(),
            "call_ids": [],
        }
        self._write_progress()

        return 0

    def _write_progress(self) -> None:
        """The progress file, written whole, then put in place."""
        self.progress.setdefault("call_ids", [])

        if self.current_call_id not in self.progress["call_ids"]:
            self.progress["call_ids"].append(self.current_call_id)

        write_json(self._progress_path(), jsonable(self.progress))

    def _part_marks(self) -> dict[str, int]:
        """How long each list of parts is, before a batch adds its own."""
        report = getattr(self, "_full_report", None)

        return {
            **{f"full:{k}": len(v) for k, v in self.full_parts.items()},
            **{f"report:{k}": len(v) for k, v in self.report_parts.items()},
            "full_report_rows": 0 if report is None else len(report.rows),
        }

    def _batch_saved(
        self, number: int, positions_in: list[int], marks: dict, min_mov
    ) -> None:
        """
        Write down batch `number`, saved: its per-frame numbers (what it
        added to the parts since `marks`), then its line in the progress file.
        """
        arrays = {}

        for k, values in self.full_parts.items():
            new = values[marks.get(f"full:{k}", 0) :]

            if k in ("acq_ids", "frame_counts"):
                arrays[f"full:{k}"] = np.asarray(new, np.int64)
            else:
                arrays[f"full:{k}"] = (
                    np.concatenate(new).astype(np.float32)
                    if new
                    else np.zeros(0, np.float32)
                )
                arrays[f"full_lengths:{k}"] = np.asarray([len(v) for v in new])

        for k in ("shifts", "patch_dy", "patch_dx"):
            new = self.report_parts[k][marks.get(f"report:{k}", 0) :]

            if new:
                arrays[f"report:{k}"] = np.concatenate(new)
                arrays[f"report_lengths:{k}"] = np.asarray([len(v) for v in new])

        # The report on every acquisition, as it stands after this batch
        report = getattr(self, "_full_report", None)
        rows = []

        if report is not None:
            rows = report.rows[marks.get("full_report_rows", 0) :]
            arrays |= {f"report_state:{k}": v for k, v in report.state().items()}

        folder = self._parts_folder()
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / f"batch_{number:03d}.npz"
        np.savez(file, **arrays)

        # The report reads these acquisitions' corrected files as saved
        start = marks.get("report:raw", 0)
        raw = [Path(p) for p in self.report_parts["raw"][start:]]
        main = self.db.main_folder
        self.progress["done"].append(
            {
                "batch": number,
                "parts": file.name,
                "acq_ids": [
                    int(i) for i in self.full_parts["acq_ids"][-len(positions_in) :]
                ],
                "report_raw": [p.relative_to(main).as_posix() for p in raw],
                "report_mcor": [
                    _mcor_path(p).relative_to(main).as_posix() for p in raw
                ],
                "report_rows": rows,
                "saved_at": _now(),
            }
        )
        self.progress["min_mov"] = None if min_mov is None else float(min_mov)
        self._write_progress()

    def _load_batch(self, batch: dict) -> None:
        """Put back the per-frame numbers of a batch saved by an earlier run."""
        with np.load(self._parts_folder() / batch["parts"]) as content:
            arrays = {key: content[key] for key in content.files}

        def split(values, lengths):
            edges = np.concatenate([[0], np.cumsum(lengths)]).astype(int)
            return [values[a:b] for a, b in zip(edges[:-1], edges[1:])]

        report = getattr(self, "_full_report", None)

        if report is not None and batch.get("report_rows") is not None:
            # The state is cumulative: the last batch's is the one kept
            state = {
                key.partition(":")[2]: values
                for key, values in arrays.items()
                if key.startswith("report_state:")
            }

            if state:
                report.restore(report.rows + batch["report_rows"], state)

        for key, values in arrays.items():
            kind, _, name = key.partition(":")

            if kind == "full":
                if name in ("acq_ids", "frame_counts"):
                    self.full_parts.setdefault(name, []).extend(int(v) for v in values)
                else:
                    self.full_parts.setdefault(name, []).extend(
                        split(values, arrays[f"full_lengths:{name}"])
                    )
            elif kind == "report":
                self.report_parts[name].extend(
                    split(values, arrays[f"report_lengths:{name}"])
                )

        main = self.db.main_folder
        self.report_parts["raw"].extend(main / p for p in batch["report_raw"])
        # caiman's temporary files went with the job: the saved files instead
        saved = [main / p for p in batch["report_mcor"]]
        self.report_parts["mmap"].extend(str(p) for p in saved)
        self.resumed_files.update(saved)

    def _write_full_report(self, settings: None | dict = None) -> list[Path]:
        """
        The report on every acquisition (`_full_report`, see
        `mcor_report.FullReport`) into `full/` of the test folder, with every
        frame's shift from the full run's numbers when there.
        """
        from .mcor_report import SHIFTS_SUMMARY

        folder = self.mcor_test_folder() / FULL_FOLDER
        shifts = counts = None

        try:
            with np.load(folder / SHIFTS_SUMMARY) as summary:
                shifts = np.stack([summary["dy"], summary["dx"]], axis=1)
                counts = summary["frame_counts"]
        except (OSError, KeyError, ValueError):  # corrected before it was written
            pass

        max_shifts = getattr(getattr(self, "mc", None), "max_shifts", None)
        paths = self._full_report.write(
            folder,
            shifts,
            counts,
            max_shifts,
            None if settings is None else jsonable(settings),
        )
        logger.info(f"Wrote the report on every acquisition to {folder}")

        return paths

    @record_call
    def full_report(self) -> Path:
        """
        The report on every acquisition of the saved final correction, as a
        whole correction writes it now (see `mcor_report.FullReport`), for one
        corrected before: in `full/` of the test folder.

        **USAGE**
        ```python
        group = db.groups[some_index]
        folder = group.full_report()
        ```

        Reads every raw and corrected file once, so run it on the cluster
        (`python -m odyn.cluster <main_folder> full-report --group 7`). Needs
        the group's saved reference (`reference_group_<id>.tif`), which every
        correction since 2026-10 aligned to. Each frame's shift comes from the
        full run's numbers (`full/shifts_summary.npz`) when they are there.
        """
        from .mcor_report import FullReport, frame_correlations

        reference_path = self._reference_path()

        if not reference_path.is_file():
            raise FileNotFoundError(
                f"No saved reference for group {self.group_id} ({reference_path}): "
                "correct it again first."
            )

        files = self.mcor_files
        acquisitions = self.acquisitions

        if files.empty:
            raise ValueError(f"Group {self.group_id} has no saved correction.")

        reference = tifffile.imread(reference_path)
        margin = self._report_margin()
        report = FullReport(reference, margin)
        main = self.db.main_folder

        for position, acq_id in enumerate(acquisitions.index):
            if acq_id not in files.index:
                logger.warning(f"Acquisition {acq_id} has no saved correction.")
                continue

            raw_path = main / str(acquisitions.loc[acq_id, "raw_path"])
            raw = tifffile.imread(raw_path)
            movie = tifffile.imread(main / str(files.loc[acq_id, "mcor_path"]))
            report.add(
                position,
                int(acq_id),
                raw_path.name,
                raw.mean(axis=0, dtype=np.float64),
                movie.mean(axis=0, dtype=np.float64),
                frame_correlations(raw, reference, margin),
                frame_correlations(movie, reference, margin),
            )
            del raw, movie

        self._full_report = report
        paths = self._write_full_report()

        for path in paths:
            self.add_output_file(path)

        self._full_report = None
        folder = paths[0].parent
        self.set_output({"folder": folder.relative_to(main).as_posix()})

        return folder

    @record_call
    def save_mean_images(self, *, only_approved: bool = True) -> list[Path]:
        """
        The mean image of each corrected acquisition, and their average.
        Saved beside the group reference, in `processed/mcor/` of its first
        experiment, as float32. `mean_group_<id>.tif` is the average and
        `means_group_<id>.tif` has one page per acquisition, in the order of
        `acq_ids` in the call output, to follow the field drift.

        **USAGE**
        ```python
        group = db.groups[some_index]
        mean_path, means_path = group.save_mean_images()
        ```

        **PARAMETERS**
        - `only_approved`: only the acquisitions approved for analysis
        (`approved_mcor_files`). `False` takes every saved corrected file but
        those the latest raw check left out.

        Reads every corrected file once, and nothing else, so run it on the
        cluster (`python -m odyn.cluster <main_folder> mean-images --group 7`).
        """
        files = self.approved_mcor_files if only_approved else self.mcor_files

        if files.empty:
            if only_approved:
                raise ValueError(
                    f"Group {self.group_id} has no approved corrected files. "
                    "Approve them first, or pass only_approved=False."
                )
            raise ValueError(f"Group {self.group_id} has no saved correction.")

        left_out = set() if only_approved else set(self.raw_exclusions() or [])
        acq_ids = [
            int(a)
            for a in self.acquisitions.index
            if a in files.index and int(a) not in left_out
        ]

        if not acq_ids:
            raise ValueError(
                f"Group {self.group_id}: the raw check left out every saved acquisition."
            )
        main = self.db.main_folder
        paths = self._mean_image_paths()
        total = None

        with atomic_write(paths[0]) as average, atomic_write(paths[1]) as each:
            with tifffile.TiffWriter(each, bigtiff=True) as stack:
                for count, acq_id in enumerate(acq_ids, start=1):
                    movie = tifffile.imread(main / str(files.loc[acq_id, "mcor_path"]))
                    mean = movie.mean(axis=0, dtype=np.float64)
                    del movie
                    stack.write(mean.astype(np.float32), contiguous=True)

                    if total is None:
                        total = mean
                    else:
                        total += mean

                    if count % 20 == 0 or count == len(acq_ids):
                        logger.info(f"Averaged {count} of {len(acq_ids)} acquisitions.")

            tifffile.imwrite(average, (total / len(acq_ids)).astype(np.float32))

        for path in paths:
            self.add_output_file(path)

        self.set_output(
            {
                "mean": paths[0].relative_to(main).as_posix(),
                "means": paths[1].relative_to(main).as_posix(),
                "acq_ids": acq_ids,
            }
        )

        return list(paths)

    @record_call
    def save_cellpose_candidates(
        self, *, model: None | str = None, tile_um: None | float = None
    ) -> Path:
        """
        Cell candidates from Cellpose on the group mean image, to curate the
        ROIs from. Saved as `cellpose_group_<id>.h5` in
        `processed/segmentation/` of the first experiment; `odyn.segmentation`
        says what it holds and reads it. The call output has the number of
        `cells` Cellpose keeps at its defaults, and of candidate `basins` to add
        more from.

        **USAGE**
        ```python
        group = db.groups[some_index]
        path = group.save_cellpose_candidates()
        ```

        **PARAMETERS**
        - `model`: the Cellpose 4 model (`cpdino`, `cpdino-vitb`, `cpsam` or
        `cpsam_v2`), a file of that name in `.odyn/segmentation/` of the main
        folder. `None` takes `cpsam` if an experiment of the group is annotated
        deep (`depth_goal`), else `cpdino` (`segmentation.MODEL`).
        - `tile_um`: normalize the brightness in tiles this wide (um), which
        lifts dark regions. `None` normalizes the whole image at once.

        Needs the mean image (`save_mean_images`) and Cellpose 4. On two CPU
        cores it takes about 40 s for a field at 1 um/px; run it on the cluster
        (`python -m odyn.cluster <main_folder> cellpose --group 7`).
        """
        from . import segmentation

        if model is None:
            model = self._cellpose_model()
            self.update_parameters_used({"model": model})

        if model not in segmentation.MODELS:
            raise ValueError(
                f"Unknown model {model!r}; one of {', '.join(segmentation.MODELS)}."
            )

        means = self.latest_output("Group.save_mean_images")

        if not means:
            raise ValueError(
                f"Group {self.group_id} has no mean image. Run save_mean_images() first."
            )

        main = self.db.main_folder
        weights = main / ODYN_FOLDER / segmentation.WEIGHTS_FOLDER / model

        if not weights.is_file():
            raise FileNotFoundError(
                f"No {model} model at '{weights}'. Copy the Cellpose weights there."
            )

        experiment = self.experiments.iloc[0]
        um_per_px = (
            float(experiment["height_um"]) / int(experiment["height_px"]),
            float(experiment["width_um"]) / int(experiment["width_px"]),
        )
        tile_px = None if tile_um is None else max(1, round(tile_um / um_per_px[1]))
        image = tifffile.imread(main / means["mean"])
        found = segmentation.find_candidates(image, weights, tile_px=tile_px)
        found.settings.update(um_per_px=list(um_per_px), tile_um=tile_um)

        path = self._candidates_path()

        with atomic_write(path) as hidden:
            found.write(hidden)

        self.add_output_file(path)
        cells, basins = int(found.cells.size), int(found.basins.max())
        self.set_output(
            {
                "candidates": path.relative_to(main).as_posix(),
                "cells": cells,
                "basins": basins,
            }
        )
        logger.info(f"Cellpose kept {cells} cells, of {basins} candidates.")

        return path

    def _report_margin(self) -> int:
        """
        The edge left out of the measures: the largest shift allowed (px), as
        the last whole correction's report says, and 2 more.
        """
        try:
            metrics = read_json(self.mcor_test_folder() / "metrics.json")
            return max(int(v) for v in metrics["settings"]["max_shifts_px"]) + 2
        except (OSError, ValueError, KeyError, TypeError):
            return DEFAULT_REPORT_MARGIN_PX

    def _progress_finished(self) -> None:
        self.progress["finished"] = True
        self.progress["finished_at"] = _now()
        self._write_progress()

    def _keep_full_shifts(
        self, positions_in: list[int], acquisitions: pd.DataFrame
    ) -> None:
        """
        Every frame's shift from the batch caiman just corrected, for the full
        run (for piecewise rigid: the median of the patches, and their 10th
        and 90th percentiles).
        """
        parts = self.full_parts

        if self.mc.pw_rigid:
            patches = {
                "dy": np.asarray(self.mc.y_shifts_els, np.float32),
                "dx": np.asarray(self.mc.x_shifts_els, np.float32),
            }

            for name, values in patches.items():
                low, mid, high = np.percentile(values, [10, 50, 90], axis=1)
                parts.setdefault(name, []).append(mid.astype(np.float32))
                parts.setdefault(f"{name}_p10", []).append(low.astype(np.float32))
                parts.setdefault(f"{name}_p90", []).append(high.astype(np.float32))
        else:
            shifts = np.asarray(self.mc.shifts_rig, np.float32).reshape(-1, 2)
            parts.setdefault("dy", []).append(shifts[:, 0])
            parts.setdefault("dx", []).append(shifts[:, 1])

        parts.setdefault("acq_ids", []).extend(
            int(acquisitions.index[i]) for i in positions_in
        )
        parts.setdefault("frame_counts", []).extend(
            int(acquisitions["frame_count"].iloc[i]) for i in positions_in
        )

    def _write_full_summary(self) -> None:
        """
        The full run's per-frame numbers (`full/shifts_summary.npz`, as a
        test's, see `mcor_report`), from `full_parts`.
        """
        from .mcor_report import SHIFTS_SUMMARY

        parts = self.full_parts

        if not parts.get("dy"):
            return

        content = {
            key: np.concatenate(values).astype(np.float32)
            for key, values in parts.items()
            if key not in ("acq_ids", "frame_counts")
        }
        lengths = {len(values) for values in content.values()}

        if len(lengths) > 1:  # a match per frame missing: the shifts only
            content = {k: v for k, v in content.items() if "corr" not in k}

        content["acq_ids"] = np.asarray(parts["acq_ids"], np.int64)
        content["frame_counts"] = np.asarray(parts["frame_counts"], np.int64)
        path = self.mcor_test_folder() / FULL_FOLDER / SHIFTS_SUMMARY
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **content)
        self.add_output_file(path)
        self.full_parts = {}

    @record_call
    def save_full_previews(self, *, label: None | str = None) -> list[Path]:
        """
        The full run's videos: every acquisition raw, and as corrected and
        saved (`mcor_files`), a few frames each (`save_preview_movie`'s
        default), at half size, with the same black and white, in `full/` of
        the experiment's test folder. Each has its frame map beside it.

        **USAGE**
        ```python
        group = db.groups[some_index]
        group.save_full_previews()
        ```

        Run by the whole correction; for an experiment corrected before, run
        it alone (no plots then: their numbers are measured while correcting).
        `label` names the corrected video's panel (the run it was corrected
        with).
        """
        folder = str(self.mcor_test_folder() / FULL_FOLDER)
        raw = self.save_preview_movie(
            grid=["raw"], save_folder=folder, size=FULL_SIZE, title="raw"
        )
        levels = self.preview_levels
        corrected = self.save_preview_movie(
            grid=["mcor"],
            save_folder=folder,
            size=FULL_SIZE,
            levels=levels,
            title=label or "corrected",
        )
        self.set_output({"files": [raw.name, corrected.name], "levels": list(levels)})

        return [raw, corrected]

    def _keep_for_report(
        self, positions_in: list[int], acquisitions: pd.DataFrame, kept: set[int]
    ) -> None:
        """
        From the batch caiman just corrected (`positions_in`, in `acquisitions`),
        add to `report_parts` the acquisitions in `kept`: their raw and
        temporary files and each of their frames' shift (and every patch's).
        """
        if not kept & set(positions_in):
            return

        frames = [int(acquisitions["frame_count"].iloc[i]) for i in positions_in]
        edges = np.concatenate([[0], np.cumsum(frames)])

        if self.mc.pw_rigid:
            patch_dy = np.asarray(self.mc.y_shifts_els, float)
            patch_dx = np.asarray(self.mc.x_shifts_els, float)
            shifts = np.stack(
                [np.median(patch_dy, axis=1), np.median(patch_dx, axis=1)], axis=1
            )
        else:
            patch_dy = patch_dx = None
            shifts = np.asarray(self.mc.shifts_rig, float)

        parts = self.report_parts

        for k, position in enumerate(positions_in):
            if position not in kept:
                continue

            frame = slice(edges[k], edges[k + 1])
            parts["raw"].append(Path(self.mc.fname[k]))
            parts["mmap"].append(self.mc.mmap_file[k])
            parts["shifts"].append(shifts[frame])

            if patch_dy is not None and patch_dx is not None:
                parts["patch_dy"].append(patch_dy[frame])
                parts["patch_dx"].append(patch_dx[frame])

    def _save_mcor_files(
        self,
        acq_ids: Sequence,
        mmap_paths: Sequence[str],
        raw_paths: Sequence[Path],
        keep: set[str] = frozenset(),
    ) -> None:
        """
        Save a final correction's movies as TIFFs in `processed/mcor` beside
        each acquisition's `raw` folder, record them in `mcor_files`, and delete
        caiman's temporary files (but those in `keep`, which a report reads).

        Saved as the raw files are, int16, each frame clipped to its raw
        frame's range first, as NoRMCorre does (`as_raw`). How many values
        were clipped is logged and added to the call's output.
        """
        import caiman as cm

        insertion_query = """
            INSERT OR REPLACE INTO mcor_files
                ( acq_id
                , mcor_path
                , source
                , last_updated_by
                ) VALUES (?, ?, ?, ?);
        """

        for acq_id, mmap_path, raw_path in tqdm(
            zip(acq_ids, mmap_paths, raw_paths),
            desc="Saving mcor files",
            total=len(mmap_paths),
        ):
            raw_path = Path(raw_path)
            mcor_path = _mcor_path(raw_path)
            mcor_path.parent.mkdir(parents=True, exist_ok=True)

            raw = tifffile.imread(raw_path)
            movie, clipped = as_raw(np.asarray(cm.load(mmap_path)), raw)
            self.clipped_values += clipped
            self.saved_values += movie.size

            # Each frame's match with the reference, for the full run's plots
            reference = getattr(self, "full_reference", None)

            if reference is not None:
                from .mcor_report import frame_correlations

                margin = self.full_margin
                parts = self.full_parts
                raw_corr = frame_correlations(raw, reference, margin)
                corr = frame_correlations(movie, reference, margin)
                parts.setdefault("raw_corr", []).append(raw_corr)
                parts.setdefault("corr", []).append(corr)
                report = getattr(self, "_full_report", None)

                if report is not None:
                    report.add(
                        self.full_positions.get(int(acq_id), -1),
                        int(acq_id),
                        raw_path.name,
                        raw.mean(axis=0, dtype=np.float64),
                        movie.mean(axis=0, dtype=np.float64),
                        raw_corr,
                        corr,
                    )

            del raw

            if clipped:
                share = 100 * clipped / movie.size
                logger.info(
                    f"{raw_path.name}: {clipped} values ({share:.4f}%) clipped to "
                    "the raw frames' range."
                )

            # Threshold to switch to BigTIFF, checked against the size of the
            # file actually being saved. This needs to be checked because
            # tifffile does not complain, it just writes a file that cannot be
            # read back.
            big = movie.nbytes > BIGTIFF_BYTES

            if big:
                logger.info(f"{movie.nbytes / 2**30:.1f} GB, saving as BigTIFF.")

            # One page per frame, as the raw files are
            with tifffile.TiffWriter(mcor_path, bigtiff=big) as tif:
                tif.write(list(movie), shape=movie.shape[1:], dtype=movie.dtype)

            del movie

            # Record each file separately, so the lock is only held briefly.
            with self.db._locked() as con, con:
                con.execute(
                    insertion_query,
                    [
                        int(acq_id),
                        mcor_path.relative_to(self.db.main_folder).as_posix(),
                        McorSource.CAIMAN.value,
                        self.current_call_id,
                    ],
                )

            # Saved and recorded: caiman's copy is not needed any more
            if mmap_path not in keep:
                Path(mmap_path).unlink(missing_ok=True)

        # Reset mcor DataFrames
        self._tables.pop("mcor_files", None)
        self.db._tables.pop("mcor_files", None)

    @record_call
    def prepare_mcor(
        self,
        *,
        test_acqs: int = TEST_ACQS,
        reference_acqs: int = REFERENCE_ACQS,
        max_shift_um: list[float] = DEFAULT_MAX_SHIFT_UM,
        movie_size: float = TEST_MOVIE_SIZE,
        by_condition: bool = True,
    ) -> Path:
        """
        What every motion correction of the experiment starts from

        **USAGE**
        ```python
        group = db.groups[some_index]
        path = group.prepare_mcor()
        ```

        Writes, for the tests (`test_motion_correction`) and the final
        correction to share:
        - the test acquisitions, spread over the experiment (segments of long
        ones, see `run_motion_correction`);
        - the reference every acquisition is aligned to, in `processed/mcor/`
        of the first experiment (`reference_group_<id>.tif`);
        - `raw/`, in the test folder of the experiment (`mcor_test_folder`):
        the raw video of the test acquisitions, the frames every test video
        shows, with its black and white (`raw/levels.json`);
        - `full/`, beside it: the raw video of every acquisition, a few
        frames each, at half size, with its frame map;
        - `prepare.json`, beside them: the test acquisitions (and segments),
        the reference (path from the main folder, SHA-1), and each video with
        its black and white (and for `full/`, its frame map and size).

        It writes only what is missing, and keeps what is there and matches.
        So a stopped run goes on where it stopped, and an experiment tested
        before keeps its reference and videos. The test acquisitions stay as
        first chosen (in `prepare.json`, or in `raw/levels.json` of earlier
        tests). To choose or build anything again, delete it first. It reads
        the raw TIFFs only. Returns the path of `prepare.json`.

        **PARAMETERS**
        - `test_acqs`: how many test acquisitions (segments, for long ones)
        - `reference_acqs`: how many acquisitions the reference is built from
        (see `run_motion_correction`)
        - `max_shift_um`: the largest shift allowed while building the
        reference
        - `movie_size`: the size of the raw video of the test acquisitions,
        from that of the movies (half by default)
        - `by_condition`: the test acquisitions and the reference from every
        condition alike (see `run_motion_correction`)
        """
        folder = self.mcor_test_folder()
        path = folder / PREPARE_FILE
        known = _json_or_empty(path)

        # The test acquisitions of every test of the experiment, once chosen
        chosen = known or _json_or_empty(folder / RAW_PREVIEW_FOLDER / RAW_LEVELS_FILE)

        if "acq_ids" in chosen:
            acq_ids = [int(i) for i in chosen["acq_ids"]]
            segments = chosen.get("segments")
            logger.info(f"Keeping the test acquisitions {acq_ids}.")
        else:
            every = self._segments()
            cut = [every[i] for i in self._test_segments(test_acqs, by_condition)]
            acq_ids = [int(self.acquisitions.index[position]) for position, _, _ in cut]
            segments = self._segment_rows(cut) if self._partial(cut) else None

        reference = self._reference_path()

        if reference.is_file():
            logger.info(f"Keeping the reference in {reference}")
        else:
            limit = um_to_pixels(self._max_shift_um(max_shift_um), self._um_per_px())
            self._reference_template(reference_acqs, limit, by_condition)

        raw_levels = self._raw_preview(acq_ids, movie_size, segments, from_raw=True)

        # The raw video of every acquisition, with its black and white (from
        # the call that wrote it, for one written before `prepare.json`)
        name = self._output_name("raw", "avi")
        video = folder / FULL_FOLDER / name
        frames = read_frame_map(frame_map_path(video))
        levels = (known.get("full") or {}).get("levels")

        if levels is None:
            earlier = self.latest_output("Group.save_full_previews") or {}
            levels = earlier.get("levels")

        if (
            levels is None
            or not video.is_file()
            or frames is None
            or list(dict.fromkeys(frames["acq_id"].tolist()))
            != [int(i) for i in self.acquisitions.index]
        ):
            self.save_preview_movie(
                grid=["raw"], save_folder=str(video.parent), size=FULL_SIZE, title="raw"
            )
            levels = self.preview_levels
        else:
            logger.info(f"Keeping the raw video of every acquisition, {video}")

        content = {
            "group_id": self.group_id,
            "acq_ids": acq_ids,
            **({} if segments is None else {"segments": segments}),
            "reference": {
                "file": reference.relative_to(self.db.main_folder).as_posix(),
                "sha1": _sha1(reference),
            },
            "raw": {"file": f"{RAW_PREVIEW_FOLDER}/{name}", "levels": raw_levels},
            "full": {
                "file": f"{FULL_FOLDER}/{name}",
                "frame_map": f"{FULL_FOLDER}/{frame_map_path(video).name}",
                "levels": [float(v) for v in levels],
                "size": FULL_SIZE,
            },
        }

        if content != known:
            write_json(path, content)
            self.add_output_file(path)

        self.set_output(
            {
                "file": path.relative_to(self.db.main_folder).as_posix(),
                "acq_ids": acq_ids,
                **({} if segments is None else {"segments": segments}),
            }
        )

        return path

    @record_call
    def test_motion_correction(
        self,
        *,
        test_acqs: int = TEST_ACQS,
        max_shift_um: list[float] = DEFAULT_MAX_SHIFT_UM,
        pw_rigid: bool = False,
        strides_um: list[float] = DEFAULT_STRIDES_UM,
        overlap_um: list[float] = DEFAULT_OVERLAP_UM,
        max_deviation_um: float = DEFAULT_MAX_DEVIATION_UM,
        gsig_filt_um: None | float = None,
        shifts_opencv: bool = False,
        run: None | str = None,
        label: None | str = None,
        movie: bool = True,
        levels: None | Sequence[float] = None,
        movie_size: float = TEST_MOVIE_SIZE,
        side_by_side: bool = False,
        keep_patch_shifts: bool = False,
        whole: bool = False,
        batch_acqs: int = FINAL_BATCH_ACQS,
        resume: bool = True,
        by_condition: bool = True,
    ) -> Path:
        """
        A test motion correction, and the files to judge it by

        **USAGE**
        ```python
        group = db.groups[some_index]
        folder = group.test_motion_correction()                 # rigid
        folder = group.test_motion_correction(                  # piecewise
            pw_rigid=True, strides_um=[192, 192], overlap_um=[96, 96],
            max_deviation_um=6, run="s192_o96_d6",
        )
        ```

        Runs `run_motion_correction` as a test on the test acquisitions of
        the experiment (segments of long ones, a report row each), aligned to
        its reference, both as `prepare_mcor` left them (`prepare.json`, which
        a test needs first). Then writes into
        `cache/mcor-tests/<experiment>_g<group>/` (in the files folder; in a
        folder `run` inside it when given): a summary and a plot of the
        shifts, the settings and the numbers for the whole test, which name
        the reference (one file, in `processed/mcor/` of the experiment; see
        `odyn.mcor_report`), and its video. Returns the folder.

        Every test video shows the frames of the raw video of `prepare_mcor`
        (in `raw/` of the test folder), in its black and white, so the videos
        of the tests compare.

        The corrected movies themselves are caiman's temporary files, so they
        go with them; what is written here is what judging the test needs.

        **PARAMETERS**
        - `test_acqs`: how many acquisitions a whole correction reports on (a
        test runs on those of `prepare_mcor`)
        - `max_shift_um`: max allowed rigid shift
        - `pw_rigid`, `strides_um`, `overlap_um`, `max_deviation_um`:
        piecewise rigid and its patches (see `run_motion_correction`)
        - `gsig_filt_um`, `shifts_opencv`: see `run_motion_correction`
        - `run`: the name of this test among others of the experiment (a
        sweep's), its folder and its label on the videos
        - `label`: the name shown on the videos and the plot instead; a whole
        correction with picked test settings is `<run> (all)`
        - `movie`: write the test video (for a whole correction, the raw one
        too, if not there yet)
        - `levels`: the values shown as black and white in the video; by
        default those of the raw video (its 1st and 99.5th percentiles)
        - `movie_size`: the videos' size from the movies' (half by default,
        a quarter of the file, so the app can copy and play them quickly)
        - `side_by_side`: also write `side_by_side.tif`
        - `keep_patch_shifts`: also save every patch's shift in `shifts.npz`
        (piecewise rigid; hundreds of megabytes at small patches)
        - `whole`: correct every acquisition and save them, as the final
        correction (`run_motion_correction(is_test=False)`), and write the
        report and videos from `test_acqs` acquisitions spread as a test's,
        `batch_acqs` at a time (see `run_motion_correction`); with `resume`,
        a whole correction stopped partway goes on from where it stopped.
        It needs no `prepare_mcor`, and builds the reference unless resuming
        - `by_condition`: the acquisitions of a whole correction and its
        reference from every condition alike (see `run_motion_correction`)
        """
        import caiman as cm

        from .mcor_report import write_report

        acquisitions = self.acquisitions
        segments = rows = None

        # A whole correction reports on acquisitions; a test runs on the
        # segments of `prepare_mcor` (whole acquisitions, and pieces of long
        # ones), and the positions in the report are where they are among
        # those
        if whole:
            positions = self._test_positions(test_acqs, by_condition)
            acq_ids = [int(i) for i in acquisitions.index[positions]]
        else:
            prepared = self._prepared()
            acq_ids = [int(i) for i in prepared["acq_ids"]]
            segments = prepared.get("segments")
            counts = acquisitions["frame_count"]
            rows = segments or [[i, 0, int(counts[i])] for i in acq_ids]
            positions = self._segment_positions(rows)
            levels = levels or prepared["raw"]["levels"]

        folder = self.mcor_test_folder(run)

        self.run_motion_correction(
            use_gui_parameters=False,
            is_test=not whole,
            test_acqs=test_acqs,
            test_segments=rows,
            pw_rigid=pw_rigid,
            max_shift_um=max_shift_um,
            strides_um=strides_um,
            overlap_um=overlap_um,
            max_deviation_um=max_deviation_um,
            gsig_filt_um=gsig_filt_um,
            shifts_opencv=shifts_opencv,
            reuse_reference=not whole,
            report_positions=positions if whole else (),
            batch_acqs=batch_acqs,
            resume=resume,
            by_condition=by_condition,
        )

        settings = {
            "run": run,
            "label": label,
            "whole": whole,
            "pw_rigid": pw_rigid,
            "max_shift_um": list(max_shift_um),
            "max_shifts_px": [int(v) for v in self.mc.max_shifts],
            "shifts_opencv": bool(self.mc.shifts_opencv),
        }

        if gsig_filt_um is not None:
            settings |= {
                "gsig_filt_um": gsig_filt_um,
                "gsig_filt_px": [int(v) for v in self.mc.gSig_filt],
            }

        if pw_rigid:
            settings |= {
                "strides_um": list(strides_um),
                "overlap_um": list(overlap_um),
                "max_deviation_um": max_deviation_um,
                "strides_px": [int(v) for v in self.mc.strides],
                "overlaps_px": [int(v) for v in self.mc.overlaps],
                "max_deviation_px": float(self.mc.max_deviation_rigid),
            }

        if whole:
            # The report's acquisitions, kept from the batches
            parts = self.report_parts
            raw_files, mmap_files = parts["raw"], parts["mmap"]
            shifts = np.concatenate(parts["shifts"])
            patches = (
                (np.concatenate(parts["patch_dy"]), np.concatenate(parts["patch_dx"]))
                if pw_rigid
                else None
            )
            self.test_mmap_paths = [Path(p) for p in mmap_files]

        # Piecewise rigid given a template skips caiman's rigid pass, so it
        # has no `shifts_rig`: each frame's shift is the median of its patches'
        elif pw_rigid:
            raw_files, mmap_files = self.mc.fname, list(self.mc.mmap_file)
            patches = (
                np.asarray(self.mc.y_shifts_els, float),
                np.asarray(self.mc.x_shifts_els, float),
            )
            shifts = np.stack([np.median(p, axis=1) for p in patches], axis=1)
        else:
            raw_files, mmap_files = self.mc.fname, list(self.mc.mmap_file)
            patches = None
            shifts = np.asarray(self.mc.shifts_rig)

        title = label or run or ("rigid (all)" if whole else "test")
        where = ", ".join(str(path) for path in self.experiments["exp_path"])
        saved = getattr(self, "mc_reference_file", None)
        reference = (
            None
            if saved is None or not saved.is_file()
            else {
                "file": saved.relative_to(self.db.main_folder).as_posix(),
                "sha1": _sha1(saved),
            }
        )
        logger.info(f"Writing the test's report to {folder}")
        paths = write_report(
            folder,
            [Path(p) for p in raw_files],
            mmap_files,
            lambda path: np.asarray(cm.load(path)),
            shifts,
            self.mc_reference,
            max_shifts=list(self.mc.max_shifts),
            positions=positions,
            acq_ids=acq_ids,
            settings=settings,
            patch_shifts=patches,
            keep_patch_shifts=keep_patch_shifts,
            side_by_side=side_by_side,
            title=f"{where} — group {self.group_id} — {title}",
            reference_file=reference,
            first_frames=None if segments is None else [row[1] for row in segments],
        )

        if movie:
            levels = levels or self._raw_preview(acq_ids, movie_size, segments)
            paths.append(
                self.save_preview_movie(
                    grid=["test"],
                    raw_of_test=True,
                    save_folder=str(folder),
                    levels=levels,
                    title=title,
                    size=movie_size,
                )
            )
            _add_to_json(folder / "metrics.json", {"movie_levels": list(levels)})

        if whole:
            # The final TIFFs are saved: the report's copies can go (not the
            # final files a resumed run read instead)
            resumed = getattr(self, "resumed_files", set())

            for path in self.test_mmap_paths:
                if path not in resumed:
                    path.unlink(missing_ok=True)

            if movie:
                paths += self.save_full_previews(label=title)

        for path in paths:
            self.add_output_file(path)

        self.set_output(
            {
                "folder": folder.relative_to(self.db.main_folder).as_posix(),
                "acq_ids": acq_ids,
                **({} if segments is None else {"segments": segments}),
            }
        )

        return folder

    def _raw_preview(
        self,
        acq_ids: list[int],
        size: float,
        segments: None | list[list[int]] = None,
        *,
        from_raw: bool = False,
    ) -> list[float]:
        """
        The raw video of the acquisitions of a test (`acq_ids`, the frames
        every test video shows; `segments`, the parts of long ones, as
        `[acq_id, first frame, frames]`) in `raw/` of the experiment test
        folder, written unless there for the same frames, and its black and
        white, which every test video uses. Read from the files of the test
        this object ran, or with `from_raw` from the raw files.
        """
        folder = self.mcor_test_folder() / RAW_PREVIEW_FOLDER
        saved = folder / RAW_LEVELS_FILE

        if saved.is_file():
            known = read_json(saved)

            if (
                known.get("acq_ids") == acq_ids
                and known.get("segments") == segments
                and list(folder.glob("*_raw.*"))
            ):
                return [float(v) for v in known["movie_levels"]]

        for old in folder.glob("*_raw.*"):
            old.unlink()

        counts = self.acquisitions["frame_count"]
        path = self.save_preview_movie(
            grid=["raw"],
            raw_of_test=not from_raw,
            parts=(
                (segments or [[i, 0, int(counts[i])] for i in acq_ids])
                if from_raw
                else None
            ),
            save_folder=str(folder),
            levels=None,  # its own 1st and 99.5th percentiles
            title="raw",
            size=size,
        )
        levels = [float(v) for v in self.preview_levels]
        write_json(
            saved,
            {
                "movie_levels": levels,
                "acq_ids": acq_ids,
                **({} if segments is None else {"segments": segments}),
            },
        )
        self.add_output_file(saved)

        if path.is_file():
            self.add_output_file(path)

        return levels

    def mcor_test_folder(self, run: None | str = None) -> Path:
        """
        Where `test_motion_correction` writes a test (`run`'s, when given):
        `cache/mcor-tests/<experiment>_g<group>[/<run>]` in the files folder.
        """
        folder = mcor_test_folder(self.db, self.group_id, self.acquisitions)

        return folder if run is None else folder / run

    def _um_per_px(self) -> list[float]:
        """The size of a pixel (um), down and across, as caiman takes pixels."""
        experiments = self.experiments

        return [
            experiments["height_um"].min() / experiments["height_px"].min(),
            experiments["width_um"].min() / experiments["width_px"].min(),
        ]

    def _max_shift_um(self, max_shift_um: Sequence[float]) -> list[float]:
        """`max_shift_um`, down and across, held to a quarter of the frame."""
        experiments = self.experiments

        return [
            clamp(max_shift_um[0], 0, experiments["height_um"].min() / 4),
            clamp(max_shift_um[1], 0, experiments["width_um"].min() / 4),
        ]

    def _reference_template(
        self, wanted: int, max_shifts, by_condition: bool = True
    ) -> np.ndarray:
        """
        Build, save and record the image `run_motion_correction` aligns every
        acquisition to (see `odyn.registration`), from `wanted` acquisitions
        of the whole group, test run or not, so tests and the final share it.
        With `by_condition`, `wanted` of each condition, and as many frames
        from each condition. A long acquisition counts as its segments (see
        `_segments`), so for a condition that is one grab, the frames come
        from `wanted` segments over the middle third of it.
        """
        from .registration import reference_by_condition, reference_image, sample_frames

        acquisitions = self.acquisitions
        cut = self._segments()
        conditions = self._conditions(by_condition=by_condition)
        chosen = reference_by_condition(
            [conditions[position] for position, _, _ in cut], wanted
        )
        picks = [cut[i] for where in chosen for i in where]
        positions = [position for position, _, _ in picks]
        paths = [
            self.db.main_folder / p for p in acquisitions["raw_path"].iloc[positions]
        ]
        acq_ids = [int(i) for i in acquisitions.index[positions]]
        whole = self._whole_segments(picks)

        # Each condition takes its share of the frames, whatever the number of
        # acquisitions it has
        share = REFERENCE_FRAMES // len(chosen)
        per_file = [max(1, share // len(where)) for where in chosen for _ in where]

        logger.info(f"Building the reference image from acquisitions {acq_ids}...")
        frames = sample_frames(
            paths,
            per_file=per_file,
            ranges=[
                None if all_of else (first, count)
                for (_, first, count), all_of in zip(picks, whole)
            ],
        )
        template = reference_image(frames, max_shifts)

        path = self._reference_path()

        # Two jobs of the group can build it at once (a full correction and a
        # sweep), and a run reusing it must never read half of one
        with atomic_write(path) as hidden:
            tifffile.imwrite(hidden, template)

        self.add_output_file(path)
        self.update_parameters_used({"reference_acq_ids": acq_ids})

        if self._partial(picks):
            self.update_parameters_used(
                {"reference_segments": self._segment_rows(picks)}
            )

        if len(chosen) > 1:
            self.update_parameters_used(
                {
                    "reference_conditions": [
                        conditions[cut[where[0]][0]] for where in chosen
                    ]
                }
            )

        return template

    def _segments(self) -> list[tuple[int, int, int]]:
        """
        The segments of the group acquisitions in time order (one for each,
        but several for a long one), as `(acquisition position, first frame,
        frames)`; see `odyn.registration.segments`.
        """
        from .registration import segments

        return segments([int(n) for n in self.acquisitions["frame_count"]])

    def _whole_segments(self, chosen: Sequence[tuple[int, int, int]]) -> list[bool]:
        """Whether each of `chosen` (`_segments`) is all of its acquisition."""
        counts = self.acquisitions["frame_count"]

        return [
            first == 0 and frames == int(counts.iloc[position])
            for position, first, frames in chosen
        ]

    def _partial(self, chosen: Sequence[tuple[int, int, int]]) -> bool:
        """Whether some of `chosen` (`_segments`) are part of an acquisition."""
        return not all(self._whole_segments(chosen))

    def _segment_rows(self, chosen: Sequence[tuple[int, int, int]]) -> list[list[int]]:
        """Each of `chosen` (see `_segments`) as `[acq_id, first, frames]`."""
        ids = self.acquisitions.index

        return [
            [int(ids[position]), int(first), int(frames)]
            for position, first, frames in chosen
        ]

    def _segment_positions(self, rows: Sequence[Sequence[int]]) -> list[int]:
        """
        Which of `_segments` each of `rows` is (`[acq_id, first, frames]`).
        """
        every = self._segments()
        where = {int(i): position for position, i in enumerate(self.acquisitions.index)}

        try:
            return [every.index((where[int(a)], int(f), int(n))) for a, f, n in rows]
        except (KeyError, ValueError):
            raise ValueError(
                f"{self!r} has no segments {[list(row) for row in rows]}."
            ) from None

    def _prepared(self) -> dict:
        """
        What `prepare_mcor` wrote (`prepare.json`), which every test reads.
        Raises `FileNotFoundError` when it did not run, or when the reference
        it named is gone.
        """
        path = self.mcor_test_folder() / PREPARE_FILE

        if not path.is_file():
            raise FileNotFoundError(
                f"{self!r} is not prepared for motion correction (no '{path}'). "
                f"Run 'prepare_mcor' first, or 'prepare --group {self.group_id}' on "
                "the cluster."
            )

        prepared = read_json(path)
        reference = self.db.main_folder / prepared["reference"]["file"]

        if not reference.is_file():
            raise FileNotFoundError(
                f"The reference of {self!r} is gone ({reference}). Run "
                "'prepare_mcor' again."
            )

        return prepared

    def _conditions(
        self, acq_ids: None | Sequence[int] = None, *, by_condition: bool = True
    ) -> list[None | str]:
        """
        The condition each acquisition of `acq_ids` was recorded in (its
        `condition` annotation, from the ranges of the session page), in the
        order given, or of every acquisition in time order; `None` where none
        is annotated, and for all without `by_condition`.
        """
        ids = list(self.acquisitions.index if acq_ids is None else acq_ids)

        if not by_condition:
            return [None] * len(ids)

        try:
            annotated = self.db.annotations_for("acquisition")
        except ValueError:  # nothing can be annotated on an acquisition
            return [None] * len(ids)

        if "condition" not in annotated.columns:
            return [None] * len(ids)

        values = annotated["condition"].reindex(ids)

        return [None if pd.isna(value) else str(value) for value in values]

    def _test_positions(self, wanted: int, by_condition: bool = True) -> list[int]:
        """
        The positions of the `wanted` acquisitions a whole correction reports
        on, spread over the experiment (over each condition alike with
        `by_condition`, see `odyn.registration.spread_by_condition`), as
        `_test_segments` picks segments.
        """
        from .registration import spread_by_condition

        return spread_by_condition(self._conditions(by_condition=by_condition), wanted)

    def _test_segments(self, wanted: int, by_condition: bool = True) -> list[int]:
        """
        Which of `_segments` a test runs on, as `_test_positions` picks
        acquisitions (the same ones, when no acquisition is cut).
        """
        from .registration import spread_by_condition

        conditions = self._conditions(by_condition=by_condition)

        return spread_by_condition(
            [conditions[position] for position, _, _ in self._segments()], wanted
        )

    def _segment_files(
        self, chosen: Sequence[tuple[int, int, int]], raw_paths: Sequence[Path]
    ) -> list[Path]:
        """
        The file a test reads for each of `chosen` (see `_segments`), from
        the raw files in `raw_paths`. That is the raw file for a segment that
        is a whole acquisition, and for any other a copy of its frames in the
        caiman temporary folder, named for them (see `segment_file_name`).
        Each raw file is opened once, as finding a frame means reading every
        frame header before it.
        """
        whole = self._whole_segments(chosen)

        if all(whole):
            return list(raw_paths)

        from caiman.paths import get_tempdir

        folder = Path(get_tempdir())
        files = list(raw_paths)
        wanted: dict[Path, list[int]] = {}

        for k, (path, all_of) in enumerate(zip(raw_paths, whole)):
            if not all_of:
                wanted.setdefault(Path(path), []).append(k)

        for path, ks in wanted.items():
            with tifffile.TiffFile(path) as tif:
                found = len(tif.pages)

                for k in ks:
                    position, first, frames = chosen[k]

                    # The frame count is from the header, as set
                    if first + frames > found:
                        expected = int(self.acquisitions["frame_count"].iloc[position])
                        raise ValueError(
                            f"'{path}' has {found} frames, not the {expected} "
                            "its header says (a grab stopped early?)."
                        )

                    files[k] = folder / segment_file_name(path.stem, first, frames)
                    tifffile.imwrite(
                        files[k], tif.asarray(key=range(first, first + frames))
                    )

        logger.info(
            f"Copied {len(chosen) - sum(whole)} segments of long acquisitions to "
            f"{folder}"
        )

        return files

    def _reference_path(self) -> Path:
        """
        Where the group's reference is saved: `processed/mcor/` of its first
        experiment.
        """
        first = self.db.main_folder / str(self.acquisitions["raw_path"].iloc[0])

        return (
            first.parent.parent
            / "processed"
            / "mcor"
            / f"reference_group_{self.group_id}.tif"
        )

    def _mean_image_paths(self) -> tuple[Path, Path]:
        """
        Where `save_mean_images` writes, beside the reference: the average and
        the mean of each acquisition.
        """
        folder = self._reference_path().parent

        return (
            folder / f"mean_group_{self.group_id}.tif",
            folder / f"means_group_{self.group_id}.tif",
        )

    def _cellpose_model(self) -> str:
        """
        The Cellpose model for this group: `segmentation.DEEP_MODEL` if one of
        its experiments is annotated deep (`depth_goal`), else
        `segmentation.MODEL`.
        """
        from . import segmentation

        goals = self.db.annotations_for("experiment")

        if "depth_goal" in goals.columns:
            depth = goals["depth_goal"].reindex(self.experiments.index)

            if (depth == "deep").any():
                return segmentation.DEEP_MODEL

        return segmentation.MODEL

    def _candidates_path(self) -> Path:
        """
        Where `save_cellpose_candidates` writes: `processed/segmentation/` of
        the first experiment.
        """
        processed = self._reference_path().parent.parent

        return processed / "segmentation" / f"cellpose_group_{self.group_id}.h5"

    @record_call
    def add_mcor_files(
        self,
        *,
        source: str = "caiman",
        overwrite: bool = False,
        _change_mcor_group: bool = False,
    ) -> None:
        """
        Add motion corrected files not created by `run_motion_correction`

        **USAGE**
        ```python
            group = db.groups[some_index]
            group.add_mcor_files()
        ```

        **PARAMETERS**
        - `source`: which tool made the files ("caiman" or "patchwarp")
        - `overwrite`: drop the files the group has now and use these instead

        **IMPORTANT WARNING**
        A group's mcor files must all come from the same run, so either:
            - This function does not change `group.mcor_files` at all;
            - Or the whole `group.mcor_files` table is overwritten.

        The first case happens when:
            - `overwrite=False` and `group.mcor_files` is non-empty;
            - or `overwrite=True` but no valid mcor files where found.

        All other cases lead to dropping all `mcor_files` entries for this
        group and the addition of the valid mcor files that where found.

        Each experiment must be on only one "motion correction" group, and
        this function SHOULD ONLY BE CALLED ON THAT GROUP. Calling it from
        another group raises an error, and says which group to use instead.

        **HOW IT WORKS**
        For each raw file `raw/NAME.tif` in the group it expects a
        ```
            caiman     processed/mcor/NAME_mcor.tif
            patchwarp  processed/patchwarp/post_warp/NAME_corrected_warped.tif
        ```

        An mcor file is only added if its frame size and frame count match the
        raw file's. Anything missing or mismatched is reported and left out, so
        a group can end up with files for only some of its acquisitions.
        """

        # NOTE: _change_mcor_group is deliberately not documented above.
        #       See _check_mcor_group for more details.
        try:
            mcor_source = McorSource(source)

        except ValueError:
            raise ValueError(
                f"source must be one of {[s.value for s in McorSource]},"
                f"but instead got {source!r}."
            )

        folder, suffix = MCOR_LAYOUT[mcor_source]

        acquisitions = self.acquisitions
        experiments = self.experiments
        existing = self.mcor_files

        # Nothing is read from disk in this case, which matters over the network
        if len(existing) and not overwrite:
            self.add_flag(McorFlag.ALREADY_HAS_FILES)

            logger.warning(f"{self!r} has mcor files, so nothing was added. {CROSS}")
            logger.warning("Pass overwrite=True to drop old files and add new ones.")
            self.set_output({"source": mcor_source.value, "added": 0})
            return

        rows: list[list] = []
        report: dict[str, list[int]] = {
            "added": [],
            "file_not_found": [],
            "wrong_shape": [],
            "wrong_frame_count": [],
            "unreadable": [],
        }

        for acq_id, acquisition in tqdm(
            acquisitions.iterrows(), desc="Checking files", total=len(acquisitions)
        ):
            raw_path = Path(acquisition["raw_path"])
            mcor_folder = self.db.main_folder / raw_path.parent.parent / folder

            mcor_path = mcor_folder / (raw_path.stem + suffix)
            experiment = experiments.loc[acquisition["exp_id"]]
            expected = (int(experiment["height_px"]), int(experiment["width_px"]))

            try:
                shape, frames = _tiff_shape(mcor_path, int(acquisition["frame_count"]))

            except FileNotFoundError:
                report["file_not_found"].append(acq_id)
                continue

            except Exception as error:
                logger.warning(f"  Could not read '{mcor_path.name}': {error}")
                report["unreadable"].append(acq_id)
                continue

            if shape != expected:
                logger.warning(
                    f"  '{mcor_path.name}' is {shape[0]}x{shape[1]}, "
                    f"expected {expected[0]}x{expected[1]}."
                )
                report["wrong_shape"].append(acq_id)
                continue

            if frames != int(acquisition["frame_count"]):
                logger.warning(
                    f"  '{mcor_path.name}' has {frames} frames, "
                    f"expected {acquisition['frame_count']}."
                )
                report["wrong_frame_count"].append(acq_id)
                continue

            rows.append(
                [
                    acq_id,
                    mcor_path.relative_to(self.db.main_folder).as_posix(),
                    mcor_source.value,
                    self.current_call_id,
                ]
            )
            report["added"].append(acq_id)

        # --- Report and flag before touching the database --- #

        for name, flag in (
            ("file_not_found", McorFlag.FILE_NOT_FOUND),
            ("wrong_shape", McorFlag.WRONG_SHAPE),
            ("wrong_frame_count", McorFlag.WRONG_FRAME_COUNT),
            ("unreadable", McorFlag.UNREADABLE),
        ):
            if report[name]:
                self.add_flag(flag)
                logger.warning(f"{name}: {len(report[name])} acquisitions")

        self.set_output(
            {
                "source": mcor_source.value,
                "replaced": len(existing) if rows else 0,
                **{name: len(ids) for name, ids in report.items()},
                "added_acq_ids": [int(a) for a in report["added"]],
            },
        )

        # Nothing is dropped unless there is something to put in its place
        if not rows:
            logger.info(f"Found no valid files, so nothing was updated. {CROSS}")
            return

        dropped = [int(acq_id) for acq_id in existing.index]

        if dropped:
            self._check_mcor_group(dropped, _change_mcor_group)
            self.add_flag(McorFlag.REPLACED_EXISTING)

        with self.db._locked() as con, con:
            if dropped:
                con.execute(
                    f"DELETE FROM mcor_files WHERE acq_id IN "
                    f"({','.join('?' * len(dropped))});",
                    dropped,
                )

            con.executemany(
                """
                INSERT INTO mcor_files
                    ( acq_id
                    , mcor_path
                    , source
                    , last_updated_by
                    ) VALUES (?, ?, ?, ?);
                """,
                rows,
            )

        if dropped:
            logger.info(f"Dropped {len(dropped)} mcor files from a previous run.")

        logger.info(f"{CHECK} Added {len(rows)} {mcor_source.value} files.")

        # Reset mcor DataFrames
        self._tables.pop("mcor_files", None)
        self.db._tables.pop("mcor_files", None)

    @record_call
    def pick_mcor_candidate(
        self, *, run: str, settings: dict, set_aside: Sequence[str] = ()
    ) -> bool:
        """
        Pick the `settings` of test `run` to motion correct every acquisition
        in the group (`test_motion_correction` arguments, see
        `CANDIDATE_SETTINGS`), and say whether that requires a new whole
        motion correction.

        **USAGE**
        ```python
        group = db.groups[some_index]
        group.pick_mcor_candidate(
            run="s128_o64_d6",
            settings={"pw_rigid": True, "strides_um": [128, 128], ...},
        )
        ```

        `set_aside` are the runs set aside while comparing, first to last: a
        ranking from worst to best, kept with the pick.

        Only records who picked what: the cluster tick submits the motion
        correction job (`cluster.submit_picks`), which overwrites the files
        saved, unless the last full motion correction had the same settings
        (`False` then, and `{"correct": false}` as the call output).
        """
        unknown = sorted(set(settings) - set(CANDIDATE_SETTINGS))

        if unknown:
            raise ValueError(
                f"Unknown settings {', '.join(unknown)}. The known ones are "
                f"{', '.join(CANDIDATE_SETTINGS)}."
            )

        last = self.last_whole_settings()
        correct = last is None or last != candidate_settings(settings)

        if correct:
            logger.info(f"{run} picked: every acquisition is corrected with it next")
        else:
            logger.info(f"{run} picked: the last whole correction already used it")

        self.set_output({"run": run, "correct": correct})

        return correct

    def last_whole_settings(self) -> None | dict:
        """
        The settings (`CANDIDATE_SETTINGS`) of the last whole correction, read
        from its report, or `None` without one.
        """
        path = self.mcor_test_folder() / "metrics.json"

        try:
            settings = read_json(path).get("settings") or {}
        except (OSError, ValueError):
            return None

        return candidate_settings(settings) if settings.get("whole") else None

    @record_call
    def run_again(self, *, runs: Sequence[str]) -> list[str]:
        """
        Ask the cluster to run this group's stopped jobs again: `runs` names
        them, "correction" for its whole correction, and the runs of its
        sweep by their names.

        **USAGE**
        ```python
        group = db.groups[some_index]
        group.run_again(runs=["correction", "s64_o32_d3"])
        ```

        Only records the request: the cluster's next tick submits the jobs
        again, with their own settings (`cluster.submit_reruns`).
        """
        runs = sorted(dict.fromkeys(str(run) for run in runs))

        if not runs:
            raise ValueError("Name the runs to run again.")

        logger.info(f"Asked to run again: {', '.join(runs)}")
        self.set_output({"runs": runs})

        return runs

    @record_call
    def check_raw(self, *, exclude_acq_ids: Sequence[int] = ()) -> list[int]:
        """
        Record that this group's raw acquisitions were checked (the full run
        page of the app), and which are to be left out: the mouse moved, the
        plane drifted, the laser failed. Returns them, sorted.

        **USAGE**
        ```python
        group = db.groups[some_index]
        group.check_raw()                          # every acquisition is fine
        group.check_raw(exclude_acq_ids=[7, 12])
        ```

        The latest call is the one that counts (`raw_exclusions`): approving
        the motion corrected files leaves them out.
        """
        acq_ids = {int(acq_id) for acq_id in self.acquisitions.index}
        excluded = sorted({int(acq_id) for acq_id in exclude_acq_ids})
        missing = [acq_id for acq_id in excluded if acq_id not in acq_ids]

        if missing:
            raise ValueError(f"{missing} are not acquisitions of {self!r}.")

        if excluded:
            logger.info(f"Raw check: {len(excluded)} left out: {excluded}")
        else:
            logger.info("Raw check: every acquisition kept")

        self.set_output({"excluded": excluded, "acquisitions": len(acq_ids)})

        return excluded

    def raw_exclusions(self) -> None | list[int]:
        """The acquisitions the latest `check_raw` left out; `None` before one."""
        calls = self.db.method_calls
        mine = calls[
            (calls["method_name"] == "Group.check_raw")
            & (calls["group_id"] == self.group_id)
            & calls["call_output"].map(lambda output: isinstance(output, dict))
        ]

        if mine.empty:
            return None

        return list(mine.sort_index()["call_output"].iloc[-1].get("excluded", []))

    @record_call
    def approve_mcor_files(self, *, exclude_acq_ids: Sequence[int] = ()) -> None:
        """
        Approve this group's motion corrected files for further processing/analysis

        **USAGE**
        ```python
            group = db.groups[some_index]
            group.approve_mcor_files()
            group.approve_mcor_files(exclude_acq_ids=[7, 12])
        ```

        **PARAMETERS**
        - `exclude_acq_ids`: acquisitions to leave out

        **IMPORTANT**
        - This call overwrites past calls, so ALL `acq_ids` in this group
        that are not in the exclusion list will be marked as approved.
        - Analysis functions reference  `group.approved_mcor_files`, so
        anything left out here is skipped from then on.
        """

        existing = self.mcor_files

        if not len(existing):
            self.add_flag(McorFlag.NOTHING_TO_APPROVE)

            logger.warning(f"{self!r} has no mcor files to approve. {CROSS}")
            self.set_output({"approved": [], "excluded": []})
            return

        acq_ids = [int(acq_id) for acq_id in existing.index]
        excluded = {int(acq_id) for acq_id in exclude_acq_ids}

        # Raises if there are exclusions that are not actually part of this
        # group mcors, since this usually implies a mistake upstream.
        missing = sorted(excluded - set(acq_ids))

        if missing:
            raise ValueError(
                f"{missing} are not acquisitions with mcor files in {self!r}. "
                f"'approved' flag was not changed for any file."
            )

        self._check_mcor_group(acq_ids)

        with self.db._locked() as con, con:
            con.executemany(
                "UPDATE mcor_files SET approved = ? WHERE acq_id = ?;",
                [(acq_id not in excluded, acq_id) for acq_id in acq_ids],
            )

        approved = [acq_id for acq_id in acq_ids if acq_id not in excluded]

        if excluded:
            self.add_flag(McorFlag.SOME_NOT_APPROVED)
            logger.warning(f"Left {len(excluded)} out: {sorted(excluded)}")

        self.set_output({"approved": approved, "excluded": sorted(excluded)})
        logger.info(f"{CHECK} Approved {len(approved)} of {len(acq_ids)} mcor files.")

        # Reset mcor DataFrames
        self._tables.pop("mcor_files", None)
        self.db._tables.pop("mcor_files", None)

    def _check_mcor_group(
        self, acq_ids: list[int], change_mcor_group: bool = False
    ) -> None:
        """
        Stop or warn, depending on what changing these mcor files disturbs.

        Each experiment is motion corrected by exactly one group: its own
        singleton, or the group made for a field of view that got split into
        several experiments. Every other group holding that experiment is for analysis.

        This method stops you from changing records from a group that is
        not the "motion correcting" one (unless you pass `change_mcor_group`).
        That parameter is private in the caller because this should be a rare
        occasion. But, either way, an ownership change is visible via flags.

        Shared by every method that writes `mcor_files`, so it says nothing
        about what the caller is about to change.
        """

        marks = ",".join("?" * len(acq_ids))

        with self.db._locked() as con:
            owners = con.execute(
                f"""
                SELECT DISTINCT mc.group_id
                    FROM mcor_files   AS m
                    JOIN method_calls AS mc ON mc.method_call_id = m.last_updated_by
                    WHERE m.acq_id    IN ({marks});
                """,
                acq_ids,
            ).fetchall()

        would_take_from = [
            row["group_id"] for row in owners if row["group_id"] != self.group_id
        ]

        # Flagged whether or not it is allowed, so "which groups had their mcor
        # files taken over?" stays answerable from method_calls afterwards.
        if would_take_from:
            self.add_flag(McorFlag.OWNED_BY_OTHER_GROUP)

            if not change_mcor_group:
                raise RuntimeError(
                    f"These files were motion corrected by group(s) {would_take_from}, "
                    f"not by {self!r}. Call this from those group(s) instead."
                )

            logger.warning(
                f"Taking these files over from group(s) {would_take_from}. {CROSS}"
            )

        with self.db._locked() as con:
            users = con.execute(
                f"""
                SELECT DISTINCT gl.group_id
                    FROM mcor_files   AS m
                    JOIN acquisitions AS a  ON a.acq_id = m.acq_id
                    JOIN group_experiments  AS gl ON gl.exp_id = a.exp_id
                    WHERE m.acq_id IN ({marks}) AND gl.group_id != ?;
                """,
                [*acq_ids, self.group_id],
            ).fetchall()

        if users:
            self.add_flag(McorFlag.SHARED_WITH_OTHER_GROUPS)
            logger.warning(
                f"Groups {[row['group_id'] for row in users]} also use these "
                "files and will see this change."
            )

    # ----------------------------------------------------------------------- #
    # Data Analysis
    # ----------------------------------------------------------------------- #

    def _mcors(self, only_approved: bool) -> pd.DataFrame:
        """
        The mcor files to use when making a movie.

        `only_approved=False` is for computing before the motion correction has
        been looked at, while the files are still in the network cache.
        """
        return self.approved_mcor_files if only_approved else self.mcor_files

    def _common_frames(
        self, photobleach_window_s: float, only_approved: bool = True
    ) -> tuple[int, int, float]:
        """
        Range of frames that can be compared across the group.

        Returns `(first, last, frame_rate)`, where:
        - `first` and `last` are indices of frames relative to odor onsets;
        - the range `[first, last]` is contained in all acquisitions;
        - the interval above is the largest such interval;
        - `frame_rate` is the mean frame rate across acquisitions.

        Only uses acquisitions with a stimulus onset (`_stimulus_frames`).
        """

        usable = self.acquisitions.loc[self._mcors(only_approved).index]

        if not len(usable):
            raise RuntimeError(
                f"{self!r} has no approved mcor files. Check the previews and "
                "run 'approve_mcor_files()', or pass only_approved=False."
                if only_approved
                else f"{self!r} has no mcor files."
            )

        # An acquisition has no onset until its sync file is processed or its
        # experiment is annotated. We drop those to avoid NaNs in the np.max
        # and np.min below.
        stimulus = self._stimulus_frames(usable.index)
        acquisitions = usable[stimulus["on"].notna().to_numpy()]

        if not len(acquisitions):
            raise RuntimeError(
                "Found no mcor files with a stimulus onset. Process the sync "
                "file in '<experiment>/sync/' first (`db.process_sync`), or "
                "annotate the experiments with `stim_onset_s` when the stimulus "
                "comes at a fixed time."
            )

        elif len(acquisitions) < len(usable):
            no_onset = len(usable) - len(acquisitions)
            logger.warning(f"{no_onset} acquisitions don't have stimulus onsets!")

        experiments = self.experiments.loc[acquisitions["exp_id"]]

        frame_rates = experiments["frame_rate"].to_numpy()
        frame_counts = acquisitions["frame_count"].to_numpy()
        onset_frames = stimulus.loc[acquisitions.index, "on"].to_numpy(float)

        frame_rate = float(frame_rates.mean())
        photobleach_frame = round(photobleach_window_s * frame_rate)

        first = int(np.max(photobleach_frame - onset_frames))
        last = int(np.min(frame_counts - 1 - onset_frames))

        return first, last, frame_rate

    def _stimulus_frames(self, acq_ids: Sequence[int]) -> pd.DataFrame:
        """
        When the stimulus of each acquisition of `acq_ids` comes on and goes
        off, by `acq_id`: `on`, the frame during which it came on, and `off`,
        the first frame after it went off (NaN where nothing says); and
        `source`, the origin of both (`"sync"`, `"annotations"`, or `""`).

        The sync file says, when there is one (`sync_odor_on_frame` and
        `sync_odor_off_frame`, measured on the DAQ, where the frame clock and
        the valve share one recording); otherwise the `STIMULUS_KEYS`
        annotations of the experiment do, for recordings with the stimulus at
        a fixed time and nothing to mark it, at the frame rate of the
        experiment (frame `k` from `k / frame_rate` seconds on).
        """
        acquisitions = self.acquisitions.loc[list(acq_ids)]
        on = acquisitions["sync_odor_on_frame"].to_numpy(float)
        off = acquisitions["sync_odor_off_frame"].to_numpy(float)
        source = np.where(np.isnan(on), "", "sync").astype(object)

        exp_ids = acquisitions["exp_id"].to_numpy()
        timed = self._stimulus_times().reindex(exp_ids)
        rates = self.experiments["frame_rate"].reindex(exp_ids).to_numpy(float)
        onset = timed["stim_onset_s"].to_numpy(float) * rates
        end = onset + timed["stim_duration_s"].to_numpy(float) * rates

        # Only where the sync file says nothing
        use = np.isnan(on) & ~np.isnan(onset)
        on[use] = np.floor(onset[use] + FRAME_EDGE)
        off[use] = np.ceil(end[use] - FRAME_EDGE)
        source[use] = "annotations"

        return pd.DataFrame(
            {"on": on, "off": off, "source": source}, index=acquisitions.index
        )

    def _stimulus_times(self) -> pd.DataFrame:
        """
        The `STIMULUS_KEYS` annotations of each experiment of the group, in
        seconds, by `exp_id` (NaN where unset, and for keys the project does
        not have).
        """
        try:
            annotated = self.db.annotations_for("experiment")
        except ValueError:  # nothing can be annotated on an experiment
            annotated = pd.DataFrame()

        times = annotated.reindex(
            index=self.experiments.index, columns=list(STIMULUS_KEYS)
        )

        return times.apply(pd.to_numeric, errors="coerce").astype(float)

    def _common_movie(
        self,
        acq_id: int,
        photobleach_window_s: float,
        only_approved: bool = True,
    ) -> np.ndarray:
        """
        Loads only the `_common_frames` of an acquisition.

        Every acquisition comes back with same length and aligned on its own odor
        onset, so frame `i` is the same moment in all of them.
        """
        path, start, stop = self._common_pages(
            acq_id, photobleach_window_s, only_approved
        )

        # Reading the window directly keeps the rest of the movie out of RAM.
        with tifffile.TiffFile(path) as tif:
            return tif.asarray(key=slice(start, stop)).astype(np.float32)

    def _common_chunks(
        self,
        acq_id: int,
        photobleach_window_s: float,
        only_approved: bool = True,
        frames: int = TRACE_CHUNK_FRAMES,
    ):
        """
        The frames `_common_movie` gives, in blocks of up to `frames` frames
        (frame x row x column, float32), first to last.
        """
        path, start, stop = self._common_pages(
            acq_id, photobleach_window_s, only_approved
        )

        with tifffile.TiffFile(path) as tif:
            for first in range(start, stop, frames):
                block = tif.asarray(key=slice(first, min(first + frames, stop)))

                # One page comes back as a picture, not a stack of one
                yield block.reshape(-1, *block.shape[-2:]).astype(np.float32)

    def _common_pages(
        self, acq_id: int, photobleach_window_s: float, only_approved: bool
    ) -> tuple[Path, int, int]:
        """
        Where the `_common_frames` of an acquisition are: its mcor file, and
        the first page and the one after the last.
        """
        usable = self._mcors(only_approved)

        # Check here because .loc would only say "KeyError: <acq_id>"
        if acq_id not in usable.index:
            added = "approved " if only_approved else ""
            raise KeyError(f"Acquisition {acq_id} has no {added}mcor file in {self!r}.")

        first, last, frame_rate = self._common_frames(
            photobleach_window_s, only_approved
        )

        onset_frame = self._stimulus_frames([acq_id]).loc[acq_id, "on"]

        if pd.isna(onset_frame):
            raise RuntimeError(
                f"Acquisition {acq_id} has no stimulus onset, so it cannot be "
                f"aligned. Process the sync file in '<experiment>/sync/' first, "
                f"or annotate its experiment with `stim_onset_s`."
            )

        onset_frame = int(onset_frame)
        path = self.db.main_folder / cast(str, usable.loc[acq_id, "mcor_path"])

        return path, onset_frame + first, onset_frame + last + 1

    def _wheel_speeds(
        self, acq_ids: list[int], onsets: np.ndarray, first: int, last: int
    ) -> np.ndarray:
        """
        The wheel speed (cm/s) during the frames of each acquisition that
        `save_roi_traces` keeps (`first` to `last` from its stimulus onset,
        the frame in `onsets`), from the sync file of its experiment:
        acquisition x frame, NaN where that file or its encoder is missing.
        """
        speeds = np.full((len(acq_ids), last - first + 1), np.nan, np.float32)
        row = {acq_id: index for index, acq_id in enumerate(acq_ids)}
        onset = {acq_id: int(frame) for acq_id, frame in zip(acq_ids, onsets)}
        blocks = self.acquisitions.loc[acq_ids]

        for stream_id, bursts in blocks.groupby("stream_id"):
            stream = self.streams.loc[int(stream_id)]
            path = self.db.main_folder / str(stream["file_path"])
            frames = [
                (
                    int(burst.sync_start_sample),
                    int(burst.sync_frame_count),
                    float(burst.sync_frame_period_s),
                    onset[burst.Index] + first,
                    onset[burst.Index] + last + 1,
                )
                for burst in bursts.itertuples()
            ]

            try:
                means = frame_means(path, ENCODER_CHANNEL, WHEEL_SPEED, frames)

            except (OSError, KeyError, ValueError) as error:
                logger.warning(f"No wheel speed from '{path.name}': {error}")
                continue

            for acq_id, mean in zip(bursts.index, means):
                speeds[row[acq_id]] = mean

        return speeds

    def z_score_acquisition(
        self,
        *,
        acq_id: int,
        photobleach_window_s: float = 1.0,
        only_approved: bool = True,
    ) -> np.ndarray:
        """
        Z-score one acquisition against its own pre-odor baseline

        **USAGE**
        ```python
            group = db.groups[some_index]
            z = group.z_score_acquisition(acq_id=some_acq_id)
        ```

        Each pixel is compared to how much it varied before the odor
        presentation and after the photobleaching window.

        **ALERTS**

        Outputs of this function use a common set of frames relative
        to odor onset, so results can be averaged across the group.

        Frames are not smoothed over time, differently from the MATLAB script.
        (Averaging leaves far fewer frames to measure the noise from.)
        """
        # Redoes the computation for every acquisition, but that is fast.
        first, _, _ = self._common_frames(photobleach_window_s, only_approved)

        movie = self._common_movie(acq_id, photobleach_window_s, only_approved)

        # The odor starts at index -first, so everything before it is baseline
        baseline = movie[:-first]
        spread = baseline.std(axis=0, ddof=1)

        z_score = (movie - baseline.mean(axis=0)) / np.where(spread > 0, spread, 1)

        return np.nan_to_num(z_score, nan=0.0, posinf=0.0, neginf=0.0)

    @record_call
    def save_roi_traces(
        self,
        *,
        photobleach_window_s: float = 1.0,
        only_approved: bool = True,
    ) -> Path:
        """
        Save the average brightness of every ROI, and of the neuropil around
        it (per acquisition/frame)

        **USAGE**
        ```python
            group = db.groups[some_index]
            group.import_mask(mask_path="projects/PA_K99/outputs/masks.h5")
            path = group.save_roi_traces()
        ```

        **PARAMETERS**
        - `photobleach_window_s`: seconds dropped from the start
        - `only_approved`: use only approved motion corrections

        Saves one HDF5 file per call, in the project's `outputs` folder, with:
        - the signal `F` with shape acquisition x frame x ROI;
        - `Fneu`, the same for the neuropil around each ROI (see
        `neuropil_masks`), which nothing subtracts yet;
        - `times` with the frames time in seconds relative to the stimulus
        onset (see `_stimulus_frames`);
        - `acq_ids` and `roi_labels`, saying what the other two axes are;
        - `odor_ids` and `odors`, the odor of each acquisition (its id and
        name; -1 and empty for none);
        - `wheel`, the wheel speed during each frame (cm/s), acquisition x
        frame, from the sync file of the experiment (NaN without one);
        - `odor_off`, when each stimulus stopped, in seconds from its onset
        (NaN when nothing says);
        - `program_ids` and `programs/` (the id, name, and start of each), the
        olfactometer program of each acquisition (-1 for none);
        - `conditions`, the condition each acquisition was recorded in (its
        `condition` annotation; empty for none);
        - `rois/`, the table of the ROIs from the mask file when it has one
        (curated sets do), with `neuropil_pixels`;
        - the attribute `version`, `TRACES_VERSION`.

        Returns the path of the file; `roi_traces()` reads the last one.
        `docs/roi-traces.md` says what it holds, and how to read it from other
        code.

        **TIPS**

        `F[:, times < 0, :]` picks the baseline frames to compare against.

        `acq_ids` is in the order the acquisitions were recorded, so
        ```
        F.reshape(-1, len(roi_labels))
        ```
        is the whole session in order, one row per frame and one column per ROI.
        """
        from .segmentation import read_rois, write_table

        folder = self.db.outputs_folder
        folder.mkdir(parents=True, exist_ok=True)

        if only_approved:
            # Read for its call id only: which approval the traces come from
            self.latest_output("Group.approve_mcor_files")

        labels_image, mask = self.mask_labels()
        labels = np.asarray(mask["labels"], dtype=np.intp)
        cells, rois = read_rois(self.db.main_folder / cast(str, mask["mask_path"]))

        # The pixels of each ROI, and of the neuropil around it, sized in um
        # so fields of any resolution get alike
        experiment = self.experiments.iloc[0]
        um_per_px = (
            float(experiment["height_um"]) / int(experiment["height_px"]),
            float(experiment["width_um"]) / int(experiment["width_px"]),
        )
        neuropil = {
            "gap_um": NEUROPIL_GAP_UM,
            "area_um2": NEUROPIL_AREA_UM2,
            "um_per_px": list(um_per_px),
        }
        flat = labels_image.ravel()
        order = np.argsort(flat, kind="stable")
        starts = np.searchsorted(flat[order], labels, "left")
        stops = np.searchsorted(flat[order], labels, "right")
        roi_pixels = [order[a:b] for a, b in zip(starts, stops)]
        neuropils = neuropil_masks(
            labels_image,
            labels,
            cells,
            gap=NEUROPIL_GAP_UM,
            area=NEUROPIL_AREA_UM2,
            sampling=um_per_px,
        )
        without = [int(label) for label, n in zip(labels, neuropils) if not len(n)]

        if without:
            logger.warning(
                f"ROIs {without} have no neuropil (no pixel free of cells around "
                "them): their Fneu is NaN."
            )

        roi_weights = _averaging(roi_pixels, flat.size)
        neuropil_weights = _averaging(neuropils, flat.size)

        first, last, frame_rate = self._common_frames(
            photobleach_window_s, only_approved
        )

        # Sorted so the first axis is the session in the order it was recorded.
        usable = self.acquisitions.loc[self._mcors(only_approved).index]
        usable = usable.sort_values("acq_start")

        # We need stimulus onsets to align frames so we leave out acquisitions
        # that don't have those (same as '_common_frames').
        stimulus = self._stimulus_frames(usable.index)
        timed = stimulus["on"].notna().to_numpy()
        chosen = list(usable.index[timed])
        no_starts = list(usable.index[~timed])

        if no_starts:
            logger.warning(
                f"Acquisitions {no_starts} have no stimulus onsets (from a sync "
                f"file, or the `stim_onset_s` annotation of their experiment). "
                f"Leaving them out because they can't be aligned."
            )

        shape = (len(chosen), last - first + 1, len(labels))
        traces = np.empty(shape, np.float32)
        around = np.empty(shape, np.float32)

        logger.info(
            f"Shape: {len(chosen)} acquisitions "
            f"x {traces.shape[1]} frames "
            f"x {len(labels)} ROIs."
        )

        times = (np.arange(first, last + 1) / frame_rate).astype(float)
        logger.info(
            f"Time span (relative to stimulus onset): "
            f"{times[0]:.2f} s --> {times[-1]:.2f} s"
        )

        for index, acq_id in enumerate(tqdm(chosen, desc="Reading acquisitions")):
            done = 0

            for block in self._common_chunks(
                int(acq_id), photobleach_window_s, only_approved
            ):
                pixels = block.reshape(len(block), -1).T  # pixel x frame
                frames = slice(done, done + len(block))
                traces[index, frames, :] = (roi_weights @ pixels).T
                around[index, frames, :] = (neuropil_weights @ pixels).T
                done += len(block)

        around[:, :, np.array([not len(pixels) for pixels in neuropils])] = np.nan

        # From the sync file of each experiment, on the same frames
        onsets = stimulus.loc[chosen, "on"].to_numpy(float)
        offsets = stimulus.loc[chosen, "off"].to_numpy(float)
        odor_off = (offsets - onsets) / frame_rate
        wheel = self._wheel_speeds(chosen, onsets, first, last)
        sources = stimulus.loc[chosen, "source"].value_counts()

        trials = self.acquisition_trials.reindex(chosen)
        odor_ids = trials["odor_id"]
        names = self.db.odors["odor_name"]
        odors = [
            "" if pd.isna(odor) else str(names.get(int(odor), "")) for odor in odor_ids
        ]
        programs = self.programs.sort_values("program_start")
        program_table = pd.DataFrame(
            {
                "program_id": programs.index.to_numpy(np.int64),
                "program_name": programs["program_name"].astype(str).to_numpy(object),
                "program_start": programs["program_start"].astype(str).to_numpy(object),
            }
        )
        table = pd.DataFrame({"label": labels.astype(np.int64)})

        if rois is not None and "label" in rois.columns:
            table = table.merge(rois, on="label", how="left")

        table["neuropil_pixels"] = [len(pixels) for pixels in neuropils]
        path = folder / self._output_name("roi_traces", "h5", self.current_call_id)

        with atomic_write(path) as hidden:
            with h5py.File(hidden, "w") as handle:
                handle.create_dataset("F", data=traces)
                handle.create_dataset("Fneu", data=around)
                handle.create_dataset("times", data=times)
                handle.create_dataset(
                    "acq_ids", data=np.asarray(chosen, dtype=np.int64)
                )
                handle.create_dataset("roi_labels", data=labels.astype(np.int64))
                handle.create_dataset(
                    "odor_ids", data=odor_ids.fillna(-1).to_numpy(dtype=np.int64)
                )
                handle.create_dataset(
                    "odors",
                    data=np.asarray(odors, dtype=object),
                    dtype=h5py.string_dtype(),
                )
                handle.create_dataset("wheel", data=wheel)
                handle.create_dataset("odor_off", data=odor_off)
                handle.create_dataset(
                    "program_ids",
                    data=trials["program_id"].fillna(-1).to_numpy(dtype=np.int64),
                )
                write_table(handle.create_group("programs"), program_table)
                handle.create_dataset(
                    "conditions",
                    data=np.asarray(
                        [c or "" for c in self._conditions(chosen)], dtype=object
                    ),
                    dtype=h5py.string_dtype(),
                )
                write_table(handle.create_group("rois"), table)

                handle.attrs["version"] = TRACES_VERSION
                handle.attrs["group_id"] = self.group_id
                handle.attrs["frame_rate"] = frame_rate
                handle.attrs["photobleach_s"] = photobleach_window_s
                handle.attrs["method_call_id"] = self.current_call_id
                handle.attrs["mask_path"] = mask["mask_path"]
                handle.attrs["neuropil"] = json.dumps(neuropil)

        self.add_output_file(path)
        self.update_parameters_used(
            {
                "frame_rate": frame_rate,
                "acquisitions": len(chosen),
                "onsets": {str(k): int(n) for k, n in sources.items()},
                "neuropil": neuropil,
            }
        )

        logger.info(f"Saved '{path}'.")

        return path

    def roi_traces(self) -> RoiTraces:
        """
        Read back the last ROI traces saved for this group

        **USAGE**
        ```python
            group = db.groups[some_index]
            traces = group.roi_traces()

            hits = traces.acquisitions["outcome"] == "hit"
            traces.F[hits]                          # only those acquisitions
        ```

        `traces.F` has shape acquisition x frame x ROI, `traces.times` says
        when each frame happened relative to the odor onset, and
        `traces.acquisitions` says what each acquisition was: its odor (and
        its name, `odor`), program, condition, and outcome, read from the
        database rather than from the file (`RoiTraces.read`), so a later
        correction shows up here, and so are the programs,
        `traces.programs`. `traces.Fneu` is the neuropil around each ROI, and
        `traces.rois` the table of the ROIs (see `RoiTraces`).

        **ALERT**: run `save_roi_traces()` first. Acquisitions the database
        cannot describe are kept, with their odor and outcome left empty.
        """
        calls = self.latest_calls("Group.save_roi_traces")

        if calls.empty:
            raise RuntimeError(
                f"{self!r} has no ROI traces. Run 'save_roi_traces()' first."
            )

        files = self.outputs[self.outputs["method_call_id"].isin(calls.index)]

        if files.empty:
            raise RuntimeError(
                f"{self!r} recorded a 'save_roi_traces' call but no file. The "
                "call may have failed; check its log (`db.call_log(id)`) and run it "
                "again."
            )

        # latest_calls comes back newest first, so the newest call that still
        # has a file on record wins
        newest = files["method_call_id"].max()
        path = (
            self.db.main_folder
            / files.set_index("method_call_id").loc[newest, "file_path"]
        )
        traces = RoiTraces.read(path)

        if traces.group_id != self.group_id:
            raise ValueError(
                f"'{path.name}' was saved for group {traces.group_id}, not "
                f"{self.group_id}."
            )

        programs = self.programs.sort_values("program_start")

        return replace(
            traces,
            acquisitions=self._describe(traces.acq_ids),
            programs=programs[["program_name", "program_start"]],
        )

    @record_call
    def check_traces(self, *, traces_path: None | str = None) -> str:
        """
        Record that the traces of the ROIs of this group were looked at (the
        trace page of the curation window) and found sound: the last step of
        its segmentation. Returns the file checked, the newest saved
        (`save_roi_traces`), relative to the main folder; `traces_path`, if
        given, must be it.

        **USAGE**
        ```python
        group = db.groups[some_index]
        group.check_traces()
        ```

        Traces saved again need checking again (the QC page says so).
        """
        calls = self.latest_calls("Group.save_roi_traces")
        files = self.outputs
        files = files[
            files["method_call_id"].isin(calls.index) & ~files["removed"].astype(bool)
        ]

        if files.empty:
            raise ValueError("no ROI traces saved")

        newest = files.sort_values("method_call_id").iloc[-1]
        path = str(newest["file_path"])

        # Checked on the page, then newer ones saved before this is recorded
        if traces_path is not None and Path(traces_path).as_posix() != path:
            raise ValueError("newer traces saved since")

        self.note_consumed(int(newest["method_call_id"]))
        logger.info(f"Traces checked: {path}")
        self.set_output({"traces": path})

        return path

    def _describe(self, acq_ids: np.ndarray) -> pd.DataFrame:
        """
        Odor (its id and, in `odor`, its name), program, condition, and
        outcome of each acquisition, in the order given.

        Rows the database cannot describe are kept and left empty, so the
        frame stays lined up with the first axis of `F`.
        """
        removed = [int(a) for a in acq_ids if a not in self.acquisitions.index]

        if removed:
            raise ValueError(
                f"Acquisitions {removed} are in the traces file but not "
                "in the database. They might have been removed after ROI "
                "traces were saved."
            )

        described = self.acquisition_trials.reindex(acq_ids)
        missing = [int(a) for a in acq_ids[described["trial_id"].isna()]]

        if missing:
            logger.warning(
                f"Acquisitions {missing} have no trial, so their odor, "
                "program and outcome are empty."
            )

        names = self.db.odors["odor_name"]
        described.insert(
            described.columns.get_loc("odor_id") + 1,
            "odor",
            [
                None if pd.isna(odor) else names.get(int(odor))
                for odor in described["odor_id"]
            ],
        )
        described["condition"] = self._conditions(acq_ids)

        return described

    def z_score_average_movies(
        self, *, photobleach_window_s: float = 1.0, only_approved: bool = True
    ) -> dict[tuple[int, int, str], np.ndarray]:
        """
        Normalized average z-scores over the acquisitions of each
        program, odor and outcome

        **USAGE**
        ```python
            group = db.groups[some_index]
            z_score_movies = group.z_score_average_movies()
            z_score_movies[(program_id, odor_id, outcome)]
        ```

        Every acquisition is z-scored against its own baseline, and then we
        compute the normalized average across acquisitions (`average * sqrt(n)`).
        We use this normalization so that conditions with different number of
        acquisitions have similar noise levels (~1). Pass `only_approved=False`
        to include mcor files that have not been approved yet.

        ALERT: results holds one movie per condition, so it can be too RAM
        intensive for large groups.
        """

        trials = self.trials[
            self.trials["acq_id"].isin(self._mcors(only_approved).index)
        ]
        conditions: dict[tuple[int, int, str], np.ndarray] = {}

        for key, rows in trials.groupby(["program_id", "odor_id", "outcome"]):
            # groupby keys come back as a tuple of Hashable
            condition = cast(tuple[int, int, str], key)
            acq_ids = rows["acq_id"].astype(int).unique()
            total = None

            for acq_id in tqdm(acq_ids, desc=f"{condition}"):
                z_score = self.z_score_acquisition(
                    acq_id=acq_id,
                    photobleach_window_s=photobleach_window_s,
                    only_approved=only_approved,
                )
                total = z_score if total is None else total + z_score

            # Sum over sqrt(n), not mean, to keep one noise scale for them all
            conditions[condition] = total / np.sqrt(len(acq_ids))

        return conditions

    @record_call
    def save_z_score_movies(
        self,
        *,
        photobleach_window_s: float = 1.0,
        smoothing_s: float = 0.2,
        only_approved: bool = True,
        save_folder: str = r"./movies",
        display_range: float = 5.0,
        codec: str = "mp4v",
        extension: str = "mp4",
    ) -> list[Path]:
        """
        Save one z-score movie per program, odor and outcome

        **USAGE**
        ```python
            group = db.groups[some_index]
            group.save_z_score_movies()
        ```

        **PARAMETERS**
        - `photobleach_window_s`: how much to drop from the start of each movie
        - `smoothing_s`: average this many seconds together, `0` for none
        - `only_approved`: `False` for all mcor files, `True` for approved ones.
        - `save_folder`: where to write it. A path starting with `"."` is taken
          from the project's folder, or from the main folder when the database
          has no project, so one project's movies never land in another's. Any
          other path is used as given. (r is to use \\ in the path)
        - `display_range`: z-scores shown, from `-display_range` to `+display_range`
        - `codec`, `extension`: how to encode (see ALERT below)

        The movie plays at the rate it was recorded at, so what you see takes as
        long as the recording did. Red marks the odor presentation.

        This function is similar to `z_score_average_movies`, but only one movie
        is held at a time, so it works on groups too large to keep in RAM.

        Averaging in time (`smoothing_s`) is to reduce white noise that varies
        in a smaller time scale than the signal responses. Try to use the
        smallest acceptable value. We use this instead of spatial averaging
        to preserve structures that are few pixels wide (e.g. neurites). Output
        is rescaled afterwards so the noise level stays around 1 and
        `display_range` keeps its meaning.

        ALERT: the range is fixed on purpose to make movies comparable. It is
        also symmetric so that saturation matches absolute value approximately.

        ALERT: H.264 cannot be written by most OpenCV builds, so the default is
        MPEG-4 part 2 ('mp4v'). Use `codec="MJPG", extension="avi"` to match
        `save_preview_movie`. VLC opens either one on any platform.
        """
        folder = (
            (self.db.files_folder / save_folder).resolve()
            if save_folder[0] == "."
            else Path(save_folder).resolve()
        )
        folder.mkdir(parents=True, exist_ok=True)

        first_frame, _, frame_rate = self._common_frames(
            photobleach_window_s, only_approved
        )

        # Add a flag for the user that the video was made before approval
        provisional = "" if only_approved else "_provisional"

        # Odd sized window, so it has a middle frame and the odor keeps its place
        window = max(1, round(smoothing_s * frame_rate))
        window += 1 - window % 2
        onset = -first_frame - window // 2

        self.update_parameters_used(
            {"frame_rate": frame_rate, "smoothing_frames": window}
        )

        # outputs stores paths relative to main_folder so the database still
        # works from another machine, so anywhere else cannot be recorded.
        recordable = folder.is_relative_to(self.db.main_folder)

        if not recordable:
            logger.warning(
                f"'{folder}' is outside the main folder, so the movies are "
                "saved but not recorded in the database."
            )

        trials = self.trials[
            self.trials["acq_id"].isin(self._mcors(only_approved).index)
        ]
        saved = []
        written: list[Object] = []

        for key, rows in trials.groupby(["program_id", "odor_id", "outcome"]):
            # groupby keys come back as a tuple of Hashable
            program_id, odor_id, outcome = cast(tuple[int, int, str], key)

            acq_ids = rows["acq_id"].astype(int).unique()
            description = (
                f"Program ID: {program_id}, "
                f"Odor ID: {odor_id}, "
                f"Outcome: {outcome}"
            )

            total = None
            for acq_id in tqdm(acq_ids, desc=description):
                z_score = self.z_score_acquisition(
                    acq_id=acq_id,
                    photobleach_window_s=photobleach_window_s,
                    only_approved=only_approved,
                )
                total = z_score if total is None else total + z_score

            # Sum over sqrt(n), not mean, to keep one noise scale for them all
            total /= np.sqrt(len(acq_ids))

            if window > 1:
                total = _moving_mean(total, window)

                # Averaging shrank the noise; put it back on the scale
                # display_range is written in, measured rather than assumed so
                # it holds however correlated the frames turn out to be.
                total /= total[:onset].std()

            path = folder / self._output_name(
                f"z_score_program_{program_id}_odor_{odor_id}"
                f"_outcome_{outcome.replace(' ', '_')}{provisional}",
                extension,
            )

            odor_s = (
                rows["trial_odor_end"] - rows["trial_odor_start"]
            ).dt.total_seconds()
            _save_movie(
                path,
                total,
                odor_frames=range(onset, onset + round(odor_s.min() * frame_rate)),
                display_range=display_range,
                codec=codec,
                frame_rate=frame_rate,
            )

            saved.append(path)

            if recordable:
                self.add_output_file(path)

            # int() because these come from pandas as numpy scalars, which
            # json.dumps does not accept (so @record_call would fail).
            written.append(
                {
                    "program_id": int(program_id),
                    "odor_id": int(odor_id),
                    "outcome": str(outcome),
                    "acquisitions": len(acq_ids),
                    "file": path.name,
                }
            )

            # Let this one go before the next average is built
            del total, z_score

        self.set_output({"movies": written})

        return saved


def _moving_mean(movie: np.ndarray, window: int) -> np.ndarray:
    """
    Centred moving mean along time, keeping only frames with a whole window.

    Returns `len(movie) - window + 1` frames, so frame `i` of the result is
    centred on frame `i + window // 2` of the input.
    """
    sums = np.cumsum(np.insert(movie, 0, 0.0, axis=0), axis=0)

    return (sums[window:] - sums[:-window]) / window


def _save_movie(
    path: Path,
    time_series: np.ndarray,
    *,
    odor_frames: range,
    frame_rate: float,
    display_range: float = 5.0,
    codec: str = "mp4v",
) -> None:
    """
    Render a time-series into a movie (for visualization purposes only).

    Odor presentation frames are marked with a red dot in the corner. Colormap
    is fixed such that blue is negative, white is zero, and red is positive.
    Use a fixed `display_range` to make movies comparable.
    """

    # Kept deliberately separate from `save_preview_movie` because that one reads files
    # and compares processing steps and this just saves a preprocessed time-series.
    # Costs some repetition but avoid interdependencies between processing paths.

    # An 8-bit lookup table beats mapping colours frame by frame.
    # coolwarm is the same colormap as the MATLAB scripts used.
    colors = colormaps["coolwarm"](np.linspace(0, 1, 256))
    lut = (colors[:, 2::-1] * 255).astype(np.uint8)  # RGBA -> BGR

    frames, height, width = time_series.shape
    radius = max(4, height // 60)

    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*codec), frame_rate, (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not write '{path}' with codec {codec!r}.")

    try:
        for frame in range(frames):
            # Frame rescaled to be between 0-255
            scaled = (time_series[frame] + display_range) * (255 / (2 * display_range))
            scaled = np.clip(scaled, 0, 255).astype(np.uint8)

            picture = lut[scaled]

            if frame in odor_frames:
                cv2.circle(picture, (2 * radius, 2 * radius), radius, (0, 0, 255), -1)

            writer.write(picture)

    finally:
        writer.release()

    logger.info(f"Wrote {path}")


def frame_map_path(video: Path) -> Path:
    """Where the frame map of `video` is: `x_test.avi` -> `x_test.frames.csv`."""
    return video.with_suffix(".frames.csv")


def write_frame_map(
    path: Path, frame_acq: Sequence[int], frame_in_acq: Sequence[int]
) -> None:
    """
    Which acquisition (`acq_id`) and which frame of it (`frame_in_acq`) each
    frame of a video is, as a CSV (`frame`, `acq_id`, `frame_in_acq`).
    Written with the video, so the two never drift apart.
    """
    pd.DataFrame(
        {
            "frame": np.arange(len(frame_acq)),
            "acq_id": np.asarray(frame_acq, int),
            "frame_in_acq": np.asarray(frame_in_acq, int),
        }
    ).to_csv(path, index=False)


def read_frame_map(path: Path) -> None | pd.DataFrame:
    """The frame map written by `write_frame_map`, or `None` without one."""
    try:
        return pd.read_csv(path)
    except (OSError, ValueError):
        return None


def _frames_to_keep(path: Path, downsample_ratio: float) -> tuple[np.ndarray, int]:
    """
    Which frames of `path` to read to downsample it by `downsample_ratio`
    (see `_spread_frames`), and how many frames it has.
    """
    from caiman.base.movies import get_file_size

    _, frames = get_file_size(path)
    frames = int(cast(int, frames))

    return _spread_frames(frames, downsample_ratio), frames


def _spread_frames(frames: int, downsample_ratio: float) -> np.ndarray:
    """
    Which of `frames` frames to keep to downsample them by
    `downsample_ratio`, evenly spread.

    Matches how many frames caiman's `resize` would leave, so that skipping and
    averaging produce movies of the same length. It keeps `int(ratio * frames)`
    of them (truncated, and never fewer than one).

    NOTE: this must be an array. `caiman.load` reads a *list* of subindices as
    one index per dimension, so a list would be taken as [time, y, x].
    """
    keep = max(1, min(frames, int(downsample_ratio * frames)))

    return np.linspace(0, frames - 1, keep).round().astype(int)


def _draw_label(
    picture: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float,
    thickness: int = TEXT_CORE_THICKNESS,
    offset: int = TEXT_OUTLINE_OFFSET,
) -> None:
    """
    White text with a black outline, so it reads over anything.
    """
    x, y = origin

    # The outline is the same text drawn at every offset around the middle,
    # rather than one thicker pass underneath. This is done, because glyphs
    # land on different positions depending on the thickness, so two passes
    # can drift apart significantly.

    # This is surprinsingly faster than drawing a box behind the text.

    for dy in range(-offset, offset + 1):
        for dx in range(-offset, offset + 1):
            if dy != 0 or dx != 0:
                cv2.putText(
                    picture,
                    text,
                    (x + dx, y + dy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    0,
                    thickness,
                    cv2.LINE_AA,
                )

    # White part last so it lays on top
    cv2.putText(
        picture,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        255,
        thickness,
        cv2.LINE_AA,
    )


def _nice_length(target_px: int, um_per_px: float, panel_px: int) -> int:
    """
    A round number of um near `target_px`, but capped at a share of the panel.
    """
    ladder = (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000)
    fits = [rung for rung in ladder if rung / um_per_px <= 0.3 * panel_px]

    return min(fits or ladder[:1], key=lambda rung: abs(rung / um_per_px - target_px))


def _draw_scale_bar(
    picture: np.ndarray,
    left: int,
    right: int,
    um_per_px: float,
    scale: float,
    thickness: int = TEXT_CORE_THICKNESS,
    offset: int = TEXT_OUTLINE_OFFSET,
) -> None:
    """
    A labelled scale bar in the bottom right of `left` to `right`.

    Some recordings are anisotropic, so we show only the horizontal scale
    for simplicity. Bar and label are flush right.
    """
    # Arbitrary but reasonable parameters
    pad = round(4 * scale) + 2
    margin = round(8 * scale) + 4
    bar_height = max(2, round(4 * scale))

    # We try to make scale bar width close to text size. Since this is not
    # known yet, we use a typical text size as an approximation.
    (target_width, _), _ = cv2.getTextSize(
        "100 um", cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    microns = _nice_length(target_width, um_per_px, right - left)
    bar_width = round(microns / um_per_px)

    # 'um' rather than 'µm': Hershey fonts are ASCII-only before OpenCV 5.
    text = f"{microns:g} um"
    (text_width, _), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )

    end = right - margin
    bar_top = picture.shape[0] - margin - bar_height
    text_baseline = bar_top - pad

    # The bar gets the same outline as the text
    picture[
        bar_top - offset : bar_top + bar_height + offset,
        end - bar_width - offset : end + offset,
    ] = 0

    picture[bar_top : bar_top + bar_height, end - bar_width : end] = 255

    _draw_label(
        picture, text, (end - text_width, text_baseline), scale, thickness, offset
    )


def candidate_settings(settings: dict) -> dict:
    """
    The test settings a whole correction uses (`CANDIDATE_SETTINGS`), from
    the test `metrics.json` settings, as `test_motion_correction` takes them.
    A rigid test has no patch settings, so none are kept.
    """
    picked = {
        key: settings[key]
        for key in CANDIDATE_SETTINGS
        if settings.get(key) is not None
    }
    picked["pw_rigid"] = bool(picked.get("pw_rigid", False))
    picked["shifts_opencv"] = bool(picked.get("shifts_opencv", False))

    if not picked["pw_rigid"]:
        for key in ("strides_um", "overlap_um", "max_deviation_um"):
            picked.pop(key, None)

    return picked


def as_raw(movie: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, int]:
    """
    A corrected `movie` (frames, height, width) as its `raw` one is stored:
    each frame clipped to its raw frame's minimum and maximum (caiman's FFT
    shifts ring past them, near bright spots; NoRMCorre clips the same way),
    rounded, as int16. Returns it and how many values were clipped.
    """
    if movie.shape != raw.shape:
        raise ValueError(
            f"The corrected movie is {movie.shape}, its raw one {raw.shape}."
        )

    info = np.iinfo(np.int16)
    out = np.empty(movie.shape, np.int16)
    clipped = 0

    for i, (frame, source) in enumerate(zip(movie, raw)):
        low = max(float(source.min()), info.min)
        high = min(float(source.max()), info.max)
        frame = np.asarray(frame, np.float32)
        clipped += int(np.count_nonzero((frame < low) | (frame > high)))
        out[i] = np.rint(np.clip(frame, low, high))

    return out, clipped


def _write_preview_movie(
    path: Path,
    movie: np.ndarray,
    *,
    frame_rate: float,
    panels: Sequence[str] = (),
    frame_labels: None | Sequence[str] = None,
    speed: float | None = None,
    um_per_px: float | None = None,
    q_min: float = 1.0,
    q_max: float = 99.5,
    levels: None | Sequence[float] = None,
    title: None | str = None,
    codec: str = "MJPG",
    size: float = 1.0,
) -> tuple[float, float]:
    """
    Write a grayscale preview of `movie` (time, height, width), and return
    the values shown as black and white. `size` scales the video from the
    movie's frames (0.5: half as wide and high, a quarter of the file).

    Black and white are put at the `q_min` and `q_max` percentiles, so you
    cannot compare movie scales, which is the opposite of the z-score renderer;
    `levels` gives them instead, for videos that should compare.

    `panels` names the panels left to right, `frame_labels` names the source
    of each frame (`acq 12`), `speed` is how many times real time the
    result plays at, `um_per_px` sizes the scale bar, and `title` goes in the
    top right corner.
    """

    # Percentiles over every frame, so brightness does not drift as it plays.
    # On the whole array at once because it is already downsampled and in RAM.
    # Black at a low percentile, not the minimum: a few very dark pixels (the
    # PMT offset, a copied border) would otherwise leave the background gray.
    low, high = (
        (float(levels[0]), float(levels[1]))
        if levels is not None
        else (float(v) for v in np.percentile(movie, [q_min, q_max]))
    )
    spread = max(high - low, 1e-9)

    frames, height, width = movie.shape

    if size != 1.0:
        shape = (max(2, round(width * size)), max(2, round(height * size)))
        width, height = shape

        if um_per_px is not None:
            um_per_px = um_per_px * movie.shape[2] / width

    # Frame size vary widely, so tie text size to it. These parameters are
    # more-or-less arbitrary, but seemed to produce reasonable results in
    # a sample of movies. Fine-tune if that changes later.
    scale = max(0.4, height / 900)
    margin = round(8 * scale) + 4
    panel_width = width // max(len(panels), 1)

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*codec),
        frame_rate,
        (width, height),
        isColor=False,
    )

    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not save to '{path}' with codec {codec!r}.")

    try:
        for frame in tqdm(range(frames), desc="Writing movie"):
            # Convert to uint8 before anything is drawn on it, because OpenCV 5
            # refuses to draw on float images. caiman does this backwards and crashes.
            # ascontiguousarray also drops the caiman subclass, which cv2 needs.
            picture = np.ascontiguousarray(
                np.clip((movie[frame] - low) * (255 / spread), 0, 255), dtype=np.uint8
            )

            if size != 1.0:
                picture = cv2.resize(picture, shape, interpolation=cv2.INTER_AREA)

            for index, name in enumerate(panels):
                _draw_label(
                    picture,
                    (
                        f"{name}  {frame_labels[frame]}"
                        if frame_labels is not None
                        else name
                    ),
                    (index * panel_width + margin, margin + round(20 * scale)),
                    scale,
                )

            # Speed on the bottom left corner (first panel)
            # Scale bar on the bottom right corner (last panel)
            if um_per_px is not None:
                _draw_scale_bar(picture, width - panel_width, width, um_per_px, scale)

            if speed is not None:
                _draw_label(
                    picture,
                    f"{speed:.0f}x real time",
                    (margin, height - margin),
                    scale,
                )

            if title:
                (text_width, _), _ = cv2.getTextSize(
                    title, cv2.FONT_HERSHEY_SIMPLEX, scale, TEXT_CORE_THICKNESS
                )
                _draw_label(
                    picture,
                    title,
                    (width - margin - text_width, margin + round(20 * scale)),
                    scale,
                )

            writer.write(picture)

    finally:
        writer.release()

    return low, high


def _worker_count() -> int:
    """
    How many processes to hand caiman, which caiman gets wrong on its own.

    Caiman default (`n_processes=None`) uses `os.cpu_count()`, which assumes
    the whole CPU can be used (not the case for slurm jobs).

    This function assumes that Linux is in a cluster and everything else is
    someone's computer. It leaves one core free in the latter case.
    """

    # Only Linux has this function
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))

    # cpu_count is documented to return None when it cannot tell
    return max(1, (os.cpu_count() or 1) - 1)


def _tiff_shape(path: Path, expected_frames: int) -> tuple[tuple[int, int], int]:
    """
    Frame size and frame count of a TIFF, reading from disk as little as possible.

    Returns `((height, width), frames)`. Raises `FileNotFoundError` if the file
    is not there, which is how the caller tells missing apart from unreadable.
    """
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]

        # Uses tags as in Database._read_tiff
        height = int(page.tags["ImageLength"].value)
        width = int(page.tags["ImageWidth"].value)

        # Pixel data is usually most of the TIFF size, so you can cheaply
        # get the frame count by using the approximation
        #       size ~ size of frame * number of frames
        # The size comes off the open file, so it costs no extra round trip.
        frame_bytes = height * width * page.dtype.itemsize * page.samplesperpixel
        frames = tif.filehandle.size // frame_bytes

        # Fallback if the quick test fails. Counting properly walks one
        # directory per frame, which can be slow over the network (patchwarp
        # files carry a ScanImage header on every page).
        if frames != expected_frames:
            logger.info(f"  Counting pages of '{path.name}' (this is slow)...")
            frames = len(tif.pages)

    return (height, width), int(frames)


def _json_or_empty(path: Path) -> dict:
    """The JSON object in `path`, or `{}` when there is none to read."""
    try:
        return read_json(path)
    except (OSError, ValueError):
        return {}


def _add_to_json(path: Path, values: dict) -> None:
    """Add `values` to the JSON object in `path`."""
    content = read_json(path) if path.is_file() else {}
    content.update(values)
    write_json(path, content)


def _filtered(template: None | np.ndarray, gsig_filt: None | list[int]):
    """`template` high-pass filtered as caiman filters the frames, if asked."""
    if template is None or gsig_filt is None:
        return template

    from caiman.motion_correction import high_pass_filter_space

    return high_pass_filter_space(template, gsig_filt)


def _sha1(path: Path) -> str:
    """A file's SHA-1, to tell which version of a file was used."""
    digest = hashlib.sha1()

    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _mcor_path(raw_path: Path) -> Path:
    """Where a raw file's final correction is saved: `processed/mcor/`."""
    raw_path = Path(raw_path)

    return raw_path.parent.parent / "processed" / "mcor" / f"{raw_path.stem}_mcor.tif"


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def exp_names(acquisitions: pd.DataFrame) -> pd.Series:
    """
    Each experiment's TIFF name without its acquisition number, by `exp_id`,
    from its `acquisitions` (see `Group.exp_names`).
    """
    stems = acquisitions.sort_values("acq_start").groupby("exp_id")["raw_path"].first()

    return stems.map(lambda path: Path(path).stem.rsplit("_", 1)[0])


def segment_file_name(stem: str, first: int, frames: int) -> str:
    """
    The name of the copy a test reads of `frames` frames from `first` of the
    raw file `stem` (a segment of a long acquisition, see
    `Group._segment_files`). `Baseline_00001_f00501-01000.tif` has frames
    501 to 1000 of `Baseline_00001`, counted from 1.
    """
    return f"{stem}_f{first + 1:05d}-{first + frames:05d}.tif"


def segment_in_name(name: str, stem: str) -> None | tuple[int, int]:
    """
    `(first, frames)` when `name` is the copy of a segment of the raw file
    `stem`, or the .mmap caiman made of that copy (see `segment_file_name`);
    `None` otherwise.
    """
    found = re.match(rf"{re.escape(stem)}_f(\d+)-(\d+)[._]", name)

    if found is None:
        return None

    first = int(found[1]) - 1

    return first, int(found[2]) - first


def mcor_test_folder(db, group_id: int, acquisitions: pd.DataFrame) -> Path:
    """
    Where group `group_id`'s tests go (see `Group.mcor_test_folder`), from
    the group's `acquisitions`: for many groups at once, `db.acquisitions`
    (read once) instead of each group's.
    """
    links = db.group_experiments
    exp_ids = set(links.loc[[group_id], "exp_id"].astype(int))
    mine = acquisitions[acquisitions["exp_id"].astype(int).isin(exp_ids)]
    name = f"{exp_names(mine).iloc[0]}_g{group_id}"

    return db.files_folder / CACHE_FOLDER / MCOR_TESTS_FOLDER / name
