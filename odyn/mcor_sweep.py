"""
Comparing the runs of a sweep of test motion corrections
(`python -m odyn.cluster ... mcor-sweep`), once its jobs have finished.

Every run has a folder in the experiment's test folder
(`cache/mcor-tests/<experiment>_g<group>/<run>/`, see `odyn.mcor_report`):
- `collect` puts their settings and numbers side by side, a row per run, in
`sweep.csv` there: the whole-test numbers of `metrics.json`, and the median
over the acquisitions of each column of `summary.csv`;
- `tile` puts their videos side by side in one video, in a grid, each with
its run's name in the top right corner. The runs share the raw video's black
and white, so the tiles compare. "raw" is the raw video (in `raw/`; in
folders from before it, the baseline's).

**COMMAND LINE**
```
python -m odyn.mcor_sweep <test folder> collect
python -m odyn.mcor_sweep <test folder> tile --runs raw rigid s128_o64_d6
python -m odyn.mcor_sweep <test folder> tile --where stride=128 overlap=64
python -m odyn.mcor_sweep <test folder> tile --all --scale 0.5
```
`--where` takes the runs with these settings (any of `stride`, `overlap`,
`deviation`, `gsig`, in µm), ordered by the others, after raw and rigid: one
setting left free shows what it changes.

**PYTHON**
```python
from odyn.mcor_sweep import collect, tile

table = collect(folder)
tile(folder, ["raw", "rigid", "s128_o64_d6"], columns=3)
```
"""

from __future__ import annotations

import argparse
import math
import sys

from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .cluster import BASELINE_RUN
from .groups import RAW_PREVIEW_FOLDER
from .utils import logger
from .shared import read_json

RAW = "raw"
TABLE_FILE = "sweep.csv"

# What `--where` takes, and the column it reads
SETTINGS = {
    "stride": "stride_um",
    "overlap": "overlap_um",
    "deviation": "max_deviation_um",
    "gsig": "gsig_filt_um",
}

# The whole-test numbers of metrics.json kept in the table
METRICS = (
    "crispness_raw",
    "crispness_test",
    "frames_at_limit",
    "flow_worst_median_px",
    "patch_jitter_median_px",
    "patch_jitter_p90_px",
)


def collect(folder: str | Path) -> pd.DataFrame:
    """
    A row per run in `folder` (an experiment's test folder): its settings,
    the numbers of its `metrics.json` and the median over the acquisitions of
    its `summary.csv`, the baseline first and then by stride, overlap and
    deviation. Written to `sweep.csv` in `folder` too.
    """
    folder = Path(folder)
    rows = [run_numbers(path.parent) for path in sorted(folder.glob("*/metrics.json"))]

    if not rows:
        raise FileNotFoundError(f"No runs (folders with metrics.json) in '{folder}'.")

    table = pd.DataFrame(rows)
    table["baseline"] = table["run"] == BASELINE_RUN
    table = (
        table.sort_values(
            [
                "baseline",
                "stride_um",
                "overlap_um",
                "max_deviation_um",
                "gsig_filt_um",
                "shifts_opencv",
            ],
            ascending=[False, True, True, True, True, True],
            na_position="first",
        )
        .drop(columns="baseline")
        .reset_index(drop=True)
    )
    table.to_csv(folder / TABLE_FILE, index=False)
    logger.info(f"Wrote {len(table)} runs to {folder / TABLE_FILE}")

    return table


def run_numbers(folder: str | Path, exclude: Collection[int] = ()) -> dict:
    """
    One run's row of `collect`, from its folder: its settings, the numbers of
    its `metrics.json` and the median over the acquisitions of its
    `summary.csv`. Also the worst residual flow: the largest 90th percentile
    among the acquisitions (`test_flow_p90_px_max`), and which acquisition
    (`flow_p90_worst_acq_id`), as a median of medians hides a bad spot.

    With `exclude`, the numbers of the test without those acquisitions (the
    raw check excluded them): the medians over the others, and the numbers
    of `metrics.json` from theirs (see `_metrics_of`).
    """
    folder = Path(folder)
    metrics = read_json(folder / "metrics.json")
    settings = metrics.get("settings") or {}
    row = {
        "run": settings.get("run") or folder.name,
        "pw_rigid": bool(settings.get("pw_rigid", False)),
        "stride_um": _first(settings.get("strides_um")),
        "overlap_um": _first(settings.get("overlap_um")),
        "max_deviation_um": settings.get("max_deviation_um"),
        "gsig_filt_um": settings.get("gsig_filt_um"),
        "shifts_opencv": bool(settings.get("shifts_opencv", False)),
        "max_shift_um": _first(settings.get("max_shift_um")),
    }
    row |= {key: metrics.get(key) for key in METRICS}

    summary = pd.read_csv(folder / "summary.csv")
    left = ~summary.get("acq_id", pd.Series(dtype=int)).isin([int(i) for i in exclude])

    if len(left) and not left.all():
        summary = summary[left].reset_index(drop=True)
        row |= _metrics_of(folder, summary, left.to_numpy())

    numbers = summary.drop(
        columns=["position", "acq_id", "file"], errors="ignore"
    ).select_dtypes("number")
    row["acquisitions"] = len(summary)
    row |= {
        f"{name}_median": round(float(numbers[name].median()), 4) for name in numbers
    }

    if "test_flow_p90_px" in numbers and numbers["test_flow_p90_px"].notna().any():
        worst = numbers["test_flow_p90_px"].idxmax()
        row["test_flow_p90_px_max"] = round(
            float(numbers.loc[worst, "test_flow_p90_px"]), 4
        )

        if "acq_id" in summary:
            row["flow_p90_worst_acq_id"] = int(summary.loc[worst, "acq_id"])

    return row


def _metrics_of(folder: Path, summary: pd.DataFrame, left: np.ndarray) -> dict:
    """
    The numbers of `METRICS` for the acquisitions of `summary` alone (the
    rows `left` of the `summary.csv` of the run in `folder`): the worst
    median flow, the share of frames at the shift limit (each acquisition
    weighed by its frames, from `shifts_summary.npz`) and the patch jitter
    as the median of theirs. Those that need every frame (the crispness,
    the 90th percentile of the jitter) are `None`.
    """
    from .mcor_report import SHIFTS_SUMMARY

    found: dict = dict.fromkeys(METRICS)

    if summary.empty:
        return found

    flow = summary["test_flow_median_px"]

    if flow.notna().any():
        found["flow_worst_median_px"] = float(flow.max())

    if "at_limit" in summary and summary["at_limit"].notna().any():
        try:
            with np.load(folder / SHIFTS_SUMMARY) as data:
                weights = data["frame_counts"][left]
        except (OSError, KeyError, ValueError, IndexError):
            weights = None

        if weights is None or len(weights) != len(summary):
            weights = np.ones(len(summary))

        shares = summary["at_limit"].to_numpy(float)
        known = np.isfinite(shares)
        found["frames_at_limit"] = round(
            float(np.average(shares[known], weights=weights[known])), 4
        )

    jitter = summary.get("test_patch_jitter_median_px")

    if jitter is not None and jitter.notna().any():
        found["patch_jitter_median_px"] = round(float(jitter.median()), 3)

    return found


def select(table: pd.DataFrame, **where: float) -> list[str]:
    """
    The runs of `table` with the settings in `where` (`stride`, `overlap`,
    `deviation`), ordered by the other settings, after raw and the baseline.
    """
    unknown = sorted(set(where) - set(SETTINGS))

    if unknown:
        raise ValueError(
            f"Unknown settings {', '.join(unknown)}; "
            f"the known ones are {', '.join(SETTINGS)}."
        )

    chosen = table[table["pw_rigid"]]

    for key, value in where.items():
        chosen = chosen[np.isclose(chosen[SETTINGS[key]], value)]

    if chosen.empty:
        raise ValueError(f"No run has {_describe(where)}.")

    free = [column for key, column in SETTINGS.items() if key not in where]
    chosen = chosen.sort_values([*free, "shifts_opencv"], na_position="first")

    return [RAW, BASELINE_RUN, *chosen["run"]]


def tile(
    folder: str | Path,
    runs: Sequence[str],
    *,
    columns: None | int = None,
    scale: float = 1.0,
    out: None | str | Path = None,
    codec: str = "MJPG",
) -> Path:
    """
    Put the videos of `runs` (in `folder`, an experiment's test folder) side
    by side in one video, `columns` wide (about square by default), each
    scaled by `scale`. Empty tiles are black. Returns the video, written to
    `out` (`tiles_<runs>.avi` in `folder` by default).
    """
    import cv2

    folder = Path(folder)
    paths = [_video(folder, run) for run in runs]
    columns = columns or math.ceil(math.sqrt(len(paths)))
    rows = math.ceil(len(paths) / columns)
    out = Path(out) if out else folder / f"tiles_{'_'.join(runs)}.avi"

    if len(out.name) > 120:
        out = folder / f"tiles_{len(runs)}_runs.avi"

    captures = [cv2.VideoCapture(str(path)) for path in paths]
    frame_rate = captures[0].get(cv2.CAP_PROP_FPS) or 30
    counts = [int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in captures]

    if len(set(counts)) > 1:
        logger.warning(
            f"The videos have {min(counts)} to {max(counts)} frames; "
            f"the tiles stop at {min(counts)}."
        )

    sizes = {
        (int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        for c in captures
    }
    width, height = max(sizes)  # the raw | test video is the widest
    tile_w, tile_h = round(width * scale) // 2 * 2, round(height * scale) // 2 * 2
    writer = cv2.VideoWriter(
        str(out),
        cv2.VideoWriter_fourcc(*codec),
        frame_rate,
        (columns * tile_w, rows * tile_h),
    )
    written = 0

    try:
        while True:
            canvas = np.zeros((rows * tile_h, columns * tile_w, 3), np.uint8)

            for i, capture in enumerate(captures):
                ok, frame = capture.read()

                if not ok:
                    break

                frame = _fit(cv2, frame, tile_w, tile_h)
                y, x = (i // columns) * tile_h, (i % columns) * tile_w
                canvas[y : y + tile_h, x : x + tile_w] = frame
            else:
                writer.write(canvas)
                written += 1
                continue

            break
    finally:
        writer.release()

        for capture in captures:
            capture.release()

    logger.info(f"Wrote {written} frames of {len(paths)} runs to {out}")

    return out


def _video(folder: Path, run: str) -> Path:
    """
    The test video of `run`, or the raw one for "raw" (in `raw/`, or the
    baseline's in folders from before it).
    """
    if run == RAW:
        kind, places = "raw", [RAW_PREVIEW_FOLDER, BASELINE_RUN]
    else:
        kind, places = "test", [run]

    for place in places:
        found = [
            path
            for path in sorted((folder / place).glob(f"*_{kind}.*"))
            if path.suffix in (".avi", ".mp4") and not path.stem.endswith("_raw_test")
        ]

        if found:
            return found[0]

    raise FileNotFoundError(f"No {kind} video in '{folder / places[0]}'.")


def _fit(cv2, frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """`frame` scaled to fit `width` × `height`, top left, on black."""
    ratio = min(width / frame.shape[1], height / frame.shape[0])
    size = (round(frame.shape[1] * ratio), round(frame.shape[0] * ratio))
    scaled = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    fitted = np.zeros((height, width, 3), np.uint8)
    fitted[: size[1], : size[0]] = scaled

    return fitted


def _first(values) -> None | float:
    if values is None:
        return None

    return float(values[0]) if isinstance(values, (list, tuple)) else float(values)


def _describe(where: dict[str, float]) -> str:
    return ", ".join(f"{key} {value:g} µm" for key, value in where.items())


def main(argv: None | list[str] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m odyn.mcor_sweep",
        description="Compare the runs of a sweep of test motion corrections.",
    )
    parser.add_argument("folder", type=Path, help="the experiment's test folder")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("collect", help="every run's numbers in sweep.csv")

    tiles = commands.add_parser("tile", help="runs' videos side by side")
    chosen = tiles.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--runs", nargs="+", help="by name, raw for the raw video")
    chosen.add_argument(
        "--where", nargs="+", metavar="SETTING=UM", help="stride, overlap, deviation"
    )
    chosen.add_argument("--all", action="store_true", help="raw and every run")
    tiles.add_argument("--columns", type=int)
    tiles.add_argument("--scale", type=float, default=1.0)
    tiles.add_argument("--out", type=Path)

    args = parser.parse_args(argv)

    if args.command == "collect":
        table = collect(args.folder)
        print(table.to_string(index=False, max_colwidth=24))
        return 0

    runs = args.runs

    if runs is None:
        table = collect(args.folder)

        if args.all:
            runs = [RAW, *table["run"]]
        else:
            where = {}

            for item in args.where:
                key, equals, value = item.partition("=")

                if not equals:
                    parser.error(f"--where takes SETTING=UM, got {item!r}.")

                where[key] = float(value)

            runs = select(table, **where)

    path = tile(args.folder, runs, columns=args.columns, scale=args.scale, out=args.out)
    print(f"Wrote {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
