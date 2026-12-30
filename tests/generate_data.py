#!/usr/bin/env python3
"""
Make a small synthetic experiment to test the pipeline.

USAGE
    python generate_data.py                      # into ../tmp/generated_data
    python generate_data.py --out /some/folder --acquisitions 8 --seed 7

The result is a `main_folder`, so it can be used directly:

    from odyn import Database
    db = Database("tmp/generated_data", update=True, can_create=True)

OUTPUTS
    - Raw acquisition files that can be read be `tifffile`;
    - No synthetic H5 or Events.csv yet;
    - `ground_truth.json` to compare against function outputs.

WHAT IS MODELLED
    glomeruli       flat-topped discs with soft edges, random size and place
    response        some of them brighten during the odor, fast rise slow decay
    photobleaching  everything dims slowly over the acquisition
    motion          each vertex of a grid drifts, pulses and jitters on its own,
                    and the frame is warped by the affine of each triangle
    noise           Poisson, applied last

TO DO LIST
    - Adjust default parameters to match real data
    - Check motion steps
"""

from __future__ import annotations

import argparse
import io
import json
import struct

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import tifffile

from skimage.transform import PiecewiseAffineTransform, warp

# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #

OUTPUT_FOLDER = Path(__file__).resolve().parents[1] / "tmp" / "generated_data"

# Experiment metadata. The folder date is derived so that passing `generate` a
# different `start` cannot leave the two disagreeing.
MOUSE = "m1"
EXP = "e1"
EXP_START = datetime(2026, 1, 1, 10, 0, 0)
EXP_DATE = EXP_START.strftime("%Y%m%d")

# Acquisition parameters
ACQUISITIONS = 4
FRAMES = 64
HEIGHT, WIDTH = 256, 320
UM_PER_PX = 4.0
FRAME_RATE = 14.0
LOOP_INTERVAL_S = 10.0

# Glomeruli shape/activation parameters
GLOMERULI = 22
RADIUS_UM = (28.0, 60.0)
EDGE_UM = 12.0

RESPONDING = 0.4
RESPONSE_DFF = (0.08, 0.30)
BRIGHTNESS_RANGE = (300.0, 900.0)

BACKGROUND_LEVEL = 40.0

# Response parameters
ODOR_START_S = 1.5
ODOR_DURATION_S = 1.0
RISE_S = 0.25
DECAY_S = 1.2
PHOTOBLEACH_FRACTION = 0.12

# Motion is split in two to simulate real data:
#   - There a rigid jitter/drift motion that the whole field shares;
#   - There is warping that approximate the independent motion between regions.
# Those parameters are set to be within the pipeline's defaults, with the
# warping sitting close to DEFAULT_MAX_DEVIATION_UM to simulate the hard case.

MESH = (5, 6)
PULSE_HZ = 2.5

DRIFT_UM = 32.0  # slow wander of the whole field
PULSE_UM = 8.0  # breathing, whole field
WARP_UM = 8.0  # how far regions disagree with each other
JITTER_UM = 1.5  # frame to frame noise in the position


# --------------------------------------------------------------------------- #
# ScanImage TIFF
# --------------------------------------------------------------------------- #

SI_MAGIC = 117637889

# Bytes per TIFF tag type, so we can tell an inline value from an offset
TYPE_SIZE = {
    1: 1,
    2: 1,
    3: 2,
    4: 4,
    5: 8,
    6: 1,
    7: 1,
    8: 2,
    9: 4,
    10: 8,
    11: 4,
    12: 8,
    13: 4,
    16: 8,
    17: 8,
    18: 8,
}


def _si_block(frame_data: str, roi_json: str = "{}") -> bytes:
    """The ScanImage header that `tifffile.scanimage_metadata` looks for."""
    text = frame_data.encode() + b"\0"
    roi = roi_json.encode()

    return struct.pack("<IIII", SI_MAGIC, 3, len(text), len(roi)) + text + roi


def _shift_offsets(data: bytearray, delta: int) -> bytearray:
    """
    Add `delta` to every file offset in a little-endian BigTIFF.

    ScanImage puts its metadata at byte 16, before the image directories, and
    tifffile will not write it there. So the file is written normally, the block
    is spliced in, and everything that points into the file moves along with it.
    """
    read = lambda at: struct.unpack_from("<Q", data, at)[0]
    write = lambda at, value: struct.pack_into("<Q", data, at, value)

    directory = read(8)
    write(8, directory + delta)

    while directory:
        count = read(directory)

        for i in range(count):
            tag_at = directory + 8 + i * 20
            tag, kind, values = struct.unpack_from("<HHQ", data, tag_at)
            inline = values * TYPE_SIZE.get(kind, 1) <= 8

            # These tags hold offsets, so their values move too
            if tag in (273, 324):
                base = tag_at + 12 if inline else read(tag_at + 12)
                for v in range(values):
                    write(base + v * 8, read(base + v * 8) + delta)

            if not inline:
                write(tag_at + 12, read(tag_at + 12) + delta)

        next_at = directory + 8 + count * 20
        directory = read(next_at)

        if directory:
            write(next_at, directory + delta)

    return data


def _write_tiff(
    path: Path, frames: np.ndarray, frame_data: str, description: str, um_per_px: float
) -> None:
    """Write `frames` as a ScanImage BigTIFF."""
    buffer = io.BytesIO()

    # One write call, not one per frame: separate calls make separate series and
    # caiman.load only reads the first one.
    with tifffile.TiffWriter(buffer, bigtiff=True) as writer:
        writer.write(
            frames,
            photometric="minisblack",
            software="SI.VERSION_MAJOR = 2023",
            description=description,
            resolution=(1e4 / um_per_px, 1e4 / um_per_px),
            resolutionunit=3,
        )

    block = _si_block(frame_data)
    data = _shift_offsets(bytearray(buffer.getvalue()), len(block))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(data[:16]) + block + bytes(data[16:]))


# --------------------------------------------------------------------------- #
# The scene
# --------------------------------------------------------------------------- #


def _glomeruli(rng, height, width, um_per_px):
    """Random discs with soft edges, and which of them respond to the odor."""
    cells = []

    for _ in range(GLOMERULI):
        radius = rng.uniform(*RADIUS_UM) / um_per_px
        cells.append(
            {
                "y": float(rng.uniform(radius, height - radius)),
                "x": float(rng.uniform(radius, width - radius)),
                "radius_px": float(radius),
                "brightness": float(rng.uniform(*BRIGHTNESS_RANGE)),
                "responds": bool(rng.random() < RESPONDING),
                "response_dff": float(rng.uniform(*RESPONSE_DFF)),
            }
        )

    return cells


def _disc(height, width, cell, edge_px):
    """One glomerulus: flat in the middle, soft at the rim."""
    ys, xs = np.ogrid[:height, :width]
    distance = np.sqrt((ys - cell["y"]) ** 2 + (xs - cell["x"]) ** 2)

    return 1.0 / (1.0 + np.exp((distance - cell["radius_px"]) / edge_px))


def _response(frames, frame_rate):
    """Approximates calcium response: quick rise during the odor, slow decay after."""
    times = np.arange(frames) / frame_rate
    end = ODOR_START_S + ODOR_DURATION_S

    rising = np.clip(1.0 - np.exp(-(times - ODOR_START_S) / RISE_S), 0.0, None)
    peak = 1.0 - np.exp(-ODOR_DURATION_S / RISE_S)
    falling = peak * np.exp(-(times - end) / DECAY_S)

    course = np.where(times < end, rising, falling)

    return np.clip(course, 0.0, None)


# --------------------------------------------------------------------------- #
# Motion
# --------------------------------------------------------------------------- #


def _mesh(height, width):
    """Vertices of the grid whose triangles get their own affine."""
    rows, cols = MESH
    ys = np.linspace(0, height, rows + 1)
    xs = np.linspace(0, width, cols + 1)
    grid = np.meshgrid(xs, ys)

    return np.column_stack([grid[0].ravel(), grid[1].ravel()])


def _displacements(rng, vertices, frames, frame_rate, um_per_px):
    """
    How far each vertex moves on each frame, in pixels, as `(frames, n, 2)`.

    The whole field drifts and breathes together, and on top of that each vertex
    breathes with its own phase. Recording a whole olfactory bulb means separate
    regions pulse independently, so the field warps instead of just shifting --
    which is the part rigid correction cannot undo.
    """
    n = len(vertices)
    times = np.arange(frames) / frame_rate
    wave = lambda hz, phase: np.sin(2 * np.pi * hz * times[:, None, None] + phase)

    # --- Whole field: same displacement everywhere --- #

    speed = rng.uniform(0.05, 0.2, (1, 2))
    drift = (DRIFT_UM / um_per_px) * wave(speed, rng.uniform(0, 2 * np.pi, (1, 2)))
    pulse = (PULSE_UM / um_per_px) * wave(PULSE_HZ, rng.uniform(0, 2 * np.pi, (1, 2)))

    # --- Per region: same rhythm, its own phase, so regions disagree --- #

    warp_phase = rng.uniform(0, 2 * np.pi, (n, 2))
    regional = (WARP_UM / um_per_px) * wave(PULSE_HZ, warp_phase)

    jitter = (JITTER_UM / um_per_px) * rng.standard_normal((frames, n, 2))

    return drift + pulse + regional + jitter


def _warp(frame, vertices, offset):
    """Move the mesh by `offset` and warp the frame with it."""
    transform = PiecewiseAffineTransform()
    transform.estimate(vertices + offset, vertices)

    return warp(frame, transform, order=1, mode="edge", preserve_range=True)


# --------------------------------------------------------------------------- #
# Generating
# --------------------------------------------------------------------------- #


def generate(
    output_folder: Path = OUTPUT_FOLDER,
    *,
    acquisitions: int = ACQUISITIONS,
    frames: int = FRAMES,
    height: int = HEIGHT,
    width: int = WIDTH,
    um_per_px: float = UM_PER_PX,
    frame_rate: float = FRAME_RATE,
    motion: float = 1.0,
    seed: int = 0,
    mouse: str = MOUSE,
    exp: str = EXP,
    start: datetime = EXP_START,
    acq_state: str = "loop",
    z_um: None | float = None,
    zstack: None | dict = None,
    acqs_per_loop: None | int = None,
) -> dict:
    """
    Write the recording and return what went into it.

    `out` becomes a `main_folder`, holding one recording folder at
    `<date>/<mouse>/<exp>/raw/` (`e1`, `grabs`, `zstacks`), where the date
    comes from `start`. `acq_state` is what ScanImage writes: `"loop"` for a
    loop, `"grab"` for grabs and z-stacks.

    `z_um` is the sample z ScanImage reports (left out: not written, as in older
    versions). `zstack` makes every file a z-stack: `slices`, `step_um`,
    `top_um` (shallowest z), and the power settings `power` (%),
    `length_um` and `reference_um`; ScanImage takes the slices deep to shallow.

    `acqs_per_loop` is the loop length ScanImage was set to, written in every
    header (left out: `acquisitions`, a loop that ran to the end).

    `motion` scales every displacement. Pass `0` for a still recording, which is
    lets you see the response by itself. (Can be used as mcor comparison.)
    """
    output_folder = Path(output_folder)
    rng = np.random.default_rng(seed)

    # Minimum amount of frames to show the full response
    needed = (ODOR_START_S + ODOR_DURATION_S + DECAY_S) * frame_rate

    if frames < needed:
        raise ValueError(
            f"Number of frames must be at least {int(needed) + 1} "
            f"to show a full response. That includes: \n"
            f"  - Odor start:     "
            f"  {ODOR_START_S} s = {ODOR_START_S * frame_rate:.2f} frames\n"
            f"  - Odor duration:  "
            f"  {ODOR_DURATION_S} s = {ODOR_DURATION_S * frame_rate:.2f} frames\n"
            f"  - Response decay: "
            f"  {DECAY_S} s = {DECAY_S * frame_rate:.2f} frames"
        )

    exp_date = start.strftime("%Y%m%d")
    exp_name = f"{exp_date}_{mouse}_{exp}"
    raw_folder = output_folder / exp_date / mouse / exp / "raw"

    cells = _glomeruli(rng, height, width, um_per_px)
    edge_px = EDGE_UM / um_per_px

    # The field of view, unmoving and noiseless
    resting = np.full((height, width), BACKGROUND_LEVEL, np.float32)
    responsive = np.zeros((height, width), np.float32)

    for cell in cells:
        disc = _disc(height, width, cell, edge_px).astype(np.float32)
        resting += cell["brightness"] * disc

        if cell["responds"]:
            responsive += cell["brightness"] * cell["response_dff"] * disc

    course = _response(frames, frame_rate)
    photobleach = np.exp(np.linspace(0, np.log(1 - PHOTOBLEACH_FRACTION), frames))
    vertices = _mesh(height, width)

    truth = {
        "exp_name": exp_name,
        "main_folder": str(output_folder),
        "height_px": height,
        "width_px": width,
        "um_per_px": um_per_px,
        "frame_rate": frame_rate,
        "frames": frames,
        "odor_start_s": ODOR_START_S,
        "odor_duration_s": ODOR_DURATION_S,
        "background": BACKGROUND_LEVEL,
        "photobleach_fraction": PHOTOBLEACH_FRACTION,
        "motion": motion,
        "seed": seed,
        "glomeruli": cells,
        "acquisitions": [],
    }

    for index in range(acquisitions):
        offsets = motion * _displacements(rng, vertices, frames, frame_rate, um_per_px)
        stack = np.empty((frames, height, width), np.float32)

        for t in range(frames):
            clean = (resting + course[t] * responsive) * photobleach[t]
            stack[t] = _warp(clean, vertices, offsets[t]) if motion else clean

        # Noise goes on after the movement
        noisy = rng.poisson(np.clip(stack, 0, None)).astype(np.int16)

        # `epoch` is the start of the loop and must be identical in every
        # raw file for that experiment, or add_experiment will reject it.
        # The acquisition's own start is epoch + frameTimestamps_sec. A grab
        # is a recording of its own, so each file gets its own epoch.
        started = index * LOOP_INTERVAL_S
        name = f"{exp_name}_{index + 1:05d}.tif"

        if acq_state == "loop":
            epoch, offset = start, started
        else:
            epoch, offset = start + timedelta(seconds=started), 0.0

        settings = [
            f"SI.acqState = '{acq_state}'",
            "SI.hBeams.powers = [10 0]",
            f"SI.hStackManager.framesPerSlice = {frames}",
            f"SI.hRoiManager.scanFrameRate = {frame_rate}",
            f"SI.loopAcqInterval = {LOOP_INTERVAL_S}",
            f"SI.acqsPerLoop = {acqs_per_loop or acquisitions}",
        ]

        if z_um is not None:
            settings.append(f"SI.hMotors.samplePosition = [0 0 {z_um}]")

        if zstack is not None:
            top, step = zstack["top_um"], zstack["step_um"]
            slices = zstack["slices"]
            zs = [top - step * (slices - 1 - i) for i in range(slices)]
            settings[1] = f"SI.hBeams.powers = [{zstack['power']} 0]"
            settings += [
                "SI.hStackManager.enable = true",
                f"SI.hStackManager.actualNumSlices = {slices}",
                f"SI.hStackManager.actualStackZStepSize = {step}",
                f"SI.hStackManager.zs = [{' '.join(str(z) for z in zs)}]",
                f"SI.hStackManager.zPowerReference = {zstack['reference_um']}",
                f"SI.hBeams.lengthConstants = [{zstack['length_um']} Inf]",
                "SI.hBeams.pzAdjust = [scanimage.types.BeamAdjustTypes.Exponential "
                "scanimage.types.BeamAdjustTypes.Exponential]",
                "SI.hBeams.powerFractionLimits = [1 1]",
            ]

        _write_tiff(
            raw_folder / name,
            noisy,
            frame_data="\n".join(settings),
            description="\n".join(
                [
                    "frameNumbers = 1",
                    f"frameTimestamps_sec = {offset:.6f}",
                    f"epoch = [{epoch:%Y %m %d %H %M} {epoch.second:.3f}]",
                ]
            ),
            um_per_px=um_per_px,
        )

        truth["acquisitions"].append(
            {
                "raw_path": f"{exp_date}/{mouse}/{exp}/raw/{name}",
                "acq_start": (start + timedelta(seconds=started)).isoformat(),
                "mean_shift_px": np.abs(offsets).mean(axis=(1, 2)).round(3).tolist(),
            }
        )

    output_folder.mkdir(parents=True, exist_ok=True)
    (output_folder / "ground_truth.json").write_text(json.dumps(truth, indent=2))

    return truth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUTPUT_FOLDER, type=Path)
    parser.add_argument("--acquisitions", default=ACQUISITIONS, type=int)
    parser.add_argument("--frames", default=FRAMES, type=int)
    parser.add_argument("--height", default=HEIGHT, type=int)
    parser.add_argument("--width", default=WIDTH, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument(
        "--motion", default=1.0, type=float, help="scale displacements, 0 for still"
    )

    args = parser.parse_args()
    truth = generate(
        args.out,
        acquisitions=args.acquisitions,
        frames=args.frames,
        height=args.height,
        width=args.width,
        motion=args.motion,
        seed=args.seed,
    )

    responding = sum(cell["responds"] for cell in truth["glomeruli"])
    size = sum(f.stat().st_size for f in Path(args.out).rglob("*.tif"))

    print(f"Saved {len(truth['acquisitions'])} acquisitions to {args.out}")
    print(f"    Frame Size       {args.height}x{args.width} (height x width)")
    print(f"    Frame Count      {args.frames}")
    print(f"    File Size        {size / 1e6:.1f} MB")
    print(f"    Glomeruli Count  {len(truth['glomeruli'])} ({responding} responding)")
    print(f"Ground truth in {Path(args.out) / 'ground_truth.json'}")


if __name__ == "__main__":
    main()


def a_tested_experiment(main, user="tester") -> tuple:
    """
    An experiment of `user`'s with two sweeps: the first of its rigid run and
    a piecewise run, both finished, the second of a piecewise run not
    finished.
    """
    import json
    from datetime import datetime

    import pandas as pd

    from odyn.cluster import cluster_folder

    generate(
        main,
        acquisitions=2,
        frames=56,
        height=32,
        width=40,
        start=datetime(2026, 3, 4, 9),
    )
    from odyn import Database

    db = Database(main, can_create=True, user=user)
    db.set_mouse(mouse_id=1)
    session_id = db.add_session(mouse_id=1, session_date="2026-03-04")
    exp_id = db.add_experiment(
        session_id=session_id, exp_path="20260304/m1/e1", objective=20
    )
    links = db.group_experiments
    group_id = int(links.index[links["exp_id"] == exp_id][0])
    group = db.groups[group_id]
    cluster = cluster_folder(main)
    jobs = cluster / "jobs"
    jobs.mkdir(parents=True)

    def report(folder, corr, **metrics):
        folder.mkdir(parents=True)
        (folder / "metrics.json").write_text(
            json.dumps({"frames_at_limit": 0.0, **metrics})
        )
        pd.DataFrame(
            {
                "acq_id": [1, 2],
                "test_corr_with_ref": [corr, corr],
                "test_flow_median_px": [0.5, 0.7],
                "test_flow_p90_px": [1.5, 2.5],
            }
        ).to_csv(folder / "summary.csv", index=False)
        (folder / "shifts.png").write_bytes(b"png")
        (folder / "Group_1_e1_raw_test.avi").write_bytes(b"avi")

    def sweep(group, n, job_id, who, submitted_at, runs):
        record = cluster / "mcor" / str(group) / f"sweep-{n}.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(
            json.dumps(
                {
                    "step": "sweep",
                    "group_id": group,
                    "job_name": f"odyn-sweep-main-g{group}",
                    "job_id": job_id,
                    "user": who,
                    "submitted_at": submitted_at,
                    "runs": [
                        {
                            "run": run,
                            "settings": {"pw_rigid": run != "rigid"},
                            "job_id": f"{job_id}_{task}",
                        }
                        for task, run in enumerate(runs)
                    ],
                }
            )
        )

    # Two sweeps, and someone else's (not listed)
    sweep(group_id, 1, "20", user, "2026-10-13 09:00:00", ["rigid", "s96_o48_d6"])
    sweep(group_id, 2, "21", user, "2026-10-13 10:00:00", ["s128_o64_d6"])
    sweep(999, 1, "12", "someone", "2026-10-13 09:00:00", ["rigid"])
    name = f"odyn-sweep-main-g{group_id}"
    (jobs / f"{name}-20_0.out").write_text("...\nfinished now\n")
    (jobs / f"{name}-20_1.out").write_text("...\nfinished now\n")
    (jobs / f"{name}-21_0.out").write_text("started  ...\n")
    report(group.mcor_test_folder("rigid"), 0.9)
    report(group.mcor_test_folder("s96_o48_d6"), 0.8)

    return db, group_id


def some_recordings(main, user="ana"):
    """
    Two mice with no files: m1 with a loop, e1, and a grab, e2, on one day, and
    m2 with a z-stack, a loop, and a z-stack for it on the next.
    """
    from odyn import Database

    db = Database(main, can_create=True, user=user)
    db.set_mouse(mouse_id=1, sex="F", lines={"DAT-Cre": "het", "TIGRE2": "het"})
    db.set_mouse(mouse_id=2)

    for n in (1, 2):
        db.add_session(mouse_id=n, session_date=f"2026-01-0{n}")

    experiments = [
        (1, 1, "20260101/m1/e1", "2026-01-01 10:00:00", "loop", 400, 20, -61.5),
        (1, 2, "20260101/m1/e2", "2026-01-01 12:00:00", "grab", 9000, 20, None),
        (2, 1, "20260102/m2/e1", "2026-01-02 11:00:00", "loop", 400, 10, None),
    ]
    zstacks = [
        (2, None, "20260102/m2/zstacks/raw/a_00001.tif", "2026-01-02 09:00:00"),
        (2, 3, "20260102/m2/zstacks/raw/e1_z_00001.tif", "2026-01-02 13:00:00"),
    ]
    acquisitions = [(f"2026-01-01 10:0{n}:00", f"e1/{n}.tif") for n in range(3)]

    with db._writing() as cur:
        cur.executemany(
            """
            INSERT INTO experiments
                ( session_id, exp_number, exp_path, exp_start, exp_type
                , frames_per_slice, objective, z_um, height_px, width_px
                , height_um, width_um, frame_rate
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 512, 1024, 500, 1000, 30);
            """,
            experiments,
        )
        cur.executemany(
            """
            INSERT INTO zstacks
                ( session_id, exp_id, raw_path, zstack_start, height_px, width_px
                , height_um, width_um, frame_rate, objective, frames_per_slice
                , slice_count, z_step_um, z_start_um, z_end_um
                ) VALUES (?, ?, ?, ?, 512, 512, 500, 500, 30, 20, 10, 61, 2, 0, -120);
            """,
            zstacks,
        )
        cur.executemany(
            """
            INSERT INTO acquisitions (exp_id, acq_start, raw_path, frame_count)
                VALUES (1, ?, ?, 400);
            """,
            acquisitions,
        )

    for exp_id in (1, 2, 3):
        db.add_group([exp_id])

    return db
