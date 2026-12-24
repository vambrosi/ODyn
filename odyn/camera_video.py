"""
The pupil camera recording that goes with a sync file, as videos: one MP4
for each burst of the frame clock (an acquisition, a z-stack slice, a Focus
run), so frame `k` of a video is frame `k` of its burst, and a table (JSON)
of what went where.

The camera is triggered by the frame clock and saves its frames in the order
it takes them (`app.camera`, a TIFF page each), and the sync file has one
strobe for each
(`cameraFrameSync`). So the frames saved are the strobes, in order, and the
strobes of a burst (`sync.decode`) say which frames are its own. When the
frames saved and the strobes differ in number, no frame can be placed, and
nothing is written.

The files, for the sync file `m442_e1_2026-12-18_14-02-11.h5`:

    m442_e1_2026-12-18_14-02-11_burst000.mp4    (`sync_block` 0)
    m442_e1_2026-12-18_14-02-11_burst001.mp4
    m442_e1_2026-12-18_14-02-11_camera.json

The videos are H.264 (`yuv420p`, `CRF`, `PRESET`) and 8 bit. Images of more
bits lose their lowest ones (`to_8bit`), a fixed shift, so brightness
compares across frames and videos. An odd width or height loses its last
column or row, since H.264 needs even ones. Each video plays at the frame
rate of its burst.

```python
raw = camera_folder(sync_path)
table = convert(sync_path, raw, sync_path.parent / "camera")
```
"""

from __future__ import annotations

import contextlib

from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

from .shared import atomic_write, read_json, write_json
from .sync import SyncBlock, decode
from .utils import Object, logger

# H.264 quality (lower is better; 18 is about as good as the eye can tell)
# and speed
CRF = 18
PRESET = "veryfast"

# The bits of an image when the sync file does not say (`camera_bit_depth`)
# and its type has more than 8: the Mako has 12
DEFAULT_BIT_DEPTH = 12


class CameraVideoError(RuntimeError):
    """The camera frames cannot be placed in the bursts of the sync file."""


def to_8bit(image: np.ndarray, bits: int) -> np.ndarray:
    """An image of `bits` bits as the videos have it (8 bits, lowest lost)."""
    if image.dtype == np.uint8:
        return image

    return (image >> max(bits - 8, 0)).clip(0, 255).astype(np.uint8)


def video_name(stem: str, sync_block: int) -> str:
    """The video of a burst: `<sync file name>_burst003.mp4`."""
    return f"{stem}_burst{sync_block:03d}.mp4"


def table_name(stem: str) -> str:
    """The table of a recording: `<sync file name>_camera.json`."""
    return f"{stem}_camera.json"


def convert(sync_path: Path, raw: Path, out: Path) -> Object:
    """
    Write the videos and the table of the camera frames in `raw` (the
    camera folder of the recording) into `out`, and return the table.

    Raises `CameraVideoError` (and writes nothing) when the frames saved and
    the camera strobes of the sync file differ in number. A burst whose
    camera frames and 2P frames differ still gets its video, and a `problem`
    in the table; so does a video that came out short.
    """
    sync_path, out = Path(sync_path), Path(out)
    decoded = decode(sync_path)
    bursts = sorted(decoded.blocks + decoded.fragments, key=lambda b: b.sync_block)
    fragments = {b.sync_block for b in decoded.fragments}

    with _frames(raw) as frames:
        if len(frames) != decoded.camera_strobes:
            raise CameraVideoError(
                f"{len(frames)} camera frames saved but {decoded.camera_strobes} "
                f"camera strobes in {sync_path.name}, so no frame can be placed"
            )

        bits = _bit_depth(sync_path, frames)
        periods = [b.frame_period_s for b in bursts if b.frame_period_s > 0]
        usual = float(np.median(periods)) if periods else 1.0
        rows = []

        for burst in bursts:
            row = _row(burst, burst.sync_block in fragments)

            if burst.camera_frames:
                name = video_name(sync_path.stem, burst.sync_block)
                first = int(burst.camera_first)
                indices = range(first, first + int(burst.camera_frames))
                fps = 1 / (burst.frame_period_s or usual)
                written = _write_video(out / name, frames, indices, fps, bits)
                row.update(video=name, video_frames=written, fps=round(fps, 4))
            problems = []

            if burst.camera_frames != burst.frame_count:
                problems.append(
                    f"{burst.frame_count} 2P frames but {burst.camera_frames} "
                    "camera frames"
                )

            if burst.camera_frames and row["video_frames"] != burst.camera_frames:
                problems.append(
                    f"the video has {row['video_frames']} frames, "
                    f"not {burst.camera_frames}"
                )

            if problems:
                row["problem"] = "; ".join(problems)

            rows.append(row)

        height, width = frames[0].shape[:2] if len(frames) else (0, 0)

    placed = sum(int(b.camera_frames or 0) for b in bursts)
    table = {
        "sync_file": sync_path.name,
        "raw_folder": Path(raw).name,
        "converted": datetime.now().isoformat(sep=" ", timespec="seconds"),
        "frames_saved": decoded.camera_strobes,
        "frames_outside_bursts": decoded.camera_strobes - placed,
        "bit_depth": bits,
        "size": [width, height],
        "video_size": [width - width % 2, height - height % 2],
        "codec": "libx264",
        "crf": CRF,
        "preset": PRESET,
        "bursts": rows,
    }
    table["ok"] = table["frames_outside_bursts"] == 0 and not any(
        "problem" in row for row in rows
    )
    write_json(out / table_name(sync_path.stem), table)
    logger.info(
        f"{sum('video' in row for row in rows)} videos of {sync_path.name} in "
        f"'{out}'" + ("" if table["ok"] else " (with problems, see the table)")
    )

    return table


def short_videos(table_path: Path) -> list[int]:
    """
    The bursts (`sync_block`) whose video lacks frames of the burst, by the
    table at `table_path`. Those frames are only in the raw ones then.
    """
    return [
        row["sync_block"]
        for row in read_json(table_path)["bursts"]
        if row["camera_frames"] and row.get("video_frames") != row["camera_frames"]
    ]


def _row(burst: SyncBlock, fragment: bool) -> Object:
    return {
        "sync_block": burst.sync_block,
        "fragment": fragment,
        "frames_2p": burst.frame_count,
        "camera_frames": int(burst.camera_frames or 0),
        "first_camera_frame": burst.camera_first,
        "video": None,
    }


def _bit_depth(sync_path: Path, frames) -> int:
    """How many bits the camera images have (8 for 8-bit images)."""
    if not len(frames) or frames[0].dtype == np.uint8:
        return 8

    with h5py.File(sync_path, "r") as f:
        return int(f.attrs.get("camera_bit_depth", DEFAULT_BIT_DEPTH))


def _write_video(path: Path, frames, indices, fps: float, bits: int) -> int:
    """Write frames `indices` as an MP4 at `fps`; how many frames it has."""
    import imageio_ffmpeg

    height, width = frames[indices[0]].shape[:2]
    height, width = height - height % 2, width - width % 2

    # Written under a hidden name and renamed once whole, so a video cut
    # short (the app closed, say) never looks finished
    with atomic_write(path) as hidden:
        writer = imageio_ffmpeg.write_frames(
            str(hidden),
            size=(width, height),
            fps=fps,
            codec="libx264",
            pix_fmt_in="gray",
            pix_fmt_out="yuv420p",
            quality=None,
            macro_block_size=1,
            output_params=["-crf", str(CRF), "-preset", PRESET, "-f", "mp4"],
        )
        writer.send(None)

        for index in indices:
            image = to_8bit(np.asarray(frames[index]), bits)[:height, :width]
            writer.send(np.ascontiguousarray(image).tobytes())

        writer.close()
        count, _ = imageio_ffmpeg.count_frames_and_secs(str(hidden))

    return int(count)


class _TiffFrames:
    """The frames of a raw file, a page each, in the order they were taken."""

    def __init__(self, path: Path):
        import tifffile

        self.tiff = tifffile.TiffFile(path)
        self.pages = self.tiff.pages

    def __len__(self) -> int:
        return len(self.pages)

    def __getitem__(self, index: int) -> np.ndarray:
        return self.pages[index].asarray()

    def close(self) -> None:
        self.tiff.close()


@contextlib.contextmanager
def _frames(raw: Path):
    """The frames of the raw file in `raw` (`app.camera.raw_file`), or none."""
    found = sorted(p for p in Path(raw).glob("*.tif") if not p.name.startswith("."))

    if len(found) > 1:
        raise CameraVideoError(f"More than one camera recording in '{raw}'")

    if not found:
        yield []
        return

    frames = _TiffFrames(found[0])

    try:
        yield frames
    finally:
        frames.close()
