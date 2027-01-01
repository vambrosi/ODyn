"""
The line phase of bidirectional scanning: the lines scanned one way can sit a
few pixels across from those scanned the other way, which leaves a comb on
every edge when ScanImage did not correct it while recording. It is the same
for every frame of a session, and motion correction cannot take it away (it
moves whole frames), so it is fixed on the raw frames before anything else
reads them.

`line_offset` measures it on a mean image: how far to move the odd lines (the
2nd, 4th, ... of the frame) to the right to match the even lines around them
(negative: to the left). `fix_lines` moves them by that much, to the fraction
of a pixel (cubic interpolation), leaving the even lines as they are.
`write_fixed` writes a fixed copy of the frames of a TIFF, a page a frame, for
caiman to read.

**USAGE**
```python
offset, gain = line_offset(frames.mean(axis=0))
fixed = fix_lines(frames, offset)
```
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from scipy import ndimage

# Offsets smaller than this (pixels) are not corrected: the comb does not
# show, and moving the lines would only blur them a little. Nor are those
# that improve the match less than `GAIN_MIN` (see `line_offset`): frames
# with nothing sharp in them (noise, the PMT off) give any offset
LIMIT_PX = 1.0
GAIN_MIN = 0.005

# How many acquisitions of a group it is measured on (spread over it), and
# how many frames of each (spread over the acquisition) make the mean image
ACQS = 16
FRAMES = 100

MAX_OFFSET_PX = 10.0  # each way
STEP_PX = 0.25  # between the offsets tried
MARGIN_PX = 16  # columns left out at each side, where moved lines run out

# A copy is written this many frames at a time
CHUNK_FRAMES = 500

# Past this, tifffile must write a BigTIFF (see `groups.BIGTIFF_BYTES`)
BIGTIFF_BYTES = 2**32 - 2**25


def line_offset(image: np.ndarray) -> tuple[float, float]:
    """
    The offset of the odd lines of `image` (see above), and how much better
    they match the even lines around them once moved by it (the correlation
    at the offset less the one at 0). A gain of 0.01 or less is a comb too
    small to see.
    """
    image = np.asarray(image, np.float64)

    if image.ndim != 2 or image.shape[0] < 4 or image.shape[1] < 8:
        raise ValueError(f"Expected an image of 4 lines or more, got {image.shape}.")

    odd, even = image[1::2], image[0::2]
    rows = min(len(odd), len(even) - 1)
    around = 0.5 * (even[:rows] + even[1 : rows + 1])
    margin = min(MARGIN_PX, image.shape[1] // 8)
    columns = slice(margin, image.shape[1] - margin)
    target = around[:, columns].ravel()

    def match(offset: float) -> float:
        moved = ndimage.shift(odd[:rows], (0, offset), order=1, mode="nearest")
        score = np.corrcoef(moved[:, columns].ravel(), target)[0, 1]
        return float(score) if np.isfinite(score) else -1.0

    offsets = np.arange(-MAX_OFFSET_PX, MAX_OFFSET_PX + STEP_PX / 2, STEP_PX)
    scores = np.array([match(offset) for offset in offsets])
    best = int(np.argmax(scores))
    offset = float(offsets[best])

    # Between the offsets tried: the top of the parabola through the best three
    if 0 < best < len(offsets) - 1:
        left, middle, right = scores[best - 1 : best + 2]
        curve = left - 2 * middle + right

        if curve < 0:
            offset += STEP_PX * 0.5 * (left - right) / curve

    return offset, float(scores[best] - match(0.0))


def fix_lines(frames: np.ndarray, offset: float) -> np.ndarray:
    """
    `frames` (one frame, or `(frames, height, width)`) with the odd lines
    moved `offset` pixels to the right, as float32; the same array when
    `offset` is 0.
    """
    if not offset:
        return frames

    fixed = np.array(frames, np.float32)
    odd = fixed[..., 1::2, :]
    shift = (0,) * (odd.ndim - 1) + (offset,)
    fixed[..., 1::2, :] = ndimage.shift(odd, shift, order=3, mode="nearest")

    return fixed


def write_fixed(
    source: Path | tifffile.TiffFile,
    target: Path,
    offset: float,
    first: int = 0,
    frames: None | int = None,
) -> Path:
    """
    Write to `target` the frames of the TIFF `source` (a path, or the file
    open: finding a frame means reading every frame header before it), the
    `frames` of them from `first` (every one by default), with the odd lines
    moved by `offset` (see `fix_lines`). A page a frame, in the type of the
    source, rounded and held to its range. Reads and writes `CHUNK_FRAMES`
    frames at a time, as a long acquisition does not fit in memory as
    float32. Returns `target`.
    """
    if not isinstance(source, tifffile.TiffFile):
        with tifffile.TiffFile(source) as tif:
            return write_fixed(tif, target, offset, first, frames)

    page = source.pages[0]
    dtype = np.dtype(page.dtype)
    found = len(source.pages)
    end = found if frames is None else first + frames

    if end > found:
        raise ValueError(
            f"'{source.filehandle.path}' has {found} frames, not the {end} wanted "
            "(a grab stopped early?)."
        )

    size = (end - first) * int(np.prod(page.shape)) * dtype.itemsize
    whole = np.iinfo(dtype) if dtype.kind in "iu" else None

    with tifffile.TiffWriter(target, bigtiff=size > BIGTIFF_BYTES) as out:
        for start in range(first, end, CHUNK_FRAMES):
            stop = min(start + CHUNK_FRAMES, end)
            chunk = source.asarray(key=range(start, stop)).reshape(-1, *page.shape[-2:])
            fixed = fix_lines(chunk, offset)

            if whole is not None and fixed is not chunk:
                fixed = np.clip(np.rint(fixed), whole.min, whole.max)

            for frame in np.asarray(fixed, dtype):
                out.write(frame, contiguous=True)

    return target
