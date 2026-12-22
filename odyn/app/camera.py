"""
The pupil camera, triggered by the 2P frame clock. It takes one frame for
each frame ScanImage takes, so frame `k` of an acquisition on video is frame
`k` of its TIFF.

Micro-Manager keeps the camera for setting it up (Live view, the ROI drawn
there, the exposure), and a recording borrows it from Start to Stop. `arm`
stops Live view, switches the camera to its trigger input (`TRIGGER`), and
starts a continuous sequence, which takes a frame at each trigger until it
is stopped, however long the gaps between acquisitions. A thread of its own
takes each frame out of the Micro-Manager buffer as it comes and appends it
to the raw file, `<folder>/<name>.tif`. `stop` waits for the last frames,
ends the sequence, and puts the camera back as it was, Live view included.
ODyn reads the ROI and the exposure and never changes them.

Micro-Manager has to run on the same computer, with Tools > Options > "Run
pycro-manager server on port 4827" checked (ODyn talks to it through
Pycro-Manager).

No Qt in here: every call to Micro-Manager can block, so the recorder tab
runs `arm` and `stop` on a thread of its own, and shows `latest_frame`.
`SimulatedCamera` stands in for it in tests and when the app runs without
the rig.
"""

from __future__ import annotations

import threading
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..utils import logger

# The camera properties a triggered recording sets, in this order, as the
# Device Property Browser of Micro-Manager names them (Allied Vision Mako
# through the AlliedVisionCamera adapter). `Timed` exposes for the time set in
# Micro-Manager from each rising edge; the frame clock is high for the whole
# frame, so an exposure as long as the pulse would miss the next trigger.
TRIGGER = (
    ("TriggerSelector", "FrameStart"),
    ("TriggerSource", "Line1"),
    ("TriggerActivation", "RisingEdge"),
    ("ExposureMode", "Timed"),
    ("TriggerMode", "On"),  # last, once the rest is in place
)

# `stop` ends the sequence once no frame came for this long, so frames still
# on their way are saved, and gives up waiting after the second
STOP_QUIET_S = 1.0
STOP_WAIT_S = 10.0

# How long `arm` waits for the sequence to run, and for Live view to stop
# streaming before the properties can change
ARM_WAIT_S = 10.0
STREAM_STOP_S = 10.0

# How long the frame reader sleeps when the buffer is empty (a frame comes
# every 30-60 ms while ScanImage acquires)
POLL_S = 0.005


class CameraError(RuntimeError):
    """The camera could not be armed, stopped, or put back as it was."""


@dataclass(frozen=True)
class CameraSettings:
    """What a recording ran with, as `arm` found it."""

    device: str
    roi: tuple[int, int, int, int]  # x, y, width, height (pixels)
    exposure_ms: float
    bit_depth: int

    def attributes(self) -> dict[str, Any]:
        """The root attributes the sync file keeps of them."""
        return {
            "camera_device": self.device,
            "camera_roi": list(self.roi),
            "camera_exposure_ms": self.exposure_ms,
            "camera_bit_depth": self.bit_depth,
            "camera_trigger": "/".join(value for _, value in TRIGGER[:3]),
        }


class Camera(Protocol):
    """
    A camera a recording can arm and stop. `arm` and `stop` block, so call
    them off the GUI thread; `frames_saved` and `latest_frame` can be read
    from any thread. `saves_frames` says whether frames end up in the folder
    given to `arm` (there is nothing to make videos of otherwise).
    """

    label: str
    saves_frames: bool

    def arm(self, folder: Path, name: str) -> CameraSettings:
        """Wait for triggers, saving frames in `folder` under `name`."""
        ...

    @property
    def frames_saved(self) -> int: ...

    @property
    def latest_frame(self) -> None | np.ndarray:
        """The last frame taken (rows x columns), if any yet."""
        ...

    def stop(self) -> int:
        """End the recording and put the camera back; the frames saved."""
        ...


def raw_file(folder: Path, name: str) -> Path:
    """The raw frames of a recording: a TIFF page each, in the order taken."""
    return Path(folder) / f"{name}.tif"


class MicroManagerCamera:
    """
    The camera of the Micro-Manager running on this computer, through
    Pycro-Manager.

    ```python
    camera = MicroManagerCamera()
    folder = Path.home() / ".odyn/sync/20261218/m442/e1/m442_e1_..._camera"
    settings = camera.arm(folder, "m442_e1_2026-12-18_14-02-11")
    ...                       # ScanImage runs; camera.frames_saved counts
    frames = camera.stop()
    ```

    `arm` refuses (and changes nothing) when the camera lacks a property of
    `TRIGGER`, and puts everything back when anything after that fails.
    """

    label = "Micro-Manager camera"
    saves_frames = True

    def __init__(self):
        self._device = ""
        self._before: list[tuple[str, str]] = []  # the properties to put back
        self._roi: None | tuple[int, int, int, int] = None
        self._live = False  # Live view was on
        self._saved = 0
        self._latest: None | np.ndarray = None
        self._reader: None | threading.Thread = None
        self._ending = threading.Event()  # stopped, so empty the buffer and end
        self._failure: None | Exception = None  # what stopped the reader

    @property
    def frames_saved(self) -> int:
        return self._saved

    @property
    def latest_frame(self) -> None | np.ndarray:
        return self._latest

    def arm(self, folder: Path, name: str) -> CameraSettings:
        core, studio = _connect()
        self._device = device = core.get_camera_device()
        self._saved, self._latest, self._failure = 0, None, None
        self._ending.clear()
        _check_properties(core, device)

        self._live = _live_on(studio)
        _set_live(studio, False)

        try:
            _wait_stream_stopped(core)
            self._roi = roi = _roi(core)
            self._before = [(p, core.get_property(device, p)) for p, _ in TRIGGER]
            _apply(core, device, TRIGGER)

            # Some cameras reset the ROI when their trigger changes
            _keep_roi(core, roi)

            if _roi(core) != roi:
                raise CameraError(f"The camera would not keep the ROI {roi}")

            settings = CameraSettings(
                device=str(device),
                roi=roi,
                exposure_ms=float(core.get_exposure()),
                bit_depth=int(core.get_image_bit_depth()),
            )
            Path(folder).mkdir(parents=True, exist_ok=True)
            core.initialize_circular_buffer()
            core.start_continuous_sequence_acquisition(0)
            _wait_until(core.is_sequence_running, ARM_WAIT_S, "did not start")

            self._reader = threading.Thread(
                target=self._read,
                args=(raw_file(folder, name),),
                name="camera frames",
                daemon=True,
            )
            self._reader.start()

        except Exception:
            self._end_and_restore()
            raise

        return settings

    def stop(self) -> int:
        try:
            if self._reader is not None:
                _wait_quiet(lambda: self._saved)

        finally:
            self._end_and_restore()

        return self._saved

    def _read(self, path: Path) -> None:
        """
        Take every frame out of the Micro-Manager buffer and append it to
        `path`, until the sequence stops and the buffer is empty.
        """
        import tifffile

        core, _ = _connect()  # each thread its own connection

        try:
            with tifffile.TiffWriter(path, bigtiff=True) as tiff:
                while True:
                    if core.get_remaining_image_count() > 0:
                        frame = _frame(core.pop_next_tagged_image())
                        tiff.write(frame, contiguous=False)
                        self._latest = frame
                        self._saved += 1

                    elif self._ending.is_set():
                        return

                    else:
                        time.sleep(POLL_S)

        except Exception as error:
            logger.exception("The camera frames stopped being saved")
            self._failure = error

    def _end_and_restore(self) -> None:
        """
        End the sequence and save the frames left in the buffer, then put
        back the properties, the ROI and Live view. Every step is tried; the
        first failure is raised at the end, a failure of the frame reader
        among them.
        """
        core, studio = _connect()
        failures: list[Exception] = []

        def attempt(step) -> None:
            try:
                step()
            except Exception as error:
                failures.append(error)

        attempt(lambda: _stop_stream(core))

        if self._reader is not None:
            self._ending.set()
            self._reader.join()
            self._reader = None

            if self._failure is not None:
                failures.append(self._failure)

            if core.is_buffer_overflowed():
                failures.append(CameraError("Frames were lost (buffer full)"))

        if self._before:
            attempt(lambda: _apply(core, self._device, self._before))

        if self._roi is not None:
            attempt(lambda: _keep_roi(core, self._roi))

        if self._live:
            attempt(lambda: _set_live(studio, True))

        self._before, self._roi = [], None

        if failures:
            raise CameraError(
                f"Could not end the recording cleanly: {failures[0]}"
            ) from failures[0]


class SimulatedCamera:
    """
    A stand-in for the camera that counts frames at `rate` from `arm` to
    `stop`, with a moving gradient as the latest one, and saves none. For
    the tests and the app run without the rig.
    """

    label = "simulated camera"
    saves_frames = False

    def __init__(self, rate: float = 19.0):
        self.rate = rate
        self._started: None | float = None
        self._stopped_at = 0

    @property
    def frames_saved(self) -> int:
        if self._started is None:
            return self._stopped_at

        return int((time.monotonic() - self._started) * self.rate)

    @property
    def latest_frame(self) -> None | np.ndarray:
        if self._started is None or not self.frames_saved:
            return None

        columns = np.arange(400) + self.frames_saved * 4

        return np.tile((columns % 256).astype(np.uint8), (300, 1))

    def arm(self, folder: Path, name: str) -> CameraSettings:
        Path(folder).mkdir(parents=True, exist_ok=True)
        self._started = time.monotonic()

        return CameraSettings(
            device="simulated", roi=(0, 0, 400, 300), exposure_ms=10.0, bit_depth=8
        )

    def stop(self) -> int:
        self._stopped_at = self.frames_saved
        self._started = None

        return self._stopped_at


# --------------------------------------------------------------------------- #
# Micro-Manager, through Pycro-Manager (which turns its Java method names
# into Python ones, getCameraDevice into get_camera_device)
# --------------------------------------------------------------------------- #


def _connect():
    """
    Micro-Manager (its core, and its app for Live view), for the calling
    thread: a connection is only used on the thread that made it.
    """
    from pycromanager import Core, Studio

    return Core(), Studio()


def _frame(tagged) -> np.ndarray:
    """A frame of the buffer, as rows x columns of unsigned integers."""
    pixels = np.asarray(tagged.pix)

    # Java has no unsigned types, so 8 and 16-bit pixels can arrive signed
    if pixels.dtype.kind == "i":
        pixels = pixels.view(f"u{pixels.dtype.itemsize}")

    return pixels.reshape(int(tagged.tags["Height"]), int(tagged.tags["Width"]))


def _check_properties(core, device: str) -> None:
    """
    Refuse a camera without one of the `TRIGGER` properties, naming the ones
    it has.
    """
    missing = [name for name, _ in TRIGGER if not core.has_property(device, name)]

    if missing:
        names = core.get_device_property_names(device)
        found = [names.get(i) for i in range(names.size())]
        raise CameraError(
            f"Camera '{device}' has no property {', '.join(missing)} "
            f"(it has {', '.join(found)})"
        )


def _apply(core, device: str, settings) -> None:
    for name, value in settings:
        core.set_property(device, name, value)

    core.update_system_state_cache()


def _roi(core) -> tuple[int, int, int, int]:
    """The ROI drawn in Micro-Manager, as `(x, y, width, height)`."""
    rect = core.get_roi()

    try:
        return tuple(int(getattr(rect, side)) for side in ("x", "y", "width", "height"))
    except (AttributeError, TypeError):
        sides = (rect.get_x, rect.get_y, rect.get_width, rect.get_height)
        return tuple(int(side()) for side in sides)


def _keep_roi(core, roi: tuple[int, int, int, int]) -> None:
    if _roi(core) != roi:
        core.set_roi(*roi)


def _live_on(studio) -> bool:
    live = studio.live()

    try:
        return bool(live.get_is_live_mode_on())
    except AttributeError:
        return bool(live.is_live_mode_on())


def _set_live(studio, on: bool) -> None:
    live = studio.live()

    # setLiveModeOn in newer Micro-Manager 2.0 builds, setLiveMode in older
    try:
        live.set_live_mode_on(on)
    except AttributeError:
        live.set_live_mode(on)


def _wait_until(condition, wait_s: float, what: str) -> None:
    waited = 0.0

    while not condition():
        if waited > wait_s:
            raise CameraError(f"The camera {what} in {wait_s:g} s")

        time.sleep(0.05)
        waited += 0.05


def _wait_stream_stopped(core) -> None:
    """Wait for Live view to stop streaming (the trigger changes only then)."""
    _wait_until(
        lambda: not core.is_sequence_running(),
        STREAM_STOP_S,
        "did not stop streaming (Live view on?)",
    )


def _stop_stream(core) -> None:
    if core.is_sequence_running():
        core.stop_sequence_acquisition()
        _wait_stream_stopped(core)


def _wait_quiet(count) -> None:
    """
    Wait until `count()` stopped changing for `STOP_QUIET_S`, or for
    `STOP_WAIT_S` at most.
    """
    start = last_change = time.monotonic()
    last = count()

    while time.monotonic() - last_change < STOP_QUIET_S:
        if time.monotonic() - start > STOP_WAIT_S:
            return

        time.sleep(0.05)

        if count() != last:
            last, last_change = count(), time.monotonic()
