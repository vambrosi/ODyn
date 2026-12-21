"""
The pupil camera, triggered by the 2P frame clock. It takes one frame for
each frame ScanImage takes, so frame `k` of an acquisition on video is frame
`k` of its TIFF.

Micro-Manager keeps the camera for setting it up (Live view, the ROI drawn
there, the exposure), and a recording borrows it from Start to Stop. `arm`
stops Live view, switches the camera to its trigger input (`TRIGGER`), and
starts an open-ended acquisition that saves every frame the trigger brings
into a raw folder (NDTiff, through Pycro-Manager). `stop` waits for the last
frames, ends the acquisition, and puts the camera back as it was, Live view
included. ODyn reads the ROI and the exposure and never changes them.

Micro-Manager has to run on the same computer, with Tools > Options > "Run
pycro-manager server on port 4827" checked.

No Qt in here: every call to Micro-Manager can block, so the recorder tab
runs `arm` and `stop` on a thread of its own. `SimulatedCamera` stands in for
it in tests and when the app runs without the rig.
"""

from __future__ import annotations

import threading
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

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

# The frame count an acquisition starts with. It runs until `stop`; this
# only bounds it (6 hours at 40 Hz)
MAX_FRAMES = 6 * 3600 * 40

# `stop` ends the acquisition once no frame came for this long, so frames
# still on their way are saved, and gives up waiting after the second
STOP_QUIET_S = 1.0
STOP_WAIT_S = 10.0

# How long `arm` waits for the camera to start, and Micro-Manager to stop
# streaming (Live view) before the properties can change
ARM_WAIT_S = 20.0
STREAM_STOP_S = 10.0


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
    them off the GUI thread; `frames_saved` can be read from any thread.
    `saves_frames` says whether frames end up in the folder given to `arm`
    (there is nothing to make videos of otherwise).
    """

    label: str
    saves_frames: bool

    def arm(self, folder: Path, name: str) -> CameraSettings:
        """Wait for triggers, saving frames in `folder` under `name`."""
        ...

    @property
    def frames_saved(self) -> int: ...

    def stop(self) -> int:
        """End the recording and put the camera back; the frames saved."""
        ...


class MicroManagerCamera:
    """
    The camera of the Micro-Manager running on this computer, through
    Pycro-Manager.

    ```python
    camera = MicroManagerCamera()
    folder = Path.home() / ".odyn/sync/20261218/m442/e1"
    settings = camera.arm(folder, "m442_e1_2026-12-18_14-02-11_camera")
    ...                       # ScanImage runs; camera.frames_saved counts
    frames = camera.stop()
    ```

    `arm` refuses (and changes nothing) when the camera lacks a property of
    `TRIGGER`, and puts everything back when anything after that fails.
    `show` opens the viewer of Pycro-Manager while recording.
    """

    label = "Micro-Manager camera"
    saves_frames = True

    def __init__(self, show: bool = True):
        self.show = show
        self._core: Any = None
        self._studio: Any = None
        self._device = ""
        self._acquisition: Any = None
        self._before: list[tuple[str, str]] = []  # the properties to put back
        self._roi: None | tuple[int, int, int, int] = None
        self._live = False  # Live view was on
        self._saved = 0
        self._lock = threading.Lock()

    @property
    def frames_saved(self) -> int:
        return self._saved

    def arm(self, folder: Path, name: str) -> CameraSettings:
        from pycromanager import Acquisition, Core, Studio, multi_d_acquisition_events

        self._core, self._studio = core, studio = Core(), Studio()
        self._device = device = core.get_camera_device()
        self._saved = 0
        _check_properties(core, device)

        self._live = _live_on(studio)
        _set_live(studio, False)

        try:
            _wait_stream_stopped(core)
            self._roi = roi = _roi(core)
            self._before = [
                (prop, core.get_property(device, prop)) for prop, _ in TRIGGER
            ]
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
            started = threading.Event()

            def on_started(event):
                started.set()
                return event

            def on_saved(axes, dataset):
                with self._lock:
                    self._saved += 1

            Path(folder).mkdir(parents=True, exist_ok=True)
            self._acquisition = Acquisition(
                directory=str(folder),
                name=name,
                show_display=self.show,
                post_camera_hook_fn=on_started,
                image_saved_fn=on_saved,
            )
            self._acquisition.acquire(
                multi_d_acquisition_events(
                    num_time_points=MAX_FRAMES, time_interval_s=0
                )
            )
            self._acquisition.mark_finished()

            if not started.wait(ARM_WAIT_S):
                raise CameraError(f"The camera did not start in {ARM_WAIT_S:g} s")

        except Exception:
            self._end_and_restore()
            raise

        return settings

    def stop(self) -> int:
        try:
            if self._acquisition is not None:
                _wait_quiet(lambda: self._saved)

        finally:
            self._end_and_restore()

        return self._saved

    def _end_and_restore(self) -> None:
        """
        End the acquisition if one runs, then put back the properties, the
        ROI and Live view. Every step is tried; the first failure is raised
        at the end.
        """
        acquisition, self._acquisition = self._acquisition, None
        core, studio = self._core, self._studio
        failures: list[Exception] = []

        def attempt(step) -> None:
            try:
                step()
            except Exception as error:
                failures.append(error)

        if acquisition is not None:
            attempt(acquisition.abort)
            attempt(acquisition.await_completion)

            # A viewer left open keeps the raw files open, and Windows does
            # not delete open files
            if self.show:
                attempt(lambda: _close_viewer(acquisition))

        if core is not None:
            if self._before:
                attempt(lambda: _stop_stream(core))
                attempt(lambda: _apply(core, self._device, self._before))

            if self._roi is not None:
                attempt(lambda: _keep_roi(core, self._roi))

        if studio is not None and self._live:
            attempt(lambda: _set_live(studio, True))

        self._before, self._roi = [], None

        if failures:
            raise CameraError(
                f"Could not put the camera back as it was: {failures[0]}"
            ) from failures[0]


class SimulatedCamera:
    """
    A stand-in for the camera that counts frames at `rate` from `arm` to
    `stop` and saves none. For the tests and the app run without the rig.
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


def _close_viewer(acquisition) -> None:
    viewer = acquisition.get_viewer()

    if viewer is not None:
        viewer.close()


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


def _wait_stream_stopped(core) -> None:
    """Wait for Live view to stop streaming (the trigger changes only then)."""
    waited = 0.0

    while core.is_sequence_running():
        if waited > STREAM_STOP_S:
            raise CameraError("The camera did not stop streaming (Live view on?)")

        time.sleep(0.05)
        waited += 0.05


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
