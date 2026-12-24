"""
The pupil camera, triggered by the 2P frame clock. It takes one frame for
each frame ScanImage takes, so frame `k` of an acquisition on video is frame
`k` of its TIFF.

ODyn runs the camera itself, through the core of Micro-Manager loaded in
this process (pymmcore-plus) with the configuration of the rig
(`settings.json` in `~/.odyn`, see `camera_settings`). Micro-Manager itself
must be closed meanwhile: only one program can have the camera.

Two ways of running it:
- Live (`start_live`): the camera runs free, for setting it up, and
  `live_frame` is the newest frame. Nothing is saved.
- Recording (`arm` and `stop`): the camera waits for the frame clock, with
  the ROI and the exposure asked (`roi`, `exposure_ms`), in a continuous
  sequence, which takes a frame at each trigger until it is stopped, however
  long the gaps between acquisitions. A thread of its own takes each frame
  out of the buffer as it comes and appends it to the raw file
  (`raw_file`). `stop` waits for the last frames, ends the sequence, and
  puts the camera back to free run on the whole sensor.

Of the trigger, only TriggerMode changes (Off for Live, On to record): the
rest is checked (`TRIGGER`), not set, so the camera keeps its own settings.

No Qt in here: `arm` and `stop` block, so the recorder tab runs them on a
thread of its own. `SimulatedCamera` stands in for the camera in tests and
when the app runs without the rig.
"""

from __future__ import annotations

import os
import threading
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..shared import read_json, write_json
from ..utils import logger

# How the camera must be set to follow the frame clock, as Micro-Manager
# names its properties (Allied Vision Mako through the AlliedVisionCamera
# adapter). `Timed` exposes for the exposure asked from each rising edge; the
# frame clock is high for the whole frame, so an exposure as long as the
# pulse would miss the next trigger.
TRIGGER = (
    ("TriggerSelector", "FrameStart"),
    ("TriggerSource", "Line1"),
    ("TriggerActivation", "RisingEdge"),
    ("ExposureMode", "Timed"),
)
TRIGGER_MODE = "TriggerMode"  # On to record, Off for Live

# `stop` ends the sequence once no frame came for this long, so frames still
# on their way are saved, and gives up waiting after the second
STOP_QUIET_S = 1.0
STOP_WAIT_S = 10.0

# How long a sequence may take to start or to stop
SEQUENCE_WAIT_S = 10.0

# How pymmcore-plus is told which event library to use (see `open`)
SIGNALS_KEY = "PYMM_SIGNALS_BACKEND"

# How long the frame reader sleeps when the buffer is empty (a frame comes
# every 30-60 ms while ScanImage acquires)
POLL_S = 0.005

# The keys of `settings.json` (in `~/.odyn`) about the camera: the
# configuration file of Micro-Manager for the rig, the Micro-Manager folder
# with the camera adapter (found by pymmcore-plus when left out), and the
# exposure last used
SETTINGS_FILE = Path.home() / ".odyn" / "settings.json"
CONFIG_KEY = "camera_config"
FOLDER_KEY = "micromanager_folder"
EXPOSURE_KEY = "camera_exposure_ms"


class CameraError(RuntimeError):
    """The camera could not be opened, armed, stopped, or put back."""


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
    A camera to set up in Live and record with. `open`, `close`, `arm` and
    `stop` can block, so call them off the GUI thread; the rest answer at
    once, and `frames_saved` and `latest_frame` can be read from any thread.
    `saves_frames` says whether frames end up in the folder given to `arm`
    (there is nothing to make videos of otherwise). `roi` (`None`, the
    whole sensor) and `exposure_ms` are what the next recording uses.
    """

    label: str
    saves_frames: bool
    roi: None | tuple[int, int, int, int]
    exposure_ms: None | float

    def open(self) -> None: ...

    def close(self) -> None: ...

    def start_live(self) -> None: ...

    def stop_live(self) -> None: ...

    @property
    def live(self) -> bool: ...

    def live_frame(self) -> None | np.ndarray:
        """The newest frame of Live, if any yet."""
        ...

    @property
    def recording(self) -> bool: ...

    @property
    def bit_depth(self) -> int: ...

    def set_exposure(self, exposure_ms: float) -> None:
        """Use `exposure_ms` from now on (in Live too), and next time."""
        ...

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


def camera_settings(path: Path = SETTINGS_FILE) -> dict[str, Any]:
    """The camera keys of `settings.json`, those set (none without a file)."""
    loaded = read_json(path) if Path(path).is_file() else {}
    loaded = loaded if isinstance(loaded, dict) else {}

    return {
        key: loaded[key]
        for key in (CONFIG_KEY, FOLDER_KEY, EXPOSURE_KEY)
        if loaded.get(key) not in (None, "")
    }


def save_exposure(exposure_ms: float, path: Path = SETTINGS_FILE) -> None:
    """Keep the exposure for next time, with the rest of `settings.json`."""
    loaded = read_json(path) if Path(path).is_file() else {}
    loaded = loaded if isinstance(loaded, dict) else {}
    write_json(path, {**loaded, EXPOSURE_KEY: float(exposure_ms)})


class MicroManagerCamera:
    """
    The camera of the rig, through the Micro-Manager core (pymmcore-plus).

    ```python
    camera = MicroManagerCamera(Path("C:/rig/Mako319B.cfg"))
    camera.start_live()
    frame = camera.live_frame()       # the newest, again and again
    camera.roi, camera.exposure_ms = (600, 400, 400, 300), 10.0
    settings = camera.arm(folder, "m442_e1_2026-12-18_14-02-11")
    ...                               # ScanImage runs; frames_saved counts
    frames = camera.stop()
    camera.close()
    ```

    The configuration is loaded at the first call that needs the camera
    (`open`). `roi` is `None` for the whole sensor; `exposure_ms` `None`
    keeps the exposure the camera has. With `settings`, `set_exposure`
    keeps the exposure there for next time (see `camera_settings`).
    """

    label = "Micro-Manager camera"
    saves_frames = True

    def __init__(
        self,
        config: Path,
        micromanager: None | Path = None,
        settings: None | Path = None,
    ):
        self.config = Path(config)
        self.micromanager = micromanager
        self.settings = settings
        self.roi: None | tuple[int, int, int, int] = None
        self.exposure_ms: None | float = None
        self._core: Any = None
        self._device = ""
        self._saved = 0
        self._latest: None | np.ndarray = None
        self._reader: None | threading.Thread = None
        self._ending = threading.Event()  # set: empty the buffer, then end
        self._failure: None | Exception = None  # what stopped the reader
        self._opening = threading.Lock()  # one core, whoever opens first

    @property
    def frames_saved(self) -> int:
        return self._saved

    @property
    def latest_frame(self) -> None | np.ndarray:
        return self._latest

    @property
    def recording(self) -> bool:
        return self._reader is not None

    @property
    def bit_depth(self) -> int:
        return 8 if self._core is None else int(self._core.getImageBitDepth())

    # ------------------------------------------------------------------- #
    # The camera
    # ------------------------------------------------------------------- #

    def open(self) -> None:
        """
        Load the configuration, unless done already, and check that the
        camera can follow the frame clock (`TRIGGER`). Two threads opening at
        once (the window and a Start, say) get the same core.
        """
        with self._opening:
            if self._core is None:
                self._open()

    def _open(self) -> None:
        # Its events through psygnal: with a Qt app running, pymmcore-plus
        # would use Qt for them, through qtpy, which ODyn does not need
        os.environ.setdefault(SIGNALS_KEY, "psygnal")

        from pymmcore_plus import CMMCorePlus

        folder = None if self.micromanager is None else str(self.micromanager)
        core = CMMCorePlus(mm_path=folder)

        try:
            core.loadSystemConfiguration(str(self.config))
        except Exception as error:
            raise CameraError(
                f"Could not open the camera with '{self.config}' (is "
                f"Micro-Manager open? only one program can have it): {error}"
            ) from error

        try:
            _check_trigger(core, core.getCameraDevice())
        except CameraError:
            core.unloadAllDevices()
            raise

        self._core, self._device = core, core.getCameraDevice()

    def close(self) -> None:
        """Let the camera go (stopping Live), for another program to use."""
        if self._core is None:
            return

        if self.recording:
            self.stop()

        self.stop_live()
        self._core.unloadAllDevices()
        self._core = None

    # ------------------------------------------------------------------- #
    # Live
    # ------------------------------------------------------------------- #

    def start_live(self) -> None:
        """Run the camera free on the whole sensor, at the exposure asked."""
        self.open()
        core = self._core

        if self.recording or core.isSequenceRunning():
            return

        self._set_up(trigger="Off", roi=None)
        core.startContinuousSequenceAcquisition(0)

    def stop_live(self) -> None:
        if self._core is not None and not self.recording:
            _stop_sequence(self._core)

    def set_exposure(self, exposure_ms: float) -> None:
        self.exposure_ms = float(exposure_ms)

        if self.settings is not None:
            save_exposure(self.exposure_ms, self.settings)

        # The camera takes a new exposure only while it is not streaming
        if self.live:
            self.stop_live()
            self.start_live()

    @property
    def live(self) -> bool:
        core = self._core

        return core is not None and not self.recording and core.isSequenceRunning()

    def live_frame(self) -> None | np.ndarray:
        """The newest frame of Live (none before the first)."""
        core = self._core

        if core is None or core.getRemainingImageCount() == 0:
            return self._latest

        self._latest = core.getLastImage()

        return self._latest

    # ------------------------------------------------------------------- #
    # Recording
    # ------------------------------------------------------------------- #

    def arm(self, folder: Path, name: str) -> CameraSettings:
        self.open()
        core = self._core
        self._saved, self._latest, self._failure = 0, None, None
        self._ending.clear()

        try:
            _stop_sequence(core)
            self._set_up(trigger="On", roi=self.roi)
            x, y, width, height = (int(v) for v in core.getROI())
            settings = CameraSettings(
                device=str(self._device),
                roi=(x, y, width, height),
                exposure_ms=float(core.getExposure()),
                bit_depth=int(core.getImageBitDepth()),
            )
            Path(folder).mkdir(parents=True, exist_ok=True)
            core.initializeCircularBuffer()
            core.startContinuousSequenceAcquisition(0)
            _wait_until(core.isSequenceRunning, "did not start")

            self._reader = threading.Thread(
                target=self._read,
                args=(raw_file(folder, name),),
                name="camera frames",
                daemon=True,
            )
            self._reader.start()

        except Exception:
            self._end()
            raise

        return settings

    def stop(self) -> int:
        try:
            if self._reader is not None:
                _wait_quiet(lambda: self._saved)

        finally:
            self._end()

        return self._saved

    def _set_up(self, *, trigger: str, roi) -> None:
        """Set the trigger mode, ROI (`None`, whole sensor) and exposure."""
        core = self._core
        core.setProperty(self._device, TRIGGER_MODE, trigger)

        if roi is None:
            core.clearROI()
        else:
            core.setROI(*roi)

        if self.exposure_ms is not None:
            core.setExposure(float(self.exposure_ms))

    def _read(self, path: Path) -> None:
        """
        Take every frame out of the buffer and append it to `path`, until the
        sequence stops and the buffer is empty.
        """
        import tifffile

        core = self._core

        try:
            with tifffile.TiffWriter(path, bigtiff=True) as tiff:
                while True:
                    if core.getRemainingImageCount() > 0:
                        frame = core.popNextImage()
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

    def _end(self) -> None:
        """
        End the sequence and save the frames left in the buffer, then put
        the camera back to free run on the whole sensor. Every step is
        tried; the first failure is raised at the end, a failure of the
        frame reader among them.
        """
        core = self._core
        failures: list[Exception] = []

        def attempt(step) -> None:
            try:
                step()
            except Exception as error:
                failures.append(error)

        attempt(lambda: _stop_sequence(core))

        if self._reader is not None:
            self._ending.set()
            self._reader.join()
            self._reader = None

            if self._failure is not None:
                failures.append(self._failure)

            if core.isBufferOverflowed():
                failures.append(CameraError("Frames were lost (buffer full)"))

        attempt(lambda: self._set_up(trigger="Off", roi=None))

        if failures:
            raise CameraError(
                f"Could not end the recording cleanly: {failures[0]}"
            ) from failures[0]


class SimulatedCamera:
    """
    A stand-in for the camera: a gradient that moves with the frames, in
    Live and while recording (`rate` frames a second), on a 400 x 300 sensor.
    It saves none. For the tests and the app run without the rig.
    """

    label = "simulated camera"
    saves_frames = False
    bit_depth = 8
    SENSOR = (400, 300)  # width, height

    def __init__(self, rate: float = 19.0):
        self.rate = rate
        self.roi: None | tuple[int, int, int, int] = None
        self.exposure_ms: None | float = 10.0
        self.opened = False
        self._started: None | float = None  # recording since
        self._live_since: None | float = None
        self._stopped_at = 0

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.stop_live()
        self.opened = False

    def start_live(self) -> None:
        self.open()

        if self._started is None:
            self._live_since = time.monotonic()

    def stop_live(self) -> None:
        self._live_since = None

    @property
    def live(self) -> bool:
        return self._live_since is not None

    def set_exposure(self, exposure_ms: float) -> None:
        self.exposure_ms = float(exposure_ms)

    def live_frame(self) -> None | np.ndarray:
        if self._live_since is None:
            return None

        return self._gradient(self.SENSOR, time.monotonic() - self._live_since)

    @property
    def recording(self) -> bool:
        return self._started is not None

    @property
    def frames_saved(self) -> int:
        if self._started is None:
            return self._stopped_at

        return int((time.monotonic() - self._started) * self.rate)

    @property
    def latest_frame(self) -> None | np.ndarray:
        if self._started is None or not self.frames_saved:
            return None

        size = self.SENSOR if self.roi is None else self.roi[2:]

        return self._gradient(size, self.frames_saved / self.rate)

    def arm(self, folder: Path, name: str) -> CameraSettings:
        self.stop_live()
        Path(folder).mkdir(parents=True, exist_ok=True)
        self._started = time.monotonic()
        roi = self.roi or (0, 0, *self.SENSOR)

        return CameraSettings("simulated", roi, self.exposure_ms or 10.0, 8)

    def stop(self) -> int:
        self._stopped_at = self.frames_saved
        self._started = None

        return self._stopped_at

    def _gradient(self, size, seconds: float) -> np.ndarray:
        width, height = size
        columns = np.arange(width) + int(seconds * self.rate) * 4

        return np.tile((columns % 256).astype(np.uint8), (height, 1))


def _check_trigger(core, device: str) -> None:
    """
    Refuse a camera not set to follow the frame clock (`TRIGGER`), or that
    cannot switch its trigger, saying what to change.
    """
    names = set(core.getDevicePropertyNames(device))
    missing = [name for name, _ in TRIGGER if name not in names]

    if TRIGGER_MODE not in names:
        missing.append(TRIGGER_MODE)

    if missing:
        raise CameraError(
            f"Camera '{device}' has no property {', '.join(missing)} "
            f"(it has {', '.join(sorted(names))})"
        )

    wrong = [
        f"{name} is {core.getProperty(device, name)}, not {value}"
        for name, value in TRIGGER
        if core.getProperty(device, name) != value
    ]

    if wrong:
        raise CameraError(
            f"Camera '{device}' is not set for the frame clock: "
            f"{'; '.join(wrong)} (set it in Micro-Manager or Vimba X)"
        )


def _wait_until(condition, what: str) -> None:
    waited = 0.0

    while not condition():
        if waited > SEQUENCE_WAIT_S:
            raise CameraError(f"The camera {what} in {SEQUENCE_WAIT_S:g} s")

        time.sleep(0.05)
        waited += 0.05


def _stop_sequence(core) -> None:
    if core.isSequenceRunning():
        core.stopSequenceAcquisition()
        _wait_until(lambda: not core.isSequenceRunning(), "did not stop")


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
