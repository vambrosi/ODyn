"""
`odyn.app.camera`: the camera of the rig through the Micro-Manager core,
against a stand-in for pymmcore-plus: opened only when set for the frame
clock, Live on the whole sensor, and a recording with its ROI and exposure
that saves every frame and puts the camera back; the camera keys of
`settings.json`; and the simulated camera.
"""

import json
import sys
import threading
import time
import types

from collections import deque

import numpy as np
import pytest
import tifffile

from odyn.app import camera as camera_module
from odyn.app.camera import (
    CameraError,
    CameraSettings,
    MicroManagerCamera,
    SimulatedCamera,
    camera_settings,
    raw_file,
    save_exposure,
)

SENSOR = (16, 12)  # width, height
SET = {
    "TriggerSelector": "FrameStart",
    "TriggerSource": "Line1",
    "TriggerActivation": "RisingEdge",
    "ExposureMode": "Timed",
    "TriggerMode": "Off",
}


class Rig:
    """
    The camera and the core: properties, ROI, exposure, the sequence and
    the frames in its buffer, and a log of what was asked.
    """

    def __init__(self):
        self.properties = dict(SET)
        self.roi = (0, 0, *SENSOR)
        self.exposure = 20.0
        self.running = False
        self.starts = True  # a sequence asked for runs
        self.loads = True  # the configuration loads (Micro-Manager closed)
        self.buffer = deque()
        self.lock = threading.Lock()
        self.taken = 0
        self.log = []
        self.unloaded = False

    def trigger(self, count):
        """`count` frames come, frame `i` all `i`, the size of the ROI."""
        for _ in range(count):
            with self.lock:
                width, height = self.roi[2:]
                self.buffer.append(np.full((height, width), self.taken % 256, np.uint8))
                self.taken += 1


class Core:
    def __init__(self, rig, mm_path=None):
        self.rig = rig
        rig.log.append(("core", mm_path))

    def loadSystemConfiguration(self, path):
        if not self.rig.loads:
            raise RuntimeError("Error in device DEV_000F315D61F4: in use")

        self.rig.log.append(("load", path))

    def unloadAllDevices(self):
        self.rig.unloaded = True

    def getCameraDevice(self):
        return "Mako"

    def getDevicePropertyNames(self, device):
        return tuple(self.rig.properties)

    def getProperty(self, device, name):
        return self.rig.properties[name]

    def setProperty(self, device, name, value):
        assert not self.rig.running, "set while running"
        self.rig.log.append(("set", name, value))
        self.rig.properties[name] = value

    def clearROI(self):
        self.rig.log.append(("roi", None))
        self.rig.roi = (0, 0, *SENSOR)

    def setROI(self, x, y, width, height):
        self.rig.log.append(("roi", (x, y, width, height)))
        self.rig.roi = (x, y, width - width % 4, height)  # the camera rounds

    def getROI(self):
        return list(self.rig.roi)

    def setExposure(self, ms):
        self.rig.log.append(("exposure", ms))
        self.rig.exposure = ms

    def getExposure(self):
        return self.rig.exposure

    def getImageBitDepth(self):
        return 8

    def initializeCircularBuffer(self):
        self.rig.buffer.clear()

    def startContinuousSequenceAcquisition(self, interval):
        self.rig.log.append(("start",))
        self.rig.running = self.rig.starts

    def stopSequenceAcquisition(self):
        self.rig.log.append(("stop",))
        self.rig.running = False

    def isSequenceRunning(self):
        return self.rig.running

    def getRemainingImageCount(self):
        with self.rig.lock:
            return len(self.rig.buffer)

    def popNextImage(self):
        with self.rig.lock:
            return self.rig.buffer.popleft()

    def getLastImage(self):
        with self.rig.lock:
            return self.rig.buffer[-1]

    def isBufferOverflowed(self):
        return False


@pytest.fixture
def rig(monkeypatch):
    """A stand-in pymmcore-plus on a `Rig`, and short waits."""
    rig = Rig()
    module = types.ModuleType("pymmcore_plus")
    module.CMMCorePlus = lambda mm_path=None: Core(rig, mm_path)
    monkeypatch.setitem(sys.modules, "pymmcore_plus", module)
    monkeypatch.setattr(camera_module, "STOP_QUIET_S", 0.05)
    monkeypatch.setattr(camera_module, "SEQUENCE_WAIT_S", 0.1)

    return rig


def settled(camera, count):
    """Wait for the camera to have saved `count` frames."""
    deadline = time.monotonic() + 5

    while camera.frames_saved < count:
        assert time.monotonic() < deadline, camera.frames_saved
        time.sleep(0.01)


def test_live_runs_the_camera_free_on_the_whole_sensor(rig, tmp_path):
    camera = MicroManagerCamera(tmp_path / "rig.cfg", tmp_path / "mm")
    camera.exposure_ms = 8.0
    camera.start_live()
    assert rig.log[:2] == [
        ("core", str(tmp_path / "mm")),
        ("load", str(tmp_path / "rig.cfg")),
    ]
    assert rig.log[2:] == [
        ("set", "TriggerMode", "Off"),
        ("roi", None),
        ("exposure", 8.0),
        ("start",),
    ]
    assert camera.live and camera.live_frame() is None

    rig.trigger(3)
    assert camera.live_frame()[0, 0] == 2  # the newest
    camera.stop_live()
    assert not camera.live and not rig.running

    camera.close()
    assert rig.unloaded


def test_a_recording_saves_every_frame_and_puts_the_camera_back(rig, tmp_path):
    camera = MicroManagerCamera(tmp_path / "rig.cfg")
    camera.start_live()
    camera.roi, camera.exposure_ms = (2, 3, 10, 6), 12.0
    del rig.log[:]
    settings = camera.arm(tmp_path / "raw", "m442_e1")

    # Live stopped, then the trigger on, the ROI (as the camera rounded it)
    # and the exposure, then a sequence that runs until stopped
    assert rig.log == [
        ("stop",),
        ("set", "TriggerMode", "On"),
        ("roi", (2, 3, 10, 6)),
        ("exposure", 12.0),
        ("start",),
    ]
    assert settings == CameraSettings("Mako", (2, 3, 8, 6), 12.0, 8)
    assert settings.attributes()["camera_trigger"] == "FrameStart/Line1/RisingEdge"

    # Frames as they come, however long apart, the latest one at hand
    rig.trigger(3)
    settled(camera, 3)
    time.sleep(0.2)  # a gap between acquisitions
    rig.trigger(2)
    settled(camera, 5)
    assert camera.latest_frame.shape == (6, 8) and camera.latest_frame[0, 0] == 4

    # Stop ends the sequence, saves what is left in the buffer, then puts
    # the camera back to free run on the whole sensor
    rig.trigger(2)  # still in the buffer
    del rig.log[:]
    assert camera.stop() == 7
    assert rig.log[0] == ("stop",)
    assert rig.log[1:3] == [("set", "TriggerMode", "Off"), ("roi", None)]
    assert rig.roi == (0, 0, *SENSOR) and not camera.recording

    # One page per frame, in order
    with tifffile.TiffFile(raw_file(tmp_path / "raw", "m442_e1")) as tiff:
        saved = np.array([page.asarray() for page in tiff.pages])

    assert saved.shape == (7, 6, 8) and saved.dtype == np.uint8
    assert list(saved[:, 0, 0]) == list(range(7))


def test_a_camera_not_set_for_the_frame_clock_is_not_opened(rig, tmp_path):
    rig.properties["TriggerSource"] = "Freerun"

    with pytest.raises(CameraError, match="TriggerSource is Freerun, not Line1"):
        MicroManagerCamera(tmp_path / "rig.cfg").start_live()

    assert rig.unloaded and not any(e[0] == "set" for e in rig.log)

    del rig.properties["TriggerMode"]

    with pytest.raises(CameraError, match="no property TriggerMode"):
        MicroManagerCamera(tmp_path / "rig.cfg").open()


def test_a_camera_in_use_or_that_never_starts_says_so(rig, tmp_path):
    rig.loads = False

    with pytest.raises(CameraError, match="is Micro-Manager open"):
        MicroManagerCamera(tmp_path / "rig.cfg").open()

    rig.loads, rig.starts = True, False
    camera = MicroManagerCamera(tmp_path / "rig.cfg")

    with pytest.raises(CameraError, match="did not start"):
        camera.arm(tmp_path, "run")

    assert rig.properties["TriggerMode"] == "Off" and not camera.recording


def test_two_threads_opening_at_once_share_one_core(rig, tmp_path, monkeypatch):
    # A slow load, so both threads are inside `open` together
    load = Core.loadSystemConfiguration
    monkeypatch.setattr(
        Core,
        "loadSystemConfiguration",
        lambda core, path: time.sleep(0.2) or load(core, path),
    )
    camera = MicroManagerCamera(tmp_path / "rig.cfg")
    threads = [threading.Thread(target=camera.open) for _ in range(2)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    assert [entry[0] for entry in rig.log].count("core") == 1


def test_the_camera_settings_keep_the_rest_of_the_file(tmp_path):
    path = tmp_path / "settings.json"
    assert camera_settings(path) == {}

    path.write_text(
        json.dumps({"olfactometer_data": "D:/data", "camera_config": "C:/rig.cfg"})
    )
    save_exposure(9.5, path)
    assert camera_settings(path) == {
        "camera_config": "C:/rig.cfg",
        "camera_exposure_ms": 9.5,
    }
    assert json.loads(path.read_text())["olfactometer_data"] == "D:/data"


def test_the_simulated_camera_counts_frames_from_arm_to_stop(tmp_path):
    camera = SimulatedCamera(rate=1000.0)
    assert camera.latest_frame is None
    assert camera.arm(tmp_path / "raw", "run").device == "simulated"
    assert (tmp_path / "raw").is_dir()

    while camera.frames_saved < 5:
        pass

    assert camera.latest_frame.dtype == np.uint8
    frames = camera.stop()
    assert frames >= 5 and camera.frames_saved == frames
