"""
`odyn.app.camera`: arming the camera of Micro-Manager for a triggered
recording, saving each frame it takes, and putting it back as it was,
against a stand-in for Pycro-Manager (the calls it makes, in order); and the
simulated camera.
"""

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
    TRIGGER,
    CameraError,
    CameraSettings,
    MicroManagerCamera,
    SimulatedCamera,
    raw_file,
)

ROI = (120, 80, 6, 4)
BEFORE = {
    "TriggerSelector": "FrameStart",
    "TriggerSource": "Line1",
    "TriggerActivation": "RisingEdge",
    "ExposureMode": "Timed",
    "TriggerMode": "Off",
}


class Rect:
    def __init__(self, x, y, width, height):
        self.x, self.y, self.width, self.height = x, y, width, height


class Names:
    """A Java string vector, as Pycro-Manager returns one."""

    def __init__(self, names):
        self.names = list(names)

    def size(self):
        return len(self.names)

    def get(self, i):
        return self.names[i]


class Tagged:
    """A frame of the buffer: its pixels in a row, signed as Java has them."""

    def __init__(self, image):
        self.pix = image.ravel().view(np.int8)
        self.tags = {"Height": image.shape[0], "Width": image.shape[1]}


class Rig:
    """
    The camera and Micro-Manager: properties, ROI, Live view, the frames
    in the buffer, and a log of what was asked.
    """

    def __init__(self, properties=None, roi_moves=False, starts=True):
        self.properties = dict(BEFORE if properties is None else properties)
        self.roi = ROI
        self.live = True
        self.streaming = True  # Live view streams
        self.roi_moves = roi_moves  # turning the trigger on resets the ROI
        self.starts = starts  # a sequence asked for runs
        self.buffer = deque()
        self.lock = threading.Lock()
        self.log = []

    def trigger(self, count):
        """`count` frames come, frame `i` all `i`."""
        for _ in range(count):
            with self.lock:
                taken = sum(1 for entry in self.log if entry == ("frame",))
                self.log.append(("frame",))
                image = np.full(ROI[:1:-1], taken % 256, np.uint8)
                self.buffer.append(Tagged(image))


class Core:
    def __init__(self, rig):
        self.rig = rig

    def get_camera_device(self):
        return "Mako"

    def has_property(self, device, name):
        return name in self.rig.properties

    def get_device_property_names(self, device):
        return Names(self.rig.properties)

    def get_property(self, device, name):
        return self.rig.properties[name]

    def set_property(self, device, name, value):
        assert not self.rig.streaming, "set while streaming"
        self.rig.log.append(("set", name, value))
        self.rig.properties[name] = value

        if self.rig.roi_moves and (name, value) == ("TriggerMode", "On"):
            self.rig.roi = (0, 0, 2064, 1544)

    def update_system_state_cache(self):
        pass

    def get_roi(self):
        return Rect(*self.rig.roi)

    def set_roi(self, *roi):
        self.rig.log.append(("roi", roi))

        if not self.rig.roi_moves:
            self.rig.roi = roi

    def get_exposure(self):
        return 10.5

    def get_image_bit_depth(self):
        return 8

    def is_sequence_running(self):
        return self.rig.streaming

    def initialize_circular_buffer(self):
        self.rig.buffer.clear()

    def start_continuous_sequence_acquisition(self, interval_ms):
        self.rig.log.append(("sequence", interval_ms))
        self.rig.streaming = self.rig.starts

    def stop_sequence_acquisition(self):
        self.rig.log.append(("stop",))
        self.rig.streaming = False

    def get_remaining_image_count(self):
        with self.rig.lock:
            return len(self.rig.buffer)

    def pop_next_tagged_image(self):
        with self.rig.lock:
            return self.rig.buffer.popleft()

    def is_buffer_overflowed(self):
        return False


class Live:
    def __init__(self, rig):
        self.rig = rig

    def get_is_live_mode_on(self):
        return self.rig.live

    def set_live_mode_on(self, on):
        self.rig.log.append(("live", on))
        self.rig.live = self.rig.streaming = on


class Studio:
    def __init__(self, rig):
        self.rig = rig

    def live(self):
        return Live(self.rig)


@pytest.fixture
def rig(monkeypatch):
    """A stand-in Pycro-Manager on a `Rig`, and short waits."""
    rig = Rig()
    module = types.ModuleType("pycromanager")
    module.Core = lambda: Core(rig)
    module.Studio = lambda: Studio(rig)
    monkeypatch.setitem(sys.modules, "pycromanager", module)
    monkeypatch.setattr(camera_module, "STOP_QUIET_S", 0.05)
    monkeypatch.setattr(camera_module, "ARM_WAIT_S", 0.1)
    monkeypatch.setattr(camera_module, "STREAM_STOP_S", 0.1)

    return rig


def settled(camera, count):
    """Wait for the camera to have saved `count` frames."""
    deadline = time.monotonic() + 5

    while camera.frames_saved < count:
        assert time.monotonic() < deadline, camera.frames_saved
        time.sleep(0.01)


def test_a_recording_saves_every_frame_and_puts_the_camera_back(rig, tmp_path):
    camera = MicroManagerCamera()
    settings = camera.arm(tmp_path / "raw", "m442_e1")

    # Live view off first, then the trigger in order, then a sequence that
    # runs until stopped; the ROI and exposure as set in Micro-Manager, kept
    assert rig.log[0] == ("live", False)
    assert rig.log[1:-1] == [("set", name, value) for name, value in TRIGGER]
    assert rig.log[-1] == ("sequence", 0)
    assert settings == CameraSettings("Mako", ROI, 10.5, 8)
    assert settings.attributes()["camera_trigger"] == "FrameStart/Line1/RisingEdge"

    # Frames as they come, however long apart, the latest one at hand
    rig.trigger(3)
    settled(camera, 3)
    time.sleep(0.2)  # a gap between acquisitions
    rig.trigger(2)
    settled(camera, 5)
    assert camera.latest_frame.shape == (4, 6) and camera.latest_frame[0, 0] == 4

    # Stop ends the sequence, saves what is left in the buffer, then puts
    # the properties back as they were, and Live view
    rig.trigger(2)  # still in the buffer
    del rig.log[: rig.log.index(("frame",))]
    assert camera.stop() == 7
    assert [entry for entry in rig.log if entry != ("frame",)] == [
        ("stop",),
        *[("set", name, BEFORE[name]) for name, _ in TRIGGER],
        ("live", True),
    ]
    assert rig.properties == BEFORE

    # One page per frame, in order, unsigned
    with tifffile.TiffFile(raw_file(tmp_path / "raw", "m442_e1")) as tiff:
        saved = np.array([page.asarray() for page in tiff.pages])

    assert saved.shape == (7, 4, 6) and saved.dtype == np.uint8
    assert list(saved[:, 0, 0]) == list(range(7))


def test_live_view_stays_off_when_it_was_off(rig, tmp_path):
    rig.live = rig.streaming = False
    camera = MicroManagerCamera()
    camera.arm(tmp_path, "run")
    camera.stop()
    assert ("live", True) not in rig.log


def test_a_camera_without_the_trigger_properties_is_left_alone(rig, tmp_path):
    del rig.properties["TriggerSource"]

    with pytest.raises(CameraError, match="no property TriggerSource"):
        MicroManagerCamera().arm(tmp_path, "run")

    assert rig.log == [] and rig.live


def test_a_camera_that_loses_its_roi_or_never_starts_is_put_back(rig, tmp_path):
    rig.roi_moves = True

    with pytest.raises(CameraError, match="would not keep the ROI"):
        MicroManagerCamera().arm(tmp_path, "run")

    assert rig.properties == BEFORE and rig.live
    assert not any(entry[0] == "sequence" for entry in rig.log)

    rig.roi_moves, rig.roi, rig.starts = False, ROI, False

    with pytest.raises(CameraError, match="did not start"):
        MicroManagerCamera().arm(tmp_path, "run")

    assert rig.properties == BEFORE and rig.live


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
