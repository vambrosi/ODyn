"""
`odyn.app.camera`: arming the camera of Micro-Manager for a triggered
recording and putting it back as it was, against a stand-in for
Pycro-Manager (the calls it makes, in order); and the simulated camera.
"""

import sys
import types

import pytest

from odyn.app import camera as camera_module
from odyn.app.camera import (
    TRIGGER,
    CameraError,
    CameraSettings,
    MicroManagerCamera,
    SimulatedCamera,
)

ROI = (120, 80, 400, 300)
BEFORE = {
    "TriggerSelector": "FrameStart",
    "TriggerSource": "Freerun",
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


class Rig:
    """The camera and Micro-Manager: properties, ROI, Live view, a log."""

    def __init__(self, properties=None, roi_moves=False, starts=True):
        self.properties = dict(BEFORE if properties is None else properties)
        self.roi = ROI
        self.live = True
        self.streaming = True  # Live view streams
        self.roi_moves = roi_moves  # turning the trigger on resets the ROI
        self.starts = starts  # the acquisition reaches the camera hook
        self.log = []
        self.acquisitions = []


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
        return 12

    def is_sequence_running(self):
        return self.rig.streaming

    def stop_sequence_acquisition(self):
        self.rig.streaming = False


class Live:
    def __init__(self, rig):
        self.rig = rig

    def get_is_live_mode_on(self):
        return self.rig.live

    def set_live_mode_on(self, on):
        self.rig.log.append(("live", on))
        self.rig.live = self.rig.streaming = on


class Viewer:
    def __init__(self, rig):
        self.rig = rig

    def close(self):
        self.rig.log.append(("viewer closed",))


class Studio:
    def __init__(self, rig):
        self.rig = rig

    def live(self):
        return Live(self.rig)


class Acquisition:
    def __init__(self, rig, **settings):
        self.rig = rig
        self.settings = settings
        self.events = None
        self.ended = False
        rig.acquisitions.append(self)

    def acquire(self, events):
        self.events = events
        self.rig.streaming = True

        if self.rig.starts:
            self.settings["post_camera_hook_fn"]({"axes": {"time": 0}})

    def mark_finished(self):
        pass

    def frame(self, count=1):
        for _ in range(count):
            self.settings["image_saved_fn"]({"time": 0}, None)

    def abort(self):
        self.rig.log.append(("abort",))
        self.rig.streaming = False

    def get_viewer(self):
        if self.settings["show_display"]:
            return Viewer(self.rig)

    def await_completion(self):
        self.ended = True


@pytest.fixture
def rig(monkeypatch):
    """A stand-in Pycro-Manager on a `Rig`, and short waits."""
    rig = Rig()
    module = types.ModuleType("pycromanager")
    module.Core = lambda: Core(rig)
    module.Studio = lambda: Studio(rig)
    module.Acquisition = lambda **settings: Acquisition(rig, **settings)
    module.multi_d_acquisition_events = lambda **events: events
    monkeypatch.setitem(sys.modules, "pycromanager", module)
    monkeypatch.setattr(camera_module, "STOP_QUIET_S", 0.05)
    monkeypatch.setattr(camera_module, "ARM_WAIT_S", 0.1)
    monkeypatch.setattr(camera_module, "STREAM_STOP_S", 0.1)

    return rig


def test_a_recording_triggers_the_camera_and_puts_it_back(rig, tmp_path):
    camera = MicroManagerCamera(show=False)
    settings = camera.arm(tmp_path / "e1", "m442_e1_camera")

    # Live view off first, then the trigger in order; the ROI and exposure
    # as set in Micro-Manager, kept
    assert rig.log[0] == ("live", False)
    assert rig.log[1:] == [("set", name, value) for name, value in TRIGGER]
    assert settings == CameraSettings("Mako", ROI, 10.5, 12)
    assert settings.attributes()["camera_trigger"] == "FrameStart/Line1/RisingEdge"

    # One open-ended acquisition into the folder asked, frames counted
    [acquisition] = rig.acquisitions
    assert acquisition.settings["directory"] == str(tmp_path / "e1")
    assert acquisition.settings["name"] == "m442_e1_camera"
    assert acquisition.events["num_time_points"] == camera_module.MAX_FRAMES
    acquisition.frame(3)
    assert camera.frames_saved == 3

    # Stop ends it, then the properties go back as they were, and Live view
    del rig.log[:]
    assert camera.stop() == 3
    assert acquisition.ended
    assert rig.log == [
        ("abort",),
        *[("set", name, BEFORE[name]) for name, _ in TRIGGER],
        ("live", True),
    ]
    assert rig.properties == BEFORE


def test_the_viewer_closes_with_the_recording(rig, tmp_path):
    camera = MicroManagerCamera(show=True)
    camera.arm(tmp_path, "run")
    assert rig.acquisitions[0].settings["show_display"]
    del rig.log[:]
    camera.stop()
    assert rig.log[:2] == [("abort",), ("viewer closed",)]


def test_live_view_stays_off_when_it_was_off(rig, tmp_path):
    rig.live = rig.streaming = False
    camera = MicroManagerCamera(show=False)
    camera.arm(tmp_path, "run")
    camera.stop()
    assert ("live", True) not in rig.log


def test_a_camera_without_the_trigger_properties_is_left_alone(rig, tmp_path):
    del rig.properties["TriggerSource"]

    with pytest.raises(CameraError, match="no property TriggerSource"):
        MicroManagerCamera(show=False).arm(tmp_path, "run")

    assert rig.log == [] and rig.live


def test_a_camera_that_loses_its_roi_or_never_starts_is_put_back(rig, tmp_path):
    rig.roi_moves = True

    with pytest.raises(CameraError, match="would not keep the ROI"):
        MicroManagerCamera(show=False).arm(tmp_path, "run")

    assert rig.properties == BEFORE and rig.live and not rig.acquisitions

    rig.roi_moves, rig.roi, rig.starts = False, ROI, False

    with pytest.raises(CameraError, match="did not start"):
        MicroManagerCamera(show=False).arm(tmp_path, "run")

    assert rig.acquisitions[0].ended
    assert rig.properties == BEFORE and rig.live


def test_the_simulated_camera_counts_frames_from_arm_to_stop(tmp_path):
    camera = SimulatedCamera(rate=1000.0)
    assert camera.arm(tmp_path / "raw", "run").device == "simulated"
    assert (tmp_path / "raw").is_dir()

    while camera.frames_saved < 5:
        pass

    frames = camera.stop()
    assert frames >= 5 and camera.frames_saved == frames
