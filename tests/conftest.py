import os
import sys
import types

from pathlib import Path

import numpy as np
import pytest
import tifffile

from odyn.utils import logger


@pytest.fixture
def odyn_log(caplog):
    """`caplog` for odyn's logger, which does not pass records up to the root."""
    logger.addHandler(caplog.handler)

    yield caplog
    logger.removeHandler(caplog.handler)


@pytest.fixture
def slurm(tmp_path, monkeypatch):
    """
    Stand-ins for `sbatch`, `squeue` and `scancel` that log their arguments;
    `squeue` prints what `queue.txt` holds.
    """
    bin_folder = tmp_path / "bin"
    bin_folder.mkdir()
    calls = tmp_path / "slurm-calls.txt"

    for name, output in [
        ("sbatch", "echo 4242"),
        ("squeue", f'cat "{tmp_path}/queue.txt" 2>/dev/null || true'),
        ("scancel", "true"),
    ]:
        script = bin_folder / name
        script.write_text(f'#!/bin/sh\necho "{name} $*" >> "{calls}"\n{output}\n')
        script.chmod(0o755)

    monkeypatch.setenv("PATH", f"{bin_folder}{os.pathsep}{os.environ['PATH']}")

    return calls


@pytest.fixture
def caiman(monkeypatch, tmp_path):
    """A stand-in for caiman; returns what it was asked to do."""
    seen = {}
    temp = tmp_path / "caiman-temp"
    temp.mkdir()

    class MotionCorrect:
        def __init__(self, fnames, dview=None, **settings):
            self.fname = [str(f) for f in fnames]
            self.max_shifts = settings["max_shifts"]
            self.pw_rigid = settings["pw_rigid"]
            self.strides = settings.get("strides")
            self.overlaps = settings.get("overlaps")
            self.max_deviation_rigid = settings.get("max_deviation_rigid")
            self.shifts_opencv = settings["shifts_opencv"]
            self.gSig_filt = settings.get("gSig_filt")
            seen["settings"] = settings

        def motion_correct(self, template=None, save_movie=False):
            # The files each batch corrected
            seen.setdefault("batches", []).append([Path(f).name for f in self.fname])
            seen["template"] = template
            seen.setdefault("templates", []).append(template)
            self.mmap_file, self.shifts_rig = [], []

            for name in self.fname:
                movie = tifffile.imread(name).astype(np.float32)
                path = temp / f"{Path(name).stem}_rig.npy"
                np.save(path, movie)
                self.mmap_file.append(str(path))
                self.shifts_rig += [(0.5, -0.5)] * len(movie)

            if self.pw_rigid and template is not None:
                del self.shifts_rig  # caiman skips its rigid pass

            if self.pw_rigid:
                # Four patches; two jump by 1 px every other frame
                frames = sum(len(np.load(p)) for p in self.mmap_file)
                self.y_shifts_els = np.full((frames, 4), 0.5)
                self.x_shifts_els = np.full((frames, 4), -0.5)
                self.y_shifts_els[1::2, :2] += 1

    # caiman reads its own files and TIFFs alike
    def load(path, subindices=None):
        movie = tifffile.imread(path) if str(path).endswith(".tif") else np.load(path)

        return movie if subindices is None else movie[subindices]

    module = types.ModuleType("caiman")
    module.cluster = types.SimpleNamespace(setup_cluster=lambda **_: (None, None, None))
    module.stop_server = lambda **_: None
    module.load = load
    module.concatenate = lambda movies, axis=0: np.concatenate(movies, axis=axis)
    motion = types.ModuleType("caiman.motion_correction")
    motion.MotionCorrect = MotionCorrect
    # A stand-in high-pass filter, recognizable in what caiman is given
    motion.high_pass_filter_space = lambda image, width: image - image.mean()
    module.motion_correction = motion
    # Where caiman keeps its temporary files, and how it counts frames
    paths = types.ModuleType("caiman.paths")
    paths.get_tempdir = lambda: str(temp)
    module.paths = paths
    movies = types.ModuleType("caiman.base.movies")
    movies.get_file_size = lambda path: (None, len(load(path)))
    module.base = types.ModuleType("caiman.base")
    module.base.movies = movies
    monkeypatch.setitem(sys.modules, "caiman", module)
    monkeypatch.setitem(sys.modules, "caiman.motion_correction", motion)
    monkeypatch.setitem(sys.modules, "caiman.paths", paths)
    monkeypatch.setitem(sys.modules, "caiman.base", module.base)
    monkeypatch.setitem(sys.modules, "caiman.base.movies", movies)

    return seen
