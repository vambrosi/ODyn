"""
Sync recordings kept on this computer, and their copies on the share.

The recorder writes each file locally first, so a share that drops mid-session
never stops a recording, then copies it to where `submit` looks for it:

    ~/.odyn/sync/20261001/m442/e1/m442_e1_2026-10-01_13-02-11.h5     (local)
    <main folder>/20261001/m442/e1/sync/m442_e1_2026-10-01_13-02-11.h5

With the pupil camera, its raw frames go beside the file, in a folder
named for it (`camera_folder`), and become one video per burst of the frame
clock and a table (`camera_video`), in `camera/` here and on the share:

    ~/.odyn/sync/20261001/m442/e1/m442_e1_2026-10-01_13-02-11_camera/  (raw)
    ~/.odyn/sync/20261001/m442/e1/camera/m442_e1_2026-10-01_13-02-11_burst000.mp4
    <main folder>/20261001/m442/e1/camera/m442_e1_2026-10-01_13-02-11_burst000.mp4

The local folders mirror the share's, and the file keeps its final name, so
either copy says what it is without the draft. The draft keeps the link (one
entry per recording, see `Draft.add_recording`). Local copies are never
deleted here, but for the raw camera frames: they go once their videos are on
the share (`finish_camera`), being as large as the rest of a session.

A copy is written under a hidden name (`.<name>.<random>.partial`) and
renamed once its size matches, so a half-copied file never looks like a
recording. A file on the share is never overwritten. A recording that was replaced by a newer one
of the same part is hidden on the share (renamed with a leading dot,
which `process_sync` ignores) rather than deleted.

No Qt in here: the recorder runs `copy_to_share` on a thread of its own, and
`submit` runs `sync_pending` on the database thread before adding anything.
"""

from __future__ import annotations

import os
import shutil

from collections.abc import Callable, Container
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from ..database import CAMERA_FOLDER, SYNC_FOLDER
from ..shared import atomic_write
from .draft import Draft

LOCAL_FOLDER = "sync"  # beside the drafts folder: ~/.odyn/sync

# Folders each kind of part gets, so ScanImage and the pipeline find their
# place. Z-stacks have no sync recording.
PART_FOLDERS = {
    "experiment": ("raw", SYNC_FOLDER, "processed"),
    "zstack": ("raw", "processed"),
}


def local_path(root: Path, folder: str, part: str, name: str) -> Path:
    """Where a recording is written on this computer."""
    return Path(root) / folder / part / name


def camera_folder(local: Path) -> Path:
    """Where the camera saves its raw frames for the recording at `local`."""
    local = Path(local)

    return local.with_name(f"{local.stem}_camera")


def camera_share(record: dict[str, Any]) -> str:
    """Where the camera videos of a recording go (from the main folder)."""
    return str(PurePosixPath(record["share"]).parent.parent / CAMERA_FOLDER)


def camera_local(record: dict[str, Any]) -> Path:
    """Where the camera videos of a recording are written on this computer."""
    return Path(record["local"]).parent / CAMERA_FOLDER


def finish_camera(
    main_folder: Path,
    record: dict[str, Any],
    note: Callable[[dict[str, Any]], Any],
) -> None:
    """
    Do what is left for the camera of `record` (its `camera` entry, see
    `Draft.add_recording`), calling `note` with the entry as each step ends:
    1. convert the raw frames into videos and a table (`camera_video`), in
    `camera_local`; adds `converted`, `videos`, `table`, `ok`, `problems`;
    2. copy those to `camera_share` (as `copy_to_share`); adds `copied`;
    3. delete the raw frames, now that the videos are on the share, if every
    video has all the frames of its burst; adds `raw_deleted`.

    Raises where it stopped (`OSError`, or `CameraVideoError` when the
    frames cannot be placed or a video came out short, which leaves the raw
    frames as they are).
    """
    from ..camera_video import CameraVideoError, convert, short_videos, table_name

    camera = dict(record["camera"])
    local = Path(record["local"])

    if not camera.get("converted"):
        table = convert(local, Path(camera["raw"]), camera_local(record))
        bursts = table["bursts"]
        camera.update(
            converted=_now(),
            videos=[row["video"] for row in bursts if row["video"]],
            table=table_name(local.stem),
            ok=table["ok"],
            problems=[
                f"burst {row['sync_block']}: {row['problem']}"
                for row in bursts
                if "problem" in row
            ],
        )
        note(camera)

    if not camera.get("copied"):
        target = Path(main_folder) / camera_share(record)

        for name in [*camera["videos"], camera["table"]]:
            copy_to_share(camera_local(record) / name, target / name)

        camera["copied"] = _now()
        note(camera)

    if not camera.get("raw_deleted"):
        raw = Path(camera["raw"])
        short = short_videos(camera_local(record) / camera["table"])

        if short:
            raise CameraVideoError(
                f"the videos of bursts {short} are missing frames, so the raw "
                f"frames are kept in '{raw}'"
            )

        if raw.exists():
            shutil.rmtree(raw)

        camera["raw_deleted"] = _now()
        note(camera)


def share_path(folder: str, part: str, name: str) -> str:
    """Where its copy goes, relative to the main folder."""
    return f"{folder}/{part}/{SYNC_FOLDER}/{name}"


def make_part_folders(part_folder: Path, kind: str = "experiment") -> None:
    """A part's folder and the ones inside it, as its kind needs."""
    for name in PART_FOLDERS[kind]:
        (part_folder / name).mkdir(parents=True, exist_ok=True)


def copy_to_share(local: Path, target: Path) -> None:
    """
    Copy one recording to the share. Raises `OSError` when it could not.

    A file already at `target` with the same size is taken as an earlier copy
    of this one; a different one is never overwritten.
    """
    local, target = Path(local), Path(target)
    size = local.stat().st_size

    if target.exists():
        if target.stat().st_size == size:
            return

        raise FileExistsError(f"A different file is already at '{target}'")

    make_part_folders(target.parent.parent)

    with atomic_write(target) as partial:
        shutil.copyfile(local, partial)

        if partial.stat().st_size != size:
            raise OSError(f"The copy of '{local.name}' came out incomplete.")


def hide_on_share(target: Path) -> None:
    """Take a replaced recording out of `process_sync`'s sight, keeping it."""
    target = Path(target)

    if target.exists():
        os.replace(target, target.with_name(f".replaced-{target.name}"))


def sync_pending(
    main_folder: Path, draft: Draft, busy: Container[str] = ()
) -> dict[str, str]:
    """
    Bring the share in line with the draft's recordings: copy each
    part's latest one if it is not there yet, with its camera videos
    (`finish_camera`), and hide the replaced ones that were copied. Files
    in `busy` (still being written, or their camera videos) are left.

    Returns what could not be done, as `{part: why}`.
    """
    failed: dict[str, str] = {}

    for entry in draft.parts:
        name = str(entry["name"])

        for record in entry.get("recordings", []):
            target = Path(main_folder) / record["share"]
            camera = record.get("camera")

            def note(fields, file=record["file"]):
                draft.update_recording(name, file, camera=fields)

            try:
                if record.get("replaced"):
                    if record.get("copied") and not record.get("hidden"):
                        hide_on_share(target)
                        draft.update_recording(name, record["file"], hidden=True)

                    if camera and camera.get("copied") and not camera.get("hidden"):
                        _hide_camera(main_folder, record)
                        note({**camera, "hidden": True})

                elif record["local"] not in busy:
                    if not record.get("copied"):
                        copy_to_share(Path(record["local"]), target)
                        draft.update_recording(name, record["file"], copied=_now())

                    if camera and not camera.get("raw_deleted"):
                        # Any error, a TIFF cut short by a crash say, is a
                        # failure of this part, which a forced Submit passes
                        try:
                            finish_camera(main_folder, record, note)
                        except Exception as error:
                            why = str(error) or type(error).__name__
                            failed[name] = f"camera videos of {record['file']}: {why}"

            except OSError as error:
                failed[name] = f"{record['file']}: {error}"

    return failed


def _hide_camera(main_folder: Path, record: dict[str, Any]) -> None:
    """The camera files of a replaced recording, out of sight on the share."""
    camera = record["camera"]
    target = Path(main_folder) / camera_share(record)

    for name in [*camera.get("videos", []), camera["table"]]:
        hide_on_share(target / name)


def camera_pending(draft: Draft) -> dict[str, dict[str, Any]]:
    """
    Each experiment's recording in use whose camera videos are not all done
    (converted, on the share, the raw frames deleted).
    """
    found = {}

    for entry in draft.parts:
        latest = Draft.latest(entry)
        camera = None if latest is None else latest.get("camera")

        if camera and not camera.get("raw_deleted"):
            found[str(entry["name"])] = latest

    return found


def pending(draft: Draft) -> dict[str, dict[str, Any]]:
    """
    Each experiment's recording in use (its latest) that is not on the share
    yet.
    """
    found = {}

    for entry in draft.parts:
        latest = Draft.latest(entry)

        if latest is not None and not latest.get("copied"):
            found[str(entry["name"])] = latest

    return found


def _now() -> str:
    return datetime.now().isoformat(sep=" ", timespec="seconds")
