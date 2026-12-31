"""
Copies of test motion corrections on this computer, for QC.

Played from the share, a test's video is slow, so the QC page downloads a
test's small files first (by hand: nothing is copied unless someone asks)
and opens them from here. They go to
`~/.odyn/cache/<main folder name>-<hash of its path>/` (beside the drafts
folder, `base` below), at the test folder's
path inside the main folder: the tests folder and the real share have the same
paths inside them (`projects/main-sync/cache/...`), and the hash keeps them
apart.

Only a test's own files are copied, not the folders inside it (a sweep's
runs, each downloaded on its own), and not its large ones
(`side_by_side.tif`, `shifts.npz`).

The drafts of the QC steps a person works through (the raw check, the
tests, the final check, the ROI curation) are kept beside the copies, in
`drafts/` (`draft_path`), so deleting a copy keeps them. One per group,
step and user, each notes the recorded claims it follows (`since`, the ids
of the calls that recorded them): once the cluster records another claim,
the draft is out of date and deleted (`read_draft`, `drop_stale_drafts`).

No Qt in here: the QC page calls it off the database thread.
"""

from __future__ import annotations

import hashlib
import os

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path

from ..drafts.draft import FOLDER_NAME
from ..qc import Listing, _scan
from ..shared import atomic_write, read_json, write_json

CACHE_FOLDER = "cache"
DRAFTS_FOLDER = "drafts"

# A draft is written once the changes pause this long
DRAFT_DELAY_MS = 500

# How much a download copies at a time, between two progress reports
CHUNK_BYTES = 4 * 1024 * 1024

# What `compare` says of a test
NOT_HERE = "no"
HERE = "yes"
NEWER = "newer on server"

# File times on a network share are coarse (2 s on some), so closer than this
# is the same time
SAME_TIME_S = 2.0


def default_base() -> Path:
    """The folder the cache goes in, beside the drafts: `~/.odyn`."""
    return Path.home() / FOLDER_NAME


def cache_root(main_folder: str | Path, base: None | Path = None) -> Path:
    """Where the copies of `main_folder`'s tests go on this computer."""
    main = Path(os.path.abspath(main_folder))
    digest = hashlib.sha1(str(main).encode()).hexdigest()[:8]

    return (base or default_base()) / CACHE_FOLDER / f"{main.name}-{digest}"


def local_folder(main_folder: str | Path, folder: str | Path, base=None) -> Path:
    """Where test `folder` (inside `main_folder`) is copied to."""
    main = Path(os.path.abspath(main_folder))
    inside = Path(os.path.abspath(folder)).relative_to(main)

    return cache_root(main, base) / inside


def small_files(folder: str | Path, listing: None | Listing = None) -> list[Path]:
    """The files of test `folder` that get copied, by name."""
    files = (listing or Listing()).files(folder)

    return [Path(folder) / name for name in sorted(files)]


def _same_stat(theirs: tuple[int, float], ours: None | tuple[int, float]) -> bool:
    return (
        ours is not None
        and theirs[0] == ours[0]
        and abs(theirs[1] - ours[1]) < SAME_TIME_S
    )


def compare(
    main_folder: str | Path,
    folder: str | Path,
    base=None,
    listing: None | Listing = None,
) -> tuple[str, int]:
    """
    Whether test `folder` is here: `"no"` (not downloaded, or nothing to
    download yet), `"yes"`, or `"newer on server"` (a file there changed or
    was added since). And how many bytes a download would copy.
    """
    files = (listing or Listing()).files(folder)
    here = _scan(local_folder(main_folder, folder, base))  # this disk: cheap
    missing = [
        stat[0] for name, stat in files.items() if not _same_stat(stat, here.get(name))
    ]

    # The folder can be there for the runs inside it, without this test's files
    if not any(name in here for name in files):
        return NOT_HERE, sum(missing)

    return NEWER if missing else HERE, sum(missing)


def pending(main_folder: str | Path, folder: str | Path, base=None) -> list[Path]:
    """The files of test `folder` a download would copy: not here, or changed."""
    files = _scan(folder)
    here = _scan(local_folder(main_folder, folder, base))

    return [
        Path(folder) / name
        for name, stat in sorted(files.items())
        if not _same_stat(stat, here.get(name))
    ]


def download(
    main_folder: str | Path,
    folder: str | Path,
    base=None,
    progress: None | Callable[[str, int], None] = None,
) -> Path:
    """
    Copy test `folder`'s small files here, those not here already or changed
    on the share (`pending`), and return the local folder. Each file is
    written under a temporary name and renamed when complete, so a copy cut
    short is never taken for a whole one. `progress(name, copied)` hears each
    file as it starts (`copied` 0) and every chunk copied (its bytes); an
    exception it raises stops the download, the partial file deleted.
    """
    local = local_folder(main_folder, folder, base)
    local.mkdir(parents=True, exist_ok=True)

    for path in pending(main_folder, folder, base):
        target = local / path.name

        if progress is not None:
            progress(path.name, 0)

        def copied(count: int, name: str = path.name) -> None:
            if progress is not None:
                progress(name, count)

        with atomic_write(target) as partial:
            _copy(path, partial, copied)

            # The time only, which `compare` reads. Not `copy2`: it also copies
            # the file flags, and macOS refuses a user the flags a network
            # share sets ("Operation not permitted")
            times = path.stat()
            os.utime(partial, ns=(times.st_atime_ns, times.st_mtime_ns))

    return local


def _copy(source: Path, target: Path, copied: Callable[[int], None]) -> None:
    """Copy `source`'s data to `target`, telling `copied` each chunk's bytes."""
    with open(source, "rb") as reading, open(target, "wb") as writing:
        while chunk := reading.read(CHUNK_BYTES):
            writing.write(chunk)
            copied(len(chunk))


def delete(main_folder: str | Path, folder: str | Path, base=None) -> int:
    """
    Delete the local copy of test `folder`: its files only, as the folders
    inside it are other tests (a sweep's runs). Returns how many bytes it
    freed.
    """
    local = local_folder(main_folder, folder, base)
    freed = 0

    if not local.is_dir():
        return freed

    for path in local.iterdir():
        if path.is_file():
            freed += path.stat().st_size
            path.unlink()

    # The folder goes when nothing else is in it
    for empty in (local, *local.parents):
        if empty == cache_root(main_folder, base).parent:
            break

        try:
            empty.rmdir()
        except OSError:
            break

    return freed


def draft_path(
    main_folder: str | Path, group_id: int, step: str, user: str, base=None
) -> Path:
    """
    Where the draft of `user` for `step` of group `group_id` is kept (a
    step of `odyn.claims.STEPS`: `raw`, `pick`, `approve`, `rois`).
    """
    name = f"g{int(group_id)}-{step}-{user}.json"

    return cache_root(main_folder, base) / DRAFTS_FOLDER / name


def write_draft(path: Path, version: int, since: Sequence, content: dict) -> None:
    """
    Keep `content`, of shape `version`, as the draft at `path`, made after
    the recorded claims `since` (see the module description).
    """
    stamp = datetime.now().isoformat(timespec="seconds")
    write_json(
        path, {"version": version, "since": list(since), "saved_at": stamp, **content}
    )


def read_draft(path: Path, version: int, since: None | Sequence = None) -> None | dict:
    """
    The draft at `path`, or `None`: none there, unreadable, or of another
    shape than `version` (left as it is). Given `since`, a draft that
    follows other recorded claims is deleted: a claim recorded since wins.
    """
    try:
        content = read_json(path)
    except (OSError, ValueError):
        return None

    if not isinstance(content, dict) or content.get("version") != version:
        return None

    if since is not None and content.get("since") != list(since):
        path.unlink(missing_ok=True)
        return None

    return content


def drop_stale_drafts(
    main_folder: str | Path,
    user: str,
    since: Mapping[tuple[int, str], None | Sequence],
    base=None,
) -> list[Path]:
    """
    Delete each draft of `user` that follows other recorded claims than
    `since` has for its group and step (`None`: not known now, kept).
    Returns those deleted. One listing of the drafts folder, and a read per
    draft.
    """
    folder = cache_root(main_folder, base) / DRAFTS_FOLDER

    try:
        here = {entry.name for entry in os.scandir(folder)}
    except OSError:  # no draft yet
        return []

    deleted = []

    for (group_id, step), claims in since.items():
        path = draft_path(main_folder, group_id, step, user, base)

        if claims is None or path.name not in here:
            continue

        try:
            content = read_json(path)
        except (OSError, ValueError):
            continue

        if isinstance(content, dict) and content.get("since") != list(claims):
            path.unlink(missing_ok=True)
            deleted.append(path)

    return deleted


def move_draft(old: Path, new: Path, since: Sequence) -> None:
    """
    Move a draft kept at `old` to `new`, as made after the recorded claims
    `since`. A draft at `new` already is the newer: `old` is only deleted.
    """
    try:
        content = read_json(old)
    except (OSError, ValueError):
        return

    if isinstance(content, dict) and not new.is_file():
        write_json(new, {**content, "since": list(since)})

    old.unlink(missing_ok=True)


def cache_folder(base: None | Path = None) -> Path:
    """The folder of every copy on this computer, all main folders."""
    return (base or default_base()) / CACHE_FOLDER


def cache_size(base: None | Path = None) -> int:
    """How many bytes every copy on this computer takes, all main folders."""
    root = cache_folder(base)

    if not root.is_dir():
        return 0

    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def human_size(size: float) -> str:
    """`1234567` as `"1.2 MB"`."""
    units = ("B", "KB", "MB", "GB", "TB")
    step = 0

    while size >= 1000 and step < len(units) - 1:
        size /= 1000
        step += 1

    return f"{size:.0f} B" if step == 0 else f"{size:.1f} {units[step]}"
