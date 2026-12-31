"""`odyn.app.cache`: copies of test motion corrections on this computer."""

import os

import pytest

from pathlib import Path

from odyn.qc import Listing, remote_size
from odyn.app.cache import (
    HERE,
    NEWER,
    NOT_HERE,
    cache_root,
    cache_size,
    compare,
    delete,
    download,
    human_size,
    local_folder,
    small_files,
)


def a_test(main: Path) -> Path:
    """A test folder with its small files, a large one, and a run inside."""
    folder = main / "projects" / "p" / "cache" / "mcor-tests" / "e1_g1"
    run = folder / "s128_o64_d6"
    run.mkdir(parents=True)

    for name, size in (
        ("Group_1_e1_raw_test.avi", 300),
        ("shifts.png", 20),
        ("reference.tif", 40),
        ("flow_average.tif", 40),
        ("summary.csv", 5),
        ("metrics.json", 5),
        ("shifts.npz", 900),
        ("side_by_side.tif", 900),
    ):
        (folder / name).write_bytes(b"x" * size)

    (run / "Group_1_e1_test.avi").write_bytes(b"y" * 100)

    return folder


def test_only_a_tests_own_small_files_are_copied(tmp_path):
    main, base = tmp_path / "share", tmp_path / ".odyn"
    folder = a_test(main)

    names = [path.name for path in small_files(folder)]
    assert "shifts.npz" not in names and "side_by_side.tif" not in names
    assert len(names) == 6
    assert remote_size(folder) == 410

    assert compare(main, folder, base) == (NOT_HERE, 410)
    heard = []
    local = download(
        main, folder, base, progress=lambda name, n: n or heard.append(name)
    )

    assert local == local_folder(main, folder, base)
    assert sorted(path.name for path in local.iterdir()) == sorted(names)
    assert len(heard) == 6
    assert compare(main, folder, base) == (HERE, 0)
    assert not (local / "s128_o64_d6").exists()  # the run is its own test

    # Again: nothing to copy
    heard.clear()
    download(main, folder, base, progress=lambda name, n: n or heard.append(name))
    assert heard == []


def test_a_reload_lists_each_folder_on_the_share_once(tmp_path, monkeypatch):
    import odyn.app.cache as module
    import odyn.qc as shared_listing

    main, base = tmp_path / "share", tmp_path / ".odyn"
    folder = a_test(main)
    download(main, folder, base)
    listed = []
    scan = module._scan

    def counted(path):
        listed.append(Path(path))
        return scan(path)

    monkeypatch.setattr(module, "_scan", counted)  # the copy here
    monkeypatch.setattr(shared_listing, "_scan", counted)  # the share

    # Every question about the folder, from one listing of it on the share
    listing = Listing()
    assert len(small_files(folder, listing)) == 6
    assert remote_size(folder, listing) == 410
    assert compare(main, folder, base, listing)[0] == HERE
    assert compare(main, folder, base, listing)[0] == HERE
    assert listed.count(folder) == 1  # the copy here is listed for each state

    # The same answers as asked one by one
    assert small_files(folder) == small_files(folder, Listing())
    assert compare(main, folder, base)[0] == HERE


def test_a_file_changed_on_the_share_is_copied_again(tmp_path):
    main, base = tmp_path / "share", tmp_path / ".odyn"
    folder = a_test(main)
    download(main, folder, base)

    changed = folder / "summary.csv"
    changed.write_bytes(b"z" * 7)
    os.utime(changed, (changed.stat().st_atime, changed.stat().st_mtime + 60))
    assert compare(main, folder, base) == (NEWER, 7)

    heard = []
    download(main, folder, base, progress=lambda name, n: n or heard.append(name))
    assert heard == ["summary.csv"]
    assert compare(main, folder, base)[0] == HERE


def test_two_main_folders_with_the_same_paths_stay_apart(tmp_path):
    base = tmp_path / ".odyn"
    real = cache_root(tmp_path / "ImagingData", base)
    tests = cache_root(tmp_path / "ImagingData" / "tests", base)

    assert real != tests
    assert real.name.startswith("ImagingData-") and tests.name.startswith("tests-")
    assert real.parent == base / "cache"


def test_deleting_a_test_keeps_the_runs_inside_it(tmp_path):
    main, base = tmp_path / "share", tmp_path / ".odyn"
    folder = a_test(main)
    run = folder / "s128_o64_d6"
    download(main, folder, base)
    download(main, run, base)
    assert cache_size(base) == 510

    assert delete(main, folder, base) == 410
    assert compare(main, folder, base)[0] == NOT_HERE
    assert compare(main, run, base)[0] == HERE
    assert cache_size(base) == 100

    assert delete(main, run, base) == 100
    assert cache_size(base) == 0
    assert not cache_root(main, base).exists()  # empty folders go too
    assert delete(main, run, base) == 0


def test_sizes_read_well():
    assert human_size(0) == "0 B"
    assert human_size(999) == "999 B"
    assert human_size(1_234_567) == "1.2 MB"
    assert human_size(2_500_000_000) == "2.5 GB"


def test_a_download_copies_no_file_flags(tmp_path, monkeypatch):
    import errno
    import shutil

    from odyn.app import cache

    # macOS refuses a user the flags an SMB share sets on its files
    def refuse(*args, **kwargs):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(shutil, "copystat", refuse)
    main = tmp_path / "main"
    test = main / "cache" / "mcor-tests" / "e1_g1"
    test.mkdir(parents=True)
    (test / "metrics.json").write_text("{}")

    local = cache.download(main, test, tmp_path / "base")
    assert (local / "metrics.json").read_text() == "{}"
    assert cache.compare(main, test, tmp_path / "base")[0] == cache.HERE


def test_a_download_tells_its_bytes_and_can_be_stopped(tmp_path, monkeypatch):
    from odyn.app import cache

    monkeypatch.setattr(cache, "CHUNK_BYTES", 100)
    main, base = tmp_path / "share", tmp_path / ".odyn"
    folder = a_test(main)
    assert sum(p.stat().st_size for p in cache.pending(main, folder, base)) == 410

    # Every chunk heard, all the bytes
    copied = []
    cache.download(main, folder, base, progress=lambda name, n: copied.append(n))
    assert sum(copied) == 410
    assert cache.pending(main, folder, base) == []

    # Stopped mid-file: no partial file left, nothing taken for downloaded
    (folder / "summary.csv").write_bytes(b"z" * 350)

    def stop(name, n):
        if n:
            raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError):
        cache.download(main, folder, base, progress=stop)

    local = cache.local_folder(main, folder, base)
    assert not list(local.glob(".*.partial"))
    assert cache.pending(main, folder, base) == [folder / "summary.csv"]


def test_a_draft_is_kept_for_each_group_step_and_user(tmp_path):
    from odyn.app import cache

    main, base = tmp_path / "share", tmp_path / ".odyn"
    path = cache.draft_path(main, 3, "raw", "alice", base)
    assert path.parent == cache.cache_root(main, base) / "drafts"
    others = {
        cache.draft_path(main, 4, "raw", "alice", base),
        cache.draft_path(main, 3, "pick", "alice", base),
        cache.draft_path(main, 3, "raw", "bob", base),
    }
    assert path not in others and len(others) == 3

    # Read back as written, with the recorded claims it follows
    cache.write_draft(path, 1, [12, None], {"excluded": [5, 2]})
    found = cache.read_draft(path, 1, [12, None])
    assert (found["excluded"], found["since"], found["version"]) == (
        [5, 2],
        [12, None],
        1,
    )
    assert cache.read_draft(path, 1)["excluded"] == [5, 2]
    assert cache.read_draft(cache.draft_path(main, 4, "raw", "alice", base), 1) is None

    # Of another shape: not read, and left as it is
    assert cache.read_draft(path, 2, [12, None]) is None and path.is_file()

    # Made before a claim recorded since: not read, and deleted
    assert cache.read_draft(path, 1, [15, None]) is None and not path.is_file()


def test_drafts_older_than_a_recorded_claim_are_deleted(tmp_path):
    from odyn.app import cache

    main, base = tmp_path / "share", tmp_path / ".odyn"
    assert cache.drop_stale_drafts(main, "alice", {(1, "raw"): [None]}, base) == []

    def draft(group_id, step, user, since):
        path = cache.draft_path(main, group_id, step, user, base)
        cache.write_draft(path, 1, since, {})

        return path

    current = draft(1, "raw", "alice", [10, None])
    recorded = draft(1, "pick", "alice", [None, None])
    unknown = draft(2, "rois", "alice", [7])
    other_user = draft(1, "pick", "bob", [None, None])
    not_shown = draft(3, "raw", "alice", [None, None])
    since = {
        (1, "raw"): [10, None],
        (1, "pick"): [20, None],  # a pick recorded since
        (1, "approve"): [20, None],  # no draft of it
        (2, "rois"): None,  # being recorded: not known
    }

    assert cache.drop_stale_drafts(main, "alice", since, base) == [recorded]
    assert [p.is_file() for p in (current, unknown, other_user, not_shown)] == [
        True
    ] * 4

    # Deleting the copy of a test keeps the drafts
    test = a_test(main)
    cache.download(main, test, base)
    cache.delete(main, test, base)
    assert current.is_file()


def test_a_draft_found_elsewhere_moves_to_the_drafts_folder(tmp_path):
    import json

    from odyn.app import cache

    main, base = tmp_path / "share", tmp_path / ".odyn"
    old = tmp_path / "elsewhere" / "rois_group_1_alice.draft.json"
    old.parent.mkdir()
    old.write_text(json.dumps({"version": 3, "edits": {"threshold": -1.0}}))
    new = cache.draft_path(main, 1, "rois", "alice", base)

    cache.move_draft(old, new, [8])
    assert not old.is_file()
    assert cache.read_draft(new, 3, [8])["edits"] == {"threshold": -1.0}

    # One here already is the newer: the other only goes
    old.write_text(json.dumps({"version": 3, "edits": {}}))
    cache.move_draft(old, new, [9])
    assert not old.is_file() and cache.read_draft(new, 3, [8]) is not None
    cache.move_draft(old, new, [9])  # none left: nothing to do
