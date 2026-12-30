"""
Sync files: the pure decode in `odyn.sync`, then `Database.process_sync`
matching bursts to acquisitions and trials, and storing the pupil videos of
a camera on the frame clock.
"""

from datetime import datetime, timedelta

import h5py
import numpy as np
import pandas as pd
import pytest

from odyn import Database
from odyn.database import DT_FORMAT, SyncFlag
from odyn.sync import decode, frame_onsets, pulses, read_header, split_bursts
from generate_sync import BASELINE_S, ODOR_S, RATE_HZ, generate_sync

START = datetime(2026, 1, 1, 10, 0, 0)
FRAMES = 64
FRAME_RATE = 14.0


# --------------------------------------------------------------------------- #
# The decode
# --------------------------------------------------------------------------- #


def test_edges_and_pulses(tmp_path):
    signal = np.array([0, 0, 5, 5, 0, 5, 0, 0, 5, 5], np.float32)

    assert pulses(signal).tolist() == [
        [2, 4],
        [5, 6],
    ]  # the open-ended last one is dropped
    assert pulses(np.array([5, 5, 0, 0, 5, 0], np.float32)).tolist() == [[4, 5]]

    onsets = frame_onsets(np.array([0, 5, 0, 5, 0, 0, 0, 0, 5, 0], np.float32), 1000)
    assert list(onsets) == [1, 8]  # 3 and 1 are 2 ms apart: a bounce

    assert [list(b) for b in split_bursts(np.array([0, 10, 20, 5000, 5010]), 1000)] == [
        [0, 10, 20],
        [5000, 5010],
    ]


def test_a_burst_decodes_to_frames_and_residuals(tmp_path):
    truth = generate_sync(tmp_path / "sync.h5", acquisitions=2, frames=FRAMES)
    decoded = decode(tmp_path / "sync.h5")

    assert not decoded.header.interrupted
    assert decoded.header.rate_hz == RATE_HZ
    assert decoded.header.start_time == START
    assert decoded.header.n_samples == truth["n_samples"]
    assert decoded.header.attributes["file"]["mouse"] == "m001"
    assert decoded.header.attributes["encoder"]["wheel_diam_cm"] == 15.24

    assert len(decoded.blocks) == 2 and not decoded.fragments

    block, record = decoded.blocks[0], truth["bursts"][0]
    period = truth["period"]

    assert block.start_sample == record["start"]
    assert block.frame_count == FRAMES
    assert block.frame_period_s == pytest.approx(period / RATE_HZ)
    assert block.odor_pulses == 1
    assert block.camera_frames > 0

    # The valve opened during frame 21 (1.5 s at 14 Hz), a bit after it began
    on, off = record["pulse"]
    assert block.odor_on_frame == (on - record["start"]) // period
    assert block.odor_on_residual_s == pytest.approx(
        ((on - record["start"]) % period) / RATE_HZ
    )
    assert 0 <= block.odor_on_residual_s < period / RATE_HZ

    # ...and the first frame with it closed comes ODOR_S later
    assert block.odor_off_frame == int(np.ceil((off - record["start"]) / period))
    assert decoded.time_at(block.odor_on_sample) == START + timedelta(
        seconds=on / RATE_HZ
    )


def test_short_bursts_are_fragments(tmp_path):
    generate_sync(tmp_path / "sync.h5", acquisitions=3, fragments=2, trailing_bursts=1)
    decoded = decode(tmp_path / "sync.h5")

    assert [b.frame_count for b in decoded.blocks] == [FRAMES] * 3
    assert [b.sync_block for b in decoded.blocks] == [0, 2, 4]
    assert len(decoded.fragments) == 3
    assert all(f.odor_pulses == 0 for f in decoded.fragments)


def test_an_interrupted_file_still_reads(tmp_path):
    truth = generate_sync(tmp_path / "sync.h5", acquisitions=2, interrupted=True)
    header = read_header(tmp_path / "sync.h5")

    assert header.interrupted
    assert header.stop_time is None
    assert header.n_samples == truth["n_samples"]  # from the data, not the attrs
    assert len(decode(tmp_path / "sync.h5").blocks) == 2


# --------------------------------------------------------------------------- #
# Matching into the database
# --------------------------------------------------------------------------- #


def build(
    tmp_path,
    truth,
    *,
    acquisitions=None,
    trials=None,
    frames_per_slice=FRAMES,
    exp_type="loop",
    clock_ms=100,
    drop=(),
    late_acquisitions=0,
    late_trials=0,
):
    """
    A database with one experiment whose acquisitions and trials line up with
    `truth`, as ScanImage and the olfactometer would have logged them (a grab
    has no trials). The ScanImage clock runs `clock_ms` ahead; `drop` leaves
    out the TIFFs of those bursts (by index); `late_acquisitions` and
    `late_trials` add some after the last burst, with nothing in the file.
    """
    db = Database(tmp_path, can_create=True, user="tester")
    db.set_mouse(mouse_id=1)
    db.add_session(mouse_id=1, session_date="2026-01-01")

    starts = [
        START + timedelta(seconds=b["start"] / RATE_HZ)
        for b in truth["bursts"]
        if b["frames"] == FRAMES
    ]
    pulses_at = [
        START + timedelta(seconds=b["pulse"][0] / RATE_HZ)
        for b in truth["bursts"]
        if b["pulse"] is not None
    ]

    if acquisitions is not None:
        starts = starts[:acquisitions]
    if trials is not None:
        pulses_at = pulses_at[:trials]

    starts = [at for index, at in enumerate(starts) if index not in drop]
    spacing = timedelta(minutes=1)
    starts += [starts[-1] + spacing * (n + 1) for n in range(late_acquisitions)]
    pulses_at += [pulses_at[-1] + spacing * (n + 1) for n in range(late_trials)]

    with db._writing() as cur:
        cur.execute(
            """
            INSERT INTO experiments
                ( exp_id, session_id, exp_number, exp_path, exp_start
                , height_px, width_px, height_um, width_um, frames_per_slice
                , frame_rate, objective, exp_type
                ) VALUES (1, 1, 1, '20260101/m001/e1', ?
                         , 1, 1, 1, 1, ?, ?, 20, ?);
            """,
            [START.strftime(DT_FORMAT), frames_per_slice, FRAME_RATE, exp_type],
        )

        for index, at in enumerate(starts):
            cur.execute(
                "INSERT INTO acquisitions "
                "(acq_id, exp_id, acq_start, raw_path, frame_count) "
                "VALUES (?, 1, ?, ?, ?);",
                [
                    index + 1,
                    (at + timedelta(milliseconds=clock_ms)).strftime(DT_FORMAT),
                    f"raw/{index}.tif",
                    frames_per_slice,
                ],
            )

        if exp_type == "grab":
            return db

        cur.execute(
            "INSERT INTO programs (program_id, exp_id, program_name, program_type, "
            "program_start, program_path) VALUES (1, 1, 'p', 'passive', ?, 'events.csv');",
            [START.strftime(DT_FORMAT)],
        )

        for index, at in enumerate(pulses_at):
            cur.execute(
                """
                INSERT INTO trials
                    ( trial_id, trial_start, trial_odor_start, trial_odor_end
                    , odor_id, outcome, program_id, exp_id
                    ) VALUES (?, ?, ?, ?, 1, 'na', 1, 1);
                """,
                [
                    index + 1,
                    (at - timedelta(seconds=BASELINE_S)).strftime(DT_FORMAT),
                    at.strftime(DT_FORMAT),
                    (at + timedelta(seconds=ODOR_S)).strftime(DT_FORMAT),
                ],
            )

    return db


def test_bursts_are_matched_to_acquisitions_and_trials(tmp_path):
    sync = tmp_path / "20260101/m001/e1/sync/m001_e1.h5"
    truth = generate_sync(sync, acquisitions=4)
    db = build(tmp_path, truth)

    db.process_sync(exp_id=1)

    stream = db.streams.iloc[0]
    assert stream["file_path"] == "20260101/m001/e1/sync/m001_e1.h5"
    assert stream["rate_hz"] == RATE_HZ
    assert stream["start_time"] == START
    assert stream["attributes"]["file"]["experiment"] == "e1"

    blocks = db.sync_blocks
    assert list(blocks.index) == [1, 2, 3, 4]
    assert list(blocks["sync_block"]) == [0, 1, 2, 3]
    assert (blocks["sync_frame_count"] == FRAMES).all()
    assert (blocks["sync_odor_pulses"] == 1).all()
    assert blocks["clock_offset_ms"].round().eq(100).all()

    # The join lands the odor frame on the acquisition
    acquisitions = db.acquisitions
    assert acquisitions["sync_odor_on_frame"].notna().all()
    assert acquisitions.loc[1, "sync_odor_start"] == START + timedelta(
        seconds=truth["bursts"][0]["pulse"][0] / RATE_HZ
    )

    assert list(db.trials["acq_id"]) == [1, 2, 3, 4]
    assert db.acquisition_trials["trial_id"].notna().all()

    call = db.latest_calls("process_sync").iloc[0]
    assert call["call_flag"] == 0
    assert call["output_blocks"] == 4 and call["output_matched_trials"] == 4


def test_a_rerun_replaces_what_the_first_wrote(tmp_path):
    sync = tmp_path / "20260101/m001/e1/sync/m001_e1.h5"
    truth = generate_sync(sync, acquisitions=3)
    db = build(tmp_path, truth)

    db.process_sync(exp_id=1)
    db.process_sync(exp_id=1)

    assert len(db.streams) == 1
    assert len(db.sync_blocks) == 3
    assert list(db.trials["acq_id"]) == [1, 2, 3]

    (stream_id,) = db.streams.index
    assert (db.sync_blocks["stream_id"] == stream_id).all()


def test_a_linked_sync_file_is_read_where_the_link_is(tmp_path):
    # A test folder that links to the real files: the link's path is stored
    real = tmp_path / "real" / "m001_e1.h5"
    truth = generate_sync(real, acquisitions=2)
    main = tmp_path / "tests"
    db = build(main, truth)
    link = main / "20260101/m001/e1/sync/m001_e1.h5"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(real)

    db.process_sync(exp_id=1)

    assert db.streams.iloc[0]["file_path"] == "20260101/m001/e1/sync/m001_e1.h5"
    assert list(db.trials["acq_id"]) == [1, 2]


def test_the_file_is_found_or_named(tmp_path):
    truth = generate_sync(tmp_path / "elsewhere/rec.h5", acquisitions=2)
    db = build(tmp_path, truth)

    with pytest.raises(RuntimeError, match="No sync file in"):
        db.process_sync(exp_id=1)

    assert db.latest_calls("process_sync").iloc[0]["call_flag"] & SyncFlag.NO_SYNC_FILE

    db.process_sync(exp_id=1, sync_path="elsewhere/rec.h5")
    assert len(db.sync_blocks) == 2

    generate_sync(tmp_path / "20260101/m001/e1/sync/a.h5", acquisitions=2)
    generate_sync(tmp_path / "20260101/m001/e1/sync/b.h5", acquisitions=2)

    with pytest.raises(RuntimeError, match="2 H5 files"):
        db.process_sync(exp_id=1)


def test_what_cannot_be_paired_is_refused_before_writing(tmp_path):
    sync = tmp_path / "20260101/m001/e1/sync/m001_e1.h5"
    truth = generate_sync(sync, acquisitions=4)

    # A TIFF with no burst at its time
    db = build(tmp_path, truth, late_acquisitions=1)
    with pytest.raises(RuntimeError, match="Acquisitions 5 of 5 have no corresponding"):
        db.process_sync(exp_id=1)
    assert len(db.streams) == 0
    assert (
        db.latest_calls("process_sync").iloc[0]["call_flag"]
        & SyncFlag.BLOCK_COUNT_MISMATCH
    )

    # An odor burst with no trial at its time
    db.path.unlink()
    db = build(tmp_path, truth, trials=3)
    with pytest.raises(RuntimeError, match="Bursts 3 have an odor pulse but no"):
        db.process_sync(exp_id=1)
    assert (
        db.latest_calls("process_sync").iloc[0]["call_flag"]
        & SyncFlag.TRIAL_COUNT_MISMATCH
    )


def test_a_burst_without_a_tiff_and_trials_without_imaging(tmp_path):
    # As on 2026-11-04: a partial TIFF deleted (burst 2 has none), and the
    # olfactometer going on after ScanImage stopped (two trials, no burst)
    sync = tmp_path / "20260101/m001/e1/sync/m001_e1.h5"
    truth = generate_sync(sync, acquisitions=5)
    db = build(tmp_path, truth, drop=(2,), late_trials=2)

    db.process_sync(exp_id=1)

    call = db.latest_calls("process_sync").iloc[0]
    assert call["call_flag"] & SyncFlag.UNMATCHED_BURSTS
    assert call["call_flag"] & SyncFlag.NO_ACQ_TRIALS
    assert call["output_unpaired_blocks"] == [2]
    assert call["output_unimaged_trials"] == [3, 6, 7]
    assert call["output_matched_trials"] == 4

    # Every pair after the gap is the right one, not shifted
    assert list(db.sync_blocks["sync_block"]) == [0, 1, 3, 4]
    assert list(db.trials["acq_id"].fillna(0).astype(int)) == [1, 2, 0, 3, 4, 0, 0]


def test_clocks_far_apart_still_pair_right(tmp_path):
    # More than the spacing between bursts (the ScanImage clock drifts about a
    # second a day): pairing by the nearest burst would shift every pair
    sync = tmp_path / "20260101/m001/e1/sync/m001_e1.h5"
    truth = generate_sync(sync, acquisitions=6)
    db = build(tmp_path, truth, clock_ms=23_000, drop=(0,))

    db.process_sync(exp_id=1)

    assert list(db.sync_blocks["sync_block"]) == [1, 2, 3, 4, 5]
    assert db.sync_blocks["clock_offset_ms"].round().eq(23_000).all()
    call = db.latest_calls("process_sync").iloc[0]
    assert call["call_flag"] & SyncFlag.CLOCK_SKEW


def test_what_is_off_is_flagged_but_stored(tmp_path):
    sync = tmp_path / "20260101/m001/e1/sync/m001_e1.h5"
    truth = generate_sync(
        sync,
        acquisitions=4,
        fragments=1,
        trailing_bursts=2,
        interrupted=True,
        camera_until=8.0,
        missing_pulse_in=(3,),
    )
    db = build(tmp_path, truth, frames_per_slice=FRAMES + 1)

    db.process_sync(exp_id=1)

    flag = db.latest_calls("process_sync").iloc[0]["call_flag"]
    for expected in (
        SyncFlag.INTERRUPTED,
        SyncFlag.FRAGMENTS,
        SyncFlag.ODOR_PULSES,
        SyncFlag.NO_CAMERA,
        SyncFlag.FRAME_COUNT,
    ):
        assert flag & expected, expected

    assert not flag & SyncFlag.CLOCK_SKEW

    blocks = db.sync_blocks
    assert len(blocks) == 4
    assert blocks.loc[4, "sync_odor_pulses"] == 0
    assert (
        blocks.loc[4, "sync_odor_on_frame"] != blocks.loc[4, "sync_odor_on_frame"]
    )  # NaN
    assert blocks.loc[1, "sync_camera_frames"] > 0
    assert blocks.loc[4, "sync_camera_frames"] == 0
    assert pd.isna(db.streams.iloc[0]["stop_time"])

    # Three trials for the three bursts with a pulse
    assert list(db.trials["acq_id"]) == [1, 2, 3]


def test_clock_skew_is_flagged(tmp_path):
    sync = tmp_path / "20260101/m001/e1/sync/m001_e1.h5"
    truth = generate_sync(sync, acquisitions=2, start=START + timedelta(minutes=1))
    db = build(tmp_path, truth)

    db.process_sync(exp_id=1)

    assert db.latest_calls("process_sync").iloc[0]["call_flag"] & SyncFlag.CLOCK_SKEW
    assert db.sync_blocks["clock_offset_ms"].round().eq(-59900).all()


# --------------------------------------------------------------------------- #
# Grabs
# --------------------------------------------------------------------------- #


def test_a_grabs_burst_is_its_acquisition(tmp_path):
    sync = tmp_path / "20260101/m001/e1/sync/m001_e1.h5"
    truth = generate_sync(sync, acquisitions=1, missing_pulse_in=(0,))
    db = build(tmp_path, truth, exp_type="grab")

    db.process_sync(exp_id=1)

    assert db.streams.iloc[0]["exp_id"] == 1
    assert db.acquisitions.loc[1, "sync_block"] == 0
    assert db.acquisitions.loc[1, "sync_frame_count"] == FRAMES

    # No trials to match, and none expected
    call = db.latest_calls("process_sync").iloc[0]
    assert call["call_flag"] == 0
    assert call["output_matched_trials"] == 0


def test_an_odor_pulse_during_a_grab_is_flagged(tmp_path):
    sync = tmp_path / "20260101/m001/e1/sync/m001_e1.h5"
    truth = generate_sync(sync, acquisitions=1)  # a valve pulse in it
    db = build(tmp_path, truth, exp_type="grab")

    db.process_sync(exp_id=1)

    flag = db.latest_calls("process_sync").iloc[0]["call_flag"]
    assert flag & SyncFlag.ODOR_PULSES
    assert not flag & SyncFlag.NO_TRIALS


# --------------------------------------------------------------------------- #
# Pupil videos
# --------------------------------------------------------------------------- #

VIDEO_QUERY = """
    SELECT v.file_path, v.rate_hz, v.n_samples, s.sync_block, s.acq_id
    FROM streams AS v
    JOIN sync_blocks AS s
      ON s.stream_id = json_extract(v.attributes, '$.sync_stream_id')
     AND s.sync_block = json_extract(v.attributes, '$.sync_block')
    WHERE v.stream_type = 'pupil_video'
    ORDER BY s.sync_block;
"""


def with_camera(tmp_path, videos=True, **options):
    """
    A loop recorded with the camera on the frame clock, and its videos on
    the share as the recorder puts them there (unless not `videos`).
    """
    pytest.importorskip("imageio_ffmpeg")
    from test_camera_video import write_raw

    from odyn.camera_video import convert

    sync = tmp_path / "20260101/m001/e1/sync/m001_e1.h5"
    truth = generate_sync(sync, acquisitions=3, locked_camera=True, **options)

    with h5py.File(sync, "r+") as f:
        f.attrs["camera_trigger"] = "FrameStart/Line1/RisingEdge"
        f.attrs["camera_bit_depth"] = 12
        f.attrs["camera_exposure_ms"] = 1.005

    if videos:
        raw = tmp_path / "raw"
        write_raw(raw, len(truth["camera"]))
        convert(sync, raw, tmp_path / "20260101/m001/e1/camera")

    return build(tmp_path, truth)


def test_each_video_is_stored_with_the_acquisition_of_its_burst(tmp_path):
    db = with_camera(tmp_path)
    db.process_sync(exp_id=1)

    videos = db.from_query(VIDEO_QUERY)
    assert list(videos["file_path"]) == [
        f"20260101/m001/e1/camera/m001_e1_burst00{n}.mp4" for n in range(3)
    ]
    assert list(videos["acq_id"]) == [1, 2, 3]
    assert (videos["n_samples"] == FRAMES).all()
    assert videos["rate_hz"].round().eq(FRAME_RATE).all()

    call = db.latest_calls("process_sync").iloc[0]
    assert call["call_flag"] == 0 and call["output_videos"] == 3
    assert db.annotations_for("experiment").loc[1, "camera_exposure_ms"] == 1.005

    # Processed again, the videos are replaced, not added. A project need not
    # keep the exposure
    db.retire_annotation_key(applies_to="experiment", key="camera_exposure_ms")
    db.process_sync(exp_id=1)
    assert len(db.from_query(VIDEO_QUERY)) == 3
    assert len(db.annotations.query("key == 'camera_exposure_ms'")) == 1


def test_a_camera_that_missed_frames_or_videos_not_copied_are_flagged(tmp_path):
    db = with_camera(tmp_path, camera_misses=((1, 10),))
    db.process_sync(exp_id=1)
    flag = db.latest_calls("process_sync").iloc[0]["call_flag"]
    assert flag & SyncFlag.CAMERA_FRAMES and not flag & SyncFlag.NO_VIDEOS
    assert len(db.from_query(VIDEO_QUERY)) == 3  # stored all the same

    db = with_camera(tmp_path / "no videos", videos=False)
    db.process_sync(exp_id=1)
    flag = db.latest_calls("process_sync").iloc[0]["call_flag"]
    assert flag & SyncFlag.NO_VIDEOS and not flag & SyncFlag.CAMERA_FRAMES
    assert db.from_query(VIDEO_QUERY).empty
