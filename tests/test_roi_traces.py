"""
`Group.save_roi_traces` and `Group.roi_traces`: the traces of ROIs and of
the neuropil around them, on movies known pixel by pixel, the neuropil as
the free pixels nearest each ROI (`neuropil_masks`), and the wheel speed of
each frame from the sync file (`frame_means`); the stimulus onset from the
sync file or, without one, from annotations (`_stimulus_frames`); the file
read without the database (`RoiTraces.read`), and the neuropil taken out
(`corrected`).
"""

import json

import h5py
import numpy as np
import pandas as pd
import pytest
import tifffile

from test_add_mcor_files import FRAMES, HEIGHT, WIDTH, build, write_mcor

from odyn.cluster import groups_with_stale_traces
from odyn.groups import TRACES_VERSION, RoiTraces, neuropil_masks, newest_roi_traces
from odyn.segmentation import Curated, Edits, read_table
from odyn.sync import frame_means

# Where the two ROIs and a cell not kept are (rows, columns)
FIRST = (slice(10, 14), slice(10, 14))
SECOND = (slice(40, 46), slice(50, 55))
OTHER = (slice(10, 14), slice(18, 21))  # near the first, inside its neuropil


def with_onsets(db, frame=2, programs=False):
    """
    Every acquisition of the group with its odor on at `frame` and off 3
    frames later, in bursts 10 s apart in `sync.h5` (at 1 kHz, frames 70
    samples apart); with `programs`, also a trial each, the first two in
    one program and the last in another, and the condition of each: the
    first at baseline, the last under ketamine, the second not noted.
    """
    with db._locked() as con, con:
        con.execute("""
            INSERT INTO method_calls
                ( method_call_id, group_id, user, method_name, module, code
                , parameter_inputs, parameters_used )
                VALUES (900, 0, 'test', 'Database.process_sync', 'odyn.database'
                       , '{}', '{}', '{}');
            """)
        con.execute(
            "INSERT INTO streams (stream_id, exp_id, stream_type, file_path, "
            "method_call_id) VALUES (1, 1, 'sync', 'sync.h5', 900);"
        )

        for acq_id in (1, 2, 3):
            con.execute(
                """
                INSERT INTO sync_blocks
                    ( stream_id, sync_block, acq_id, sync_start_sample
                    , sync_frame_count, sync_frame_period_s, sync_odor_pulses
                    , sync_odor_on_frame, sync_odor_off_frame, method_call_id )
                    VALUES (1, ?, ?, ?, ?, 0.07, 1, ?, ?, 900);
                """,
                [acq_id, acq_id, (acq_id - 1) * 10000, FRAMES, frame, frame + 3],
            )

        if not programs:
            return

        for program_id, name, start in [(1, "pre", "10:00"), (2, "post", "11:00")]:
            con.execute(
                """
                INSERT INTO programs
                    ( program_id, exp_id, program_name, program_type
                    , program_start, program_path )
                    VALUES (?, 1, ?, 'passive', ?, 'program.json');
                """,
                [program_id, name, f"2026-01-01 {start}:00"],
            )

        for acq_id, program_id in [(1, 1), (2, 1), (3, 2)]:
            at = f"2026-01-01 10:0{acq_id}:00"
            con.execute(
                """
                INSERT INTO trials
                    ( trial_id, trial_start, trial_odor_start, trial_odor_end
                    , odor_id, outcome, acq_id, program_id, exp_id )
                    VALUES (?, ?, ?, ?, ?, 'na', ?, ?, 1);
                """,
                [acq_id, at, at, at, acq_id - 1, acq_id, program_id],
            )

        for acq_id, condition in [(1, "baseline"), (3, "ket/xyl")]:
            con.execute(
                """
                INSERT INTO annotations
                    (target_type, target_id, key, value, method_call_id)
                    VALUES ('acquisition', ?, 'condition', ?, 900);
                """,
                [acq_id, condition],
            )


def with_stimulus_annotations(db, onset_s, duration_s):
    """
    The annotations that time a stimulus with no sync file, registered, and
    written on the one experiment.
    """
    for key in ("stim_onset_s", "stim_duration_s"):
        db.add_annotation_key(
            applies_to="experiment",
            key=key,
            label=key,
            value_type="real",
            unit="s",
            description="A stimulus at a fixed time",
        )

    db.add_annotations(
        target_type="experiment",
        target_id=1,
        values={"stim_onset_s": onset_s, "stim_duration_s": duration_s},
    )


def write_sync(path, samples, bursts=(), rate=1000):
    """
    A sync file laid out as the rig writes it, its wheel speed the time, and
    on its frame clock a short pulse at each edge of `bursts` (samples).
    """
    encoder = np.zeros((samples, 3), np.float32)
    encoder[:, 2] = np.arange(samples) / rate
    clock = np.zeros(samples, np.float32)

    for edge in np.concatenate([np.asarray(edges) for edges in bursts] or [[]]):
        clock[int(edge) : int(edge) + 5] = 5.0

    with h5py.File(path, "w") as handle:
        handle.attrs["rate_hz"] = rate
        handle.create_dataset("2pFrameSync", data=clock)
        channel = handle.create_dataset("encoder", data=encoder)
        channel.attrs["column_names"] = ["EncoderA", "EncoderB", "Velocity"]


def movie(acq_id: int) -> np.ndarray:
    """
    Frames of acquisition `acq_id`: the background at `10 * acq_id`, the
    first ROI at `100 + frame`, the second at `200 + frame`, and the cell
    not kept far brighter, so a neuropil that took it would show.
    """
    frames = np.full((FRAMES, HEIGHT, WIDTH), 10.0 * acq_id, np.float32)

    for frame in range(FRAMES):
        frames[frame][FIRST] = 100 + frame
        frames[frame][SECOND] = 200 + frame
        frames[frame][OTHER] = 5000

    return frames


@pytest.fixture
def group(tmp_path):
    """A group of three approved acquisitions with odor onsets and ROIs."""
    return make_group(tmp_path)


@pytest.fixture
def behaving(tmp_path):
    """
    The group of `group` with its trials, in two programs, and a sync file
    that ends during the last acquisition, after 4 of its frames.
    """
    edges = [start + 70 * np.arange(FRAMES) for start in (0, 10000, 20000)]
    write_sync(tmp_path / "sync.h5", 20000 + 4 * 70, [e[e < 20280] for e in edges])

    return make_group(tmp_path, programs=True)


def make_group(tmp_path, programs=False, onsets=True):
    db, group = build(tmp_path)

    if onsets:
        with_onsets(db, programs=programs)  # before the group reads its tables

    for acq_id in (1, 2, 3):
        tifffile.imwrite(write_mcor(tmp_path, acq_id), movie(acq_id))

    group.add_mcor_files()
    group.approve_mcor_files()

    labels = np.zeros((HEIGHT, WIDTH), np.uint32)
    labels[FIRST], labels[SECOND] = 1, 2
    cells = labels > 0
    cells[OTHER] = True
    table = pd.DataFrame(
        {"label": [1, 2], "kind": ["cellpose", "image"], "pixels": [16, 30]}
    )
    curated = Curated(labels, cells, table, Edits(), "fingerprint")
    curated.write(tmp_path / "rois.h5", user="alice")
    group.import_mask(mask_path="rois.h5")

    return group


def test_the_traces_of_rois_and_their_neuropil_are_saved_per_call(group):
    path = group.save_roi_traces(photobleach_window_s=0.0)
    assert path.name.endswith(
        f"_roi_traces_{group.latest_calls('save_roi_traces').index[0]}.h5"
    )

    traces = group.roi_traces()
    assert traces.F.shape == traces.Fneu.shape == (3, FRAMES, 2)
    np.testing.assert_array_equal(traces.times * 14.0, np.arange(-2, FRAMES - 2))

    # Each ROI its own pixels, frame by frame; the neuropil only background,
    # whatever the cell not kept next to the first ROI does
    np.testing.assert_allclose(traces.F[:, :, 0], [100 + np.arange(FRAMES)] * 3)
    np.testing.assert_allclose(traces.F[:, :, 1], [200 + np.arange(FRAMES)] * 3)
    np.testing.assert_allclose(traces.Fneu[:, 0, 0], [10, 20, 30])
    np.testing.assert_allclose(traces.Fneu[:, :, 1], traces.Fneu[:, :, 0])

    # The table of the mask file, with the pixels of each neuropil
    assert list(traces.rois["kind"]) == ["cellpose", "image"]
    assert (traces.rois["neuropil_pixels"] >= 350).all()  # 1 um/px: 350 um2
    assert "odor" in traces.acquisitions.columns  # no trials here: empty

    with h5py.File(path) as handle:
        assert list(handle["odor_ids"]) == [-1, -1, -1]
        assert list(handle["odors"].asstr()[()]) == ["", "", ""]
        assert list(handle["conditions"].asstr()[()]) == ["", "", ""]
        assert json.loads(handle.attrs["neuropil"]) == {
            "gap_um": 2.0,
            "area_um2": 350.0,
            "um_per_px": [1.0, 1.0],
        }
        assert handle.attrs["version"] == TRACES_VERSION

    # No sync file here, so no wheel speed; the file is up to date
    assert np.isnan(traces.wheel).all()
    assert groups_with_stale_traces(group.db) == []

    # A second call keeps the first file; the last one is read
    again = group.save_roi_traces(photobleach_window_s=0.0)
    assert again != path and path.is_file()
    assert group.roi_traces().method_call_id > traces.method_call_id

    # The approval read is linked to the call, as the mask is
    calls = group.latest_calls("save_roi_traces")
    consumed = calls["consumed_calls"].iloc[0]
    imported = group.latest_calls("import_mask").index[0]
    approved = group.latest_calls("approve_mcor_files").index[0]
    assert {int(imported), int(approved)} <= set(consumed)


def test_the_traces_keep_the_wheel_speed_and_the_odor_and_program_of_each(
    behaving,
):
    path = behaving.save_roi_traces(photobleach_window_s=0.0)
    traces = behaving.roi_traces()

    # The mean wheel speed of each frame kept (the time here), bursts 10 s
    # apart; none once the recording has ended
    starts = np.array([[0], [10000], [20000]])
    expected = (starts + 70 * np.arange(FRAMES) + 34.5) / 1000
    expected[2, 4:] = np.nan
    np.testing.assert_allclose(traces.wheel, expected, rtol=1e-5)

    # Off 3 frames after it was on, at 14 frames a second
    np.testing.assert_allclose(traces.odor_off, [3 / 14] * 3)

    with h5py.File(path) as handle:
        assert list(handle["odors"].asstr()[()]) == [
            "mineral oil",
            "eugenol",
            "methyl salicylate",
        ]
        assert list(handle["program_ids"]) == [1, 1, 2]
        programs = read_table(handle["programs"])
        assert list(programs["program_name"]) == ["pre", "post"]
        assert list(handle["conditions"].asstr()[()]) == ["baseline", "", "ket/xyl"]


def test_without_a_sync_file_the_annotations_time_the_stimulus(tmp_path):
    group = make_group(tmp_path, onsets=False)

    # Nothing says when: no acquisition can be aligned
    stimulus = group._stimulus_frames([1, 2, 3])
    assert stimulus["on"].isna().all() and list(stimulus["source"]) == [""] * 3

    with pytest.raises(RuntimeError, match="stim_onset_s"):
        group.save_roi_traces(photobleach_window_s=0.0)

    # At 14 frames a second, on during frame 2 and off from frame 5 on, as
    # the sync file of the other tests has it
    with_stimulus_annotations(group.db, 2 / 14, 3 / 14)
    group.save_roi_traces(photobleach_window_s=0.0)
    traces = group.roi_traces()
    np.testing.assert_array_equal(traces.times * 14.0, np.arange(-2, FRAMES - 2))
    np.testing.assert_allclose(traces.F[:, :, 0], [100 + np.arange(FRAMES)] * 3)
    np.testing.assert_allclose(traces.odor_off, [3 / 14] * 3)
    assert np.isnan(traces.wheel).all()

    call_id = group.latest_calls("save_roi_traces").index[0]
    used = group.db.method_calls.loc[call_id, "parameters_used"]
    assert used["onsets"] == {"annotations": 3}


def test_a_stimulus_between_frame_edges_takes_every_frame_it_touches(tmp_path):
    group = make_group(tmp_path, onsets=False)

    # On at frame 2.8 and off at 6.3: during frame 2, and gone from frame 7
    with_stimulus_annotations(group.db, 0.2, 0.25)
    stimulus = group._stimulus_frames([1])
    assert (stimulus.loc[1, "on"], stimulus.loc[1, "off"]) == (2, 7)
    assert stimulus.loc[1, "source"] == "annotations"


def test_the_sync_file_times_the_stimulus_over_the_annotations(group):
    with_stimulus_annotations(group.db, 4 / 14, 1 / 14)
    stimulus = group._stimulus_frames([1, 2, 3])
    assert list(stimulus["on"]) == [2, 2, 2] and list(stimulus["off"]) == [5, 5, 5]
    assert list(stimulus["source"]) == ["sync"] * 3


def test_a_traces_file_reads_the_same_without_the_database(behaving):
    path = behaving.save_roi_traces(photobleach_window_s=0.0)
    traces, described = RoiTraces.read(path), behaving.roi_traces()
    np.testing.assert_array_equal(traces.F, described.F)
    np.testing.assert_array_equal(traces.wheel, described.wheel)
    assert traces.method_call_id == described.method_call_id

    # The odor, program, and condition of each acquisition, as the file has
    # them, and as the database has them
    assert list(traces.acquisitions["odor"]) == [
        "mineral oil",
        "eugenol",
        "methyl salicylate",
    ]
    assert list(traces.acquisitions["odor_id"]) == [0, 1, 2]
    assert list(traces.acquisitions["program_id"]) == [1, 1, 2]
    conditions = ["baseline", "", "ket/xyl"]  # the second none
    assert list(traces.acquisitions["condition"].fillna("")) == conditions
    assert list(described.acquisitions["condition"].fillna("")) == conditions
    assert list(traces.programs["program_name"]) == ["pre", "post"]
    assert list(described.programs["program_name"]) == ["pre", "post"]
    assert (traces.group_id, traces.version) == (behaving.group_id, TRACES_VERSION)
    assert traces.neuropil == {
        "gap_um": 2.0,
        "area_um2": 350.0,
        "um_per_px": [1.0, 1.0],
    }

    # Found by its name, the newest one
    again = behaving.save_roi_traces(photobleach_window_s=0.0)
    main, group_id = behaving.db.main_folder, behaving.group_id
    assert newest_roi_traces(main, None, group_id) == again
    assert newest_roi_traces(main, None, group_id + 1) is None
    assert newest_roi_traces(main, "elsewhere", group_id) is None


def test_the_neuropil_is_taken_out_before_the_z_scores():
    traces = RoiTraces(
        F=np.array([[[1.0, 5.0], [3.0, 5.0], [10.0, 6.0]]], np.float32),
        times=np.array([-2.0, -1.0, 0.0]),
        roi_labels=np.array([1, 2]),
        acquisitions=pd.DataFrame(index=[1]),
        frame_rate=1.0,
        mask_path="rois.h5",
        method_call_id=1,
        Fneu=np.array([[[0.0, np.nan], [2.0, np.nan], [4.0, np.nan]]], np.float32),
    )

    # Half the neuropil out: 1, 2, 8 against the mean and spread of 1, 2;
    # the second ROI has no neuropil, so nothing to compare
    z = traces.z_scores(neuropil=0.5)
    np.testing.assert_allclose(z[0, :, 0], (np.array([1, 2, 8]) - 1.5) / 0.5**0.5)
    assert np.isnan(z[0, :, 1]).all()
    np.testing.assert_allclose(traces.corrected(0.5)[0, :, 0], [1, 2, 8])

    # None out by default, nor for 0 (a copy of F)
    np.testing.assert_allclose(
        traces.z_scores()[0, :, 0], (np.array([1, 3, 10]) - 2) / 2**0.5
    )
    assert traces.corrected(0.0) is not traces.F
    np.testing.assert_array_equal(traces.corrected(0.0), traces.F)


def test_traces_saved_by_an_older_version_are_listed_as_stale(group):
    path = group.save_roi_traces(photobleach_window_s=0.0)

    with h5py.File(path, "r+") as handle:  # as saved before the wheel speed
        del handle.attrs["version"]

    [(group_id, where, version, user)] = groups_with_stale_traces(group.db)
    assert (group_id, version) == (group.group_id, 1) and where and user


def test_frame_means_take_the_samples_of_each_frame_until_the_recording_ends(
    tmp_path,
):
    path = tmp_path / "sync.h5"
    even = 100 + 70 * np.arange(5)
    uneven = 460 + np.array([0, 70, 141, 211, 282, 352])  # 70.4 samples apart
    write_sync(path, 1000, [even, uneven, [900, 970, 1040]])

    # Frames 70 samples apart, of which 2 to 4 are wanted
    [means] = frame_means(path, "encoder", "Velocity", [(100, 5, 0.07, 2, 5)])
    np.testing.assert_allclose(means, (100 + 70 * np.arange(2, 5) + 34.5) / 1000)

    # Each frame from its own edge, though the median period says 70 samples;
    # the last as long as the average
    [drifting] = frame_means(path, "encoder", "Velocity", [(460, 6, 0.07, 0, 6)])
    bounds = np.append(uneven, uneven[-1] + 70)
    np.testing.assert_allclose(drifting, (bounds[:-1] + bounds[1:] - 1) / 2000)

    # From sample 900, only the first frame ends before the recording does
    [late] = frame_means(path, "encoder", "Velocity", [(900, 3, 0.07, 0, 3)])
    assert np.isfinite(late[0]) and np.isnan(late[1:]).all()

    with pytest.raises(ValueError):
        frame_means(path, "encoder", "Speed", [(100, 5, 0.07, 0, 1)])


def nearest(labels, cells, gap, count=None):
    """
    What `neuropil_masks` should take for ROI 1, from the distances over the
    whole image: the `count` free pixels nearest past `gap`, and any as near
    as the last of them (all of them for `None`).
    """
    from scipy import ndimage as ndi

    distance = ndi.distance_transform_edt(labels != 1)
    allowed = (labels == 0) & ~cells & (distance > gap)

    if count is None:
        return allowed

    return allowed & (distance <= np.sort(distance[allowed])[count - 1])


def taken(indices, shape):
    mask = np.zeros(shape, bool)
    mask.flat[indices] = True

    return mask


def test_the_neuropil_is_the_free_pixels_nearest_past_a_gap():
    labels = np.zeros((40, 40), np.uint32)
    labels[18:22, 18:22] = 1
    labels[2:5, 2:5] = 2  # another ROI
    cells = np.zeros((40, 40), bool)
    cells[18:22, 24:28] = True

    [near] = neuropil_masks(labels, [1], cells, gap=2, area=100)
    np.testing.assert_array_equal(
        taken(near, labels.shape), nearest(labels, cells, 2, 100)
    )
    assert len(near) >= 100

    # In um: on pixels of 0.5 um, 1 um is 2 pixels and 25 um2 is 100
    [fine] = neuropil_masks(labels, [1], cells, gap=1, area=25, sampling=(0.5, 0.5))
    np.testing.assert_array_equal(np.sort(fine), np.sort(near))

    # Among other cells it reaches farther, still taking the nearest
    crowd = np.zeros((40, 40), bool)
    crowd[6:34, 6:34] = True
    crowd[labels == 1] = False
    [far] = neuropil_masks(labels, [1], crowd, gap=2, area=100)
    np.testing.assert_array_equal(
        taken(far, labels.shape), nearest(labels, crowd, 2, 100)
    )

    # Asked for more than the image has, it takes all it can; a missing
    # label has none
    [whole, none] = neuropil_masks(labels, [1, 5], cells, gap=2, area=10**6)
    np.testing.assert_array_equal(taken(whole, labels.shape), nearest(labels, cells, 2))
    assert len(none) == 0
