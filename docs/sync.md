# The sync file

The recorder tab of the app records, for every experiment, one HDF5 file of
what the rig DAQ board saw: the 2P frame clock, the odor valve, the pupil
camera strobe, the respiration probe, and the wheel encoder, all on one clock.
`Database.process_sync` reads it to tie the acquisitions to their trials and
stimuli, and the ROI traces take the wheel speed from it. When the pupil
camera recorded with it, its frames end up as videos beside it, one per
acquisition. This page is for reading the file and the videos from other
code: what they hold, what was assumed in making them, and what the database
keeps of them.

## Where it is

```
<main folder>/<session folder>/<experiment>/sync/<mouse>_<experiment>_<start>.h5
<main folder>/<session folder>/<experiment>/camera/<sync file name>_burst<NNN>.mp4
<main folder>/<session folder>/<experiment>/camera/<sync file name>_camera.json
```

For example `20261218/m442/e1/sync/m442_e1_2026-12-18_14-02-11.h5`, where
`<start>` is when the recording started (the clock of the olfactometer PC).
An experiment has one sync file in use, one replaced by a later recording is
renamed `.replaced-<name>`, which every reader in ODyn passes over. The sync
file is renamed as the new recording starts (or at Submit, if it was not on
the share yet), and its videos and table at Submit, once they are on the
share. They are kept only if needed, deleting them loses nothing ODyn uses.

The app writes the file on the olfactometer PC first and copies it to the
share at Stop, so a file on the share is complete.

## Reading it

With h5py:

```python
import h5py

with h5py.File(path, "r") as f:
    rate = f.attrs["rate_hz"]  # samples per second, 5000
    frames = f["2pFrameSync"][()]  # volts, one per sample
    speed = f["encoder"][:, 2]  # cm/s
```

With ODyn, `odyn.sync.read_channel(path, name)` gives a channel (the first
column of a 2-D one), `read_header(path)` the attributes, and `decode(path)`
the acquisitions as below.

In MATLAB, `h5read` gives the axes in reverse order:

```matlab
encoder = h5read(path, '/encoder')';  % sample x column
rate = h5readatt(path, '/', 'rate_hz');
```

Sample `i` is at `i / rate_hz` seconds from `start_time`.

## Contents

| Name | Shape and type | What it is |
|---|---|---|
| `2pFrameSync` | sample, float32 | The ScanImage frame clock (V): high during a frame, low during the flyback |
| `odorPulse` | sample, float32 | The olfactometer odor line (V): high while the valve is open |
| `cameraFrameSync` | sample, float32 | The camera exposure strobe (V): a pulse for each frame the camera takes |
| `encoder` | sample x 3, float32 | `EncoderA` and `EncoderB` (V), the two pulse lines of the wheel, and `Velocity` (cm/s) |
| `respiration` | sample x 2, float32 | `RespRaw` (V), the thermocouple at the nose, and `RespFiltered` (V), as the recorder filtered it |
| `filter_changes` | change x 3, float64 | `sample_index`, `hp_hz` and `lp_hz` of each filter of `RespFiltered`, the first at sample 0 |

The lines are logic levels of 0 and 5 V, sampled as voltages; ODyn takes
2.5 V as the threshold. Each dataset has its `units`, `terminal` (of the
board) and, for the 1-D ones, a `description`; the 2-D ones name their
`column_names`.

The attributes of the file:

| Attribute | What it is |
|---|---|
| `mouse`, `experiment` | As in the name |
| `start_time` | When the first sample was taken (ISO 8601, the clock of the olfactometer PC) |
| `rate_hz` | Samples per second, of every channel |
| `stop_time`, `n_samples`, `duration_s` | Written at Stop and missing in a recording that did not stop properly (the samples up to the end are there) |
| `writer_version` | `odyn.app.recorder 1` |
| `writer_started`, `session_folder`, `experiment_folder` | When the app planned the recording, and where it belongs |
| `camera_device`, `camera_roi`, `camera_exposure_ms`, `camera_bit_depth`, `camera_trigger` | Only with the pupil camera: the camera, its ROI on the sensor (x, y, width, height, pixels), the exposure (ms), the bits of its images, and the trigger it ran on |

The encoder has the wheel geometry the speed was worked out with
(`wheel_diam_cm`, `pulses_per_rev`, `dist_per_count_cm` and others), and
`respiration` its filter (`resp_filter`, `resp_order`, `resp_hp_hz`,
`resp_lp_hz`, the last ones used).

## How it is made and read

These are the choices a reader has to know about.

- **Wheel speed.** One count for each rising edge of `EncoderA`, forward or
  back as `EncoderB` says, `dist_per_count_cm` each (a 15.24 cm wheel, 600
  pulses a turn). `Velocity` is the distance covered in the last
  `vel_smooth_s` (0.1 s) over that time, so it lags the wheel by about half
  of that.
- **Respiration.** `RespFiltered` is a causal Butterworth filter of
  `RespRaw` (high-pass 0.5 Hz and low-pass 15 Hz unless changed during the
  recording; `filter_changes` says when). For an analysis, filter `RespRaw`
  again as needed.
- **Frames.** A frame starts at a rising edge of `2pFrameSync`. Edges closer
  than 5 ms are one frame bouncing.
- **Acquisitions.** Frames more than 2 s apart belong to different bursts,
  and each burst is an acquisition (or a z-stack slice, or a Focus run).
  Bursts are numbered from 0 in the file (`sync_block`). One much shorter
  than the usual one (under half) is a fragment: an acquisition cut short,
  or a stray trigger. It keeps its number, but is not paired with an
  acquisition.
- **Odor onset.** The odor of a burst is the first valve pulse that starts
  inside it. Its onset frame is the frame during which the valve opened,
  and its offset frame the first that began with the valve closed. The
  residual is how long after its frame started the valve opened.
- **Camera frames.** The camera takes a frame at each rising edge of the
  frame clock, so a burst should have as many strobes as frames. The camera
  frames of a burst are the strobes from its first frame to the end of its
  last.
- **Two clocks.** The file has the clock of the olfactometer PC, and the
  TIFFs the clock of the ScanImage PC. `process_sync` pairs bursts with
  acquisitions by time, after taking out the offset between the two
  clocks.

## The camera videos

When the pupil camera recorded with the file, the app turns its frames into
one MP4 for each burst, fragments included, and a table of what went where
(`camera_video.convert`):

```
m442_e1_2026-12-18_14-02-11_burst000.mp4    (sync_block 0)
m442_e1_2026-12-18_14-02-11_burst001.mp4
m442_e1_2026-12-18_14-02-11_camera.json
```

Frame `k` of a video is the camera frame taken at frame `k` of its burst,
which is frame `k` of the TIFF of its acquisition when the two counts agree
(the table says). With OpenCV:

```python
import cv2

video = cv2.VideoCapture(str(path))
ok, frame = video.read()  # BGR; the three channels are the same gray
```

- **Placing frames.** The camera saves its frames in the order it takes them
  and the file has a strobe for each, so the frames saved are the strobes,
  in order. When their numbers differ, no frame can be placed, and the app
  writes no video. The raw frames then stay on the olfactometer PC, as
  they do when a video came out short. Otherwise they are deleted once the
  videos are on the share.
- **Pixels.** H.264 (`yuv420p`, CRF 18), 8 bits. The rig records 8 bits
  (`camera_bit_depth`), which the videos keep as they are. A camera set to
  more would lose its lowest bits, a fixed shift, never a stretch, so
  brightness compares across frames and videos. The image is the ROI of
  `camera_roi`, less its last column if the width is odd and its last row
  if the height is (H.264 needs even sides).
- **Rate.** Each video plays at the frame rate of its burst; the time of a
  frame is the time of its 2P frame, from the sync file.

The table:

| Key | What it is |
|---|---|
| `sync_file`, `raw_folder` | The sync file, and the folder of the raw frames |
| `converted` | When |
| `frames_saved` | Frames the camera saved, the strobes of the whole file |
| `frames_outside_bursts` | Of those, the ones in no burst (in no video) |
| `bit_depth`, `size`, `video_size` | The bits of the camera images, and the image size (width, height) before and in the videos |
| `codec`, `crf`, `preset` | How the videos were encoded |
| `ok` | Whether every frame is in a video and no burst has a problem |
| `bursts` | One row for each burst: `sync_block`, `fragment`, `frames_2p`, `camera_frames`, `first_camera_frame` (counted in the file), `video` (null with no camera frames), `video_frames`, `fps`, and a `problem` when there is one |

## In the database

`process_sync` keeps the file as a `sync` row of `streams`, with every
attribute of the file and of its datasets as JSON in `attributes`
(`{"file": {...}, "encoder": {...}, ...}`), and each burst paired with an
acquisition as a row of `sync_blocks`: its first sample, frame count and
period, odor pulses, onset and offset frames, odor start and end (wall
clock), camera frames, and the clock offset. A burst with no acquisition at
its time (a fragment, a Focus run, a TIFF deleted) has no row.

Each video is a `pupil_video` row of `streams`, with its frame rate and
frame count, and in `attributes` its `sync_block`, `sync_stream_id` (the
`sync` row), `frames_2p`, `camera_frames` and `table`. So `sync_blocks`
gives its acquisition:

```sql
SELECT v.file_path, s.acq_id FROM streams AS v
  JOIN sync_blocks AS s
    ON s.stream_id = json_extract(v.attributes, '$.sync_stream_id')
   AND s.sync_block = json_extract(v.attributes, '$.sync_block')
 WHERE v.stream_type = 'pupil_video';
```

A video of a burst with no acquisition has no match there.

The exposure of the camera is also an annotation of the experiment
(`camera_exposure_ms`), in a project whose registry has that key.

Running `process_sync` again replaces what it wrote before. What it found
wrong it flags on its call (`SyncFlag`):

| Flag | What it means |
|---|---|
| `NO_SYNC_FILE` | No sync file in `<experiment>/sync/` |
| `MULTIPLE_SYNC_FILES` | More than one there, and none named |
| `INTERRUPTED` | The recording did not stop properly |
| `FRAGMENTS` | Short bursts were set aside |
| `BLOCK_COUNT_MISMATCH` | Bursts and acquisitions do not pair up |
| `UNMATCHED_BURSTS` | Bursts with no TIFF at their time |
| `FRAME_COUNT` | A burst has more or fewer frames than its TIFF |
| `TRIAL_COUNT_MISMATCH` | Odor bursts and trials do not pair up |
| `NO_TRIALS` | No trials to pair the odor bursts with |
| `NO_ACQ_TRIALS` | Trials with no acquisition |
| `ODOR_PULSES` | A burst of a loop without exactly one valve pulse, or one of a grab with any |
| `CLOCK_SKEW` | The two clocks disagree by more than `max_skew_s` |
| `NO_CAMERA` | An acquisition without camera strobes |
| `CAMERA_FRAMES` | With the camera on the frame clock, a burst whose camera took more or fewer frames than it has |
| `NO_VIDEOS` | With the camera on the frame clock, no table or videos on the share |

The last two apply only to a file with `camera_trigger`.

## Versions

Files from the app have `writer_version`. Earlier ones, from the rig script
(`record_behavior.py`), have the same datasets and the attributes of the
recording, but none of the app (`writer_*`, `*_folder`, `camera_*`); with
those, the camera ran on its own in Micro-Manager, and ODyn made no videos.
