# The ROI traces file

`Group.save_roi_traces` saves the brightness of every ROI of a group, in every
frame of every acquisition, to one HDF5 file per run. ODyn reads it back with
`RoiTraces.read` (or `Group.roi_traces`, which also asks the database), and
the trace page of the curation window shows it. This page is for reading the
file from other code: what it holds, in version 3, and what was assumed in
making it.

## Where it is

```
<main folder>/projects/<project>/outputs/Group_<group>_<experiment>_roi_traces_<call>.h5
```

For example `Group_1_20261014_m357_e1_roi_traces_4521.h5`. `<call>` is the id
of the run in the database (the method call); every run writes a new file,
and the one with the highest id is current. A file is complete once it has
its name (it is written under another one first).

## Reading it

With h5py:

```python
import h5py

with h5py.File(path, "r") as f:
    F = f["F"][()]  # acquisition x frame x ROI
    times = f["times"][()]  # seconds from the stimulus onset
    odors = f["odors"].asstr()[()]
```

With ODyn, `RoiTraces.read(path)` gives all of it as arrays and tables.

In MATLAB, `h5read` gives the axes in reverse order:

```matlab
F = permute(h5read(path, '/F'), [3 2 1]);  % acquisition x frame x ROI
odors = h5read(path, '/odors');            % a cell array of text
```

## Contents

| Name | Shape and type | What it is |
|---|---|---|
| `F` | acquisition x frame x ROI, float32 | The mean of the pixels of each ROI in the motion-corrected movie |
| `Fneu` | acquisition x frame x ROI, float32 | The same over the neuropil of each ROI; NaN for a ROI with none |
| `times` | frame, float64 | When each frame is, in seconds from the stimulus onset |
| `acq_ids` | acquisition, int64 | The acquisitions, in the order they were recorded |
| `roi_labels` | ROI, int64 | The label of each ROI, as in the ROI file |
| `odor_ids` | acquisition, int64 | The odor of each acquisition (-1 for none) |
| `odors` | acquisition, text | Its name ("" for none) |
| `odor_off` | acquisition, float64 | When the stimulus stopped (the valve closed), in seconds from the onset; NaN when nothing says |
| `wheel` | acquisition x frame, float32 | The wheel speed during each frame, in cm/s; NaN without a sync file |
| `program_ids` | acquisition, int64 | The olfactometer program of each acquisition (-1 for none) |
| `programs/` | table | `program_id`, `program_name`, and `program_start` (text) of each program |
| `conditions` | acquisition, text | The condition each acquisition was recorded in, as noted on the session page (`baseline`, say; "" for none) |
| `rois/` | table | The ROIs as curated, a row each in the order of `roi_labels`, with `neuropil_pixels` |

The columns of `rois/` are `label`, `basin` (of the Cellpose candidates, 0
for a ROI drawn where none is), `kind` (`cellpose`, `resized`, `added`, or
`image` for one grown from the mean image), `pixels`, `area_um2`,
`threshold`, `seed_y` and `seed_x` (the pixel it grew from), and
`neuropil_pixels`.

A table is a group with one dataset per column, text as UTF-8, and the
order of the columns as a JSON list in its attribute `columns`.

The attributes of the file:

| Attribute | What it is |
|---|---|
| `version` | 3 |
| `group_id` | The group |
| `frame_rate` | Frames per second, the one `times` is in |
| `photobleach_s` | Seconds left out at the start of every acquisition |
| `method_call_id` | The run, as in the name |
| `mask_path` | The ROI file, from the main folder |
| `neuropil` | How the neuropil was found, as JSON: `gap_um`, `area_um2`, and `um_per_px` (height, width) |

## How it is made

These are the choices a reader has to know about.

- **Which acquisitions.** Only those whose motion correction was approved
  (by default), so the ones left out at the raw check or the approval are
  not in the file. Of those, only the ones with a stimulus onset (see
  below), since the others cannot be aligned. So `acq_ids` can skip; match
  acquisitions by id, not by position.
- **Stimulus onset.** The odor onset, the frame during which the valve
  opened, as the rig DAQ recorded the frame clock and the valve line
  together (the [sync file](sync.md) processed). Without a sync file, the experiment
  annotations `stim_onset_s` and `stim_duration_s` give it instead, for a
  stimulus at a fixed time in every recording: the onset is the frame
  during which `stim_onset_s` falls, counting from the first frame at the
  frame rate of the experiment, and the stimulus stops at the first frame
  past `stim_onset_s + stim_duration_s`. Those are only as exact as the
  timing of the protocol, since nothing recorded it.
- **Alignment.** Each acquisition is cut around its own stimulus onset.
  Every acquisition keeps the same
  frames around its onset: from the first that all of them have past their
  first `photobleach_s` seconds, to the last that all of them have. So
  frame `i` is the same time from the onset in every acquisition. Nothing
  allows for the time an odor takes to reach the nose.
- **Times.** `times` is the frame number from the onset over
  `frame_rate`, the frame rate of the experiment (the mean, for a group of
  several), not a time stamp of each frame.
- **F.** The plain mean of the pixels of a ROI in each frame of the
  motion-corrected movie. No baseline, z-score, or ΔF/F is taken; that is
  left to the reader. The trace page takes each trial against its own
  frames before the onset (`times < 0`), as z-scores.
- **Units and zero.** `F` and `Fneu` are in the digitizer units of the
  TIFFs, which the motion correction keeps. They are not photons: each
  detected photon adds a varying number of units, more with more PMT gain.
  ScanImage subtracts an offset it reads at the start of each loop, so 0 is
  the level of no light only if that reading was dark (shutter closed, PMT
  on). Where it was not, the zero is off, by up to a couple hundred units;
  nothing here corrects it.
- **Neuropil.** For each ROI, the pixels nearest to it past a gap of
  `gap_um` that belong to no ROI and to no cell Cellpose found (kept or
  not), as many as cover `area_um2`, and any as near as the last of them.
  `Fneu` is not taken out of `F`. Suite2p takes out 0.7 of it; the trace
  page lets one pick how much (0.7 at first).
- **Wheel speed.** The `Velocity` column of the encoder in the [sync
  file](sync.md) of the experiment (cm/s, as the recorder smoothed it),
  averaged over each frame, from its edge on the frame clock to the next.
- **What the database said.** Odor names, programs, and conditions are as
  the database had them when the file was saved. `Group.roi_traces` reads
  them from the database again, so later corrections show there.

## Timing a stimulus without a sync file

A project registers the two annotations once, then writes them on each
experiment (a grab with no stimulus, as a sham, can take the same times):

```python
from odyn import Database

db = Database(main_folder, project="spine-stim")

keys = [
    ("stim_onset_s", "Stimulus onset", "When the stimulus comes on, from the first frame"),
    ("stim_duration_s", "Stimulus duration", "How long the stimulus lasts"),
]

for key, label, description in keys:
    db.add_annotation_key(
        applies_to="experiment",
        key=key,
        label=label,
        value_type="real",
        unit="s",
        description=f"{description} (with no sync file to mark it)",
    )

for exp_id in db.experiments.index:
    db.add_annotations(
        target_type="experiment",
        target_id=exp_id,
        values={"stim_onset_s": 60.0, "stim_duration_s": 300.0},
    )
```

A sync file, where there is one, takes precedence over the annotations.

## Versions

| Version | What it adds |
|---|---|
| 1 (no `version` attribute) | `F`, `Fneu` (not in the first files), `times`, `acq_ids`, `roi_labels`, `odor_ids`, `odors`, `rois/`, and the attributes |
| 2 | `wheel`, `odor_off`, `program_ids`, and `programs/` |
| 3 | `conditions` |

The trace page reads versions 2 and 3. To save older files again in the
current version, from the cluster:

```
python -m odyn.cluster <main folder> --project <project> traces --stale --submit
```

## The ROI file

`mask_path` names the file of the ROIs the traces were taken from, written
beside the Cellpose candidates when a curator submits them:

```
<experiment>/processed/segmentation/rois_group_<group>_<time>_<user>.h5
```

| Name | Shape and type | What it is |
|---|---|---|
| `masks/labels` | row x column, uint32 | The ROIs, each pixel the label of its ROI (0 for none) |
| `masks/cells` | row x column, uint8 | Every cell with pixels, kept or not (1), which the neuropil stays away from |
| `rois/` | table | As in the traces file, without `neuropil_pixels` |

Its attributes are for the curation window, which reads them to curate the
ROIs again: `edits` (JSON), the fingerprint of the `candidates` they were
made on, and `about` (JSON, who submitted them and when).
