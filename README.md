# ODyn

## Installation

- Install a code editor with a Python extensions (_e.g._ [VS Code](https://code.visualstudio.com/) and its [python extension](https://marketplace.visualstudio.com/items?itemName=ms-python.python)).

- Install `git` if it's not installed yet. This can be done by downloading the [GitHub Desktop](https://desktop.github.com/download/) app, or intalling `git` directly from the [official website](https://git-scm.com/).

- Install `miniforge` by downloading the [installer](https://github.com/conda-forge/miniforge?tab=readme-ov-file#windows) (for Windows) or running these commands on the Mac terminal (answer `yes` in the next two prompts)
```bash
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh
```

- Create a new conda environment and install `caiman`. You can do that by opening a terminal (`Miniforge Prompt` in Windows), and copy-pasting the following:

```bash
conda deactivate
mamba create -n caiman caiman
```

- Clone the `odyn` repository. If you have VS Code, you can create a new window, go to _Source Control_ in your left toolbar, click on _Clone Repository_, choose _Clone from GitHub_, and write `vambrosi/ODyn` (you can pick any folder you would like).

- Lastly, install `odyn` using `pip`. To do that, open a terminal that has `conda` (`Miniforge Prompt` in Windows, or the default terminal in MacOS) and run:

```bash
conda activate caiman
pip install -e ODYN_PATH
```

where `ODYN_PATH` is the folder where you installed `odyn`.

## The entry app

The app that records and submits experiments needs the `gui` extras. Install them, then create a launcher for it (a desktop shortcut on Windows, an app in `~/Applications` on macOS) that opens it on the main folder:

```bash
conda activate caiman
pip install -e "ODYN_PATH[gui]"
python -m odyn.app.install MAIN_FOLDER
```

where `ODYN_PATH` is where you cloned this repository and `MAIN_FOLDER` is the folder with the data and its `.odyn` folder (`Z:\ImagingData` on the olfactometer PC). Run the last line again to change the folder, or with `--name "ODyn test"` to create a second launcher (for a test folder, say).

The app updates itself: at every launch it pulls the `main` branch of its clone and restarts if that brought anything new (unless the clone is on another branch or has local changes). When an update needs new packages, the app says so (run the `pip install` line above again in that case). To turn updating off, set `ODYN_NO_UPDATE=1`.

### On the rig

The olfactometer PC records the behavior sync file (from the DAQ board) and the pupil camera, which needs the `rig` extras as well:

```bash
pip install -e "ODYN_PATH[gui,rig]"
mmcore install
```

`mmcore install` downloads the Micro-Manager drivers the camera runs on (run it again if opening the camera fails over a driver version). Then name the camera configuration of the rig in `.odyn\settings.json`, in the user folder:

```json
{"camera_config": "C:/path/to/Mako319B.cfg"}
```

Two more keys are optional: `micromanager_folder`, to use the drivers of an installed Micro-Manager instead, and `camera_exposure_ms`, which the app keeps there itself. Without `camera_config` (or the `rig` extras) the recorder tab has no camera.

The camera takes a frame at each frame of ScanImage, so it must be set to start a frame on a rising edge of Line 1, with a timed exposure (`TriggerSelector` FrameStart, `TriggerSource` Line1, `TriggerActivation` RisingEdge, `ExposureMode` Timed). The app checks those and refuses a camera set otherwise; save them in the camera (a user set, in Vimba X) so they survive a power cycle. Close Micro-Manager before opening the camera in the app: only one program can have it.

What a recording leaves on the share, and how the database reads it, is in [docs/sync.md](docs/sync.md).

## Usage

Create a notebook file (extension `.ipynb`) in VS Code, and run `from odyn import Database, Group` in a cell. You will get more instructions after that. You will also need to select `caiman` as your _Python Environment_ and install the Jupyter extension (you will get prompts after you try to run a notebook cell).

Check the `notebooks` folder to get more detailed examples.

## Design notes

- [How ODyn uses its database](docs/database.md): the lock, the caches, the call logs, the migrations, and what they assume about the lab that uses them.
- [The ROI traces file](docs/roi-traces.md): what the traces of the ROIs hold, how they are made, and how to read them from other code.
