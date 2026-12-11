# The settings window (`Run.bat`)

`Run.bat` (or `python Run.py`) opens one window that asks for everything at once; you press **Run** (or Enter)
when it is ready, or **Cancel** (or Esc). Your answers are remembered for the next time (channel roles, ROI
proposal, binning, *Show each ROI*, the region options and the last folders). After Run the window closes: the ROI
window opens (one recording) and the progress is printed in the black console window, then the page opens in your
browser.

The window reads from top to bottom:

1. **What to analyse.** *File…* (a video file) or *Folder…* (an acquisition folder, a batch folder or a study
   folder). The window reads the input (*Reading…*) and says under it what it found: one video or acquisition
   folder (channels, frames, frame period), one series of a `.lif` file (a *Series* list appears, with the size,
   frame rate and pixel size of each series; series that are not videos are marked), a batch folder (how many
   recordings; the channels are read from the first one), or a study folder. A folder without recordings or a file
   type that is not supported is said in red under the input, and Run stays disabled.
2. **Channels and region of interest.** What each channel records (voltage, calcium, transmission / reference —
   an image of the preparation only —, or ignore; a channel whose image looks like transmission says so). A note
   warns when no channel is a transmission / reference image: the automatic ROI is then the full frame. *Frame
   period (ms)*: from the file, or to type when the file does not give it. *Region of interest*: automatic (a saved
   ROI, else the outline of the object), the outline of the object, electrodes or the whole frame. In a batch,
   *Show each ROI before analysing it* (otherwise each recording uses its saved ROI or the automatic proposal).
   *Bin 2×2 pixels*.
3. **Stimulation and time window.** *Stimulus pulses*: from the recording (the window says whether pulses were
   found), none (spontaneous beating), or a CSV of pulse times in ms (*Choose…*). *Time window (ms)*: from / to,
   empty = the whole recording. Without pulses and without a window a warning (⚠) says that beat detection can fail
   on noisy voltage traces: give a window that covers only the beating part.
4. **Where to save the results.** *Save in*: the proposed folder and why — next to the recording (a batch or study
   folder: inside it) when it is on a local drive you can write to; otherwise `Documents\transientkit_results`,
   because TransientKit never writes on a network or read-only drive. A new folder with the date and time is made
   inside; nothing is overwritten. A folder that cannot be used is said under the field.

**Extra analyses by region** (last, closed until you open it; its title says what is chosen). They add a Layers
and a Hotspots tab to the report; the main analysis does not change. For one recording and for a batch (every
recording gets the same analyses); a study takes them from `experiment.yaml` and does not show the section
([study_folder.md](study_folder.md)).

- *Split the ROI into*: nothing, **rings** from the edge (L1) to the centre, or **parallel bands** (L1 at one end).
  *Number of layers*: 2 to 10 (default 5). Rings leave out the outer 10 µm (the edge moves with contraction).
- *Bands run across* (parallel bands only): the long axis of the ROI (automatic), or a fixed angle in degrees,
  the same for every recording: 0° = vertical bands, left to right; 90° = horizontal bands, top to bottom.
- *Hotspots*: find the two most active areas (H1, H2), chosen on the voltage channel (the areas with the largest
  ΔF/F0 of the mean beat); it needs a voltage channel.
- *Reference series* (a batch, with hotspots on): one selector per `.lif` file with two video series or more. In a
  batch the hotspots are found once per preparation — a `.lif` file — on its reference series, and moved onto its
  other series by the translation that best overlaps the organoid outlines (a series at another zoom or frame size
  gets none). The selector starts on the series named in `references.csv` in the batch folder, if there is one,
  else on the first video series with the widest view (the largest pixel size); a series you choose here
  is used for this run only (nothing is written into the batch folder). Any other recording (acquisition folder,
  `.tif`, `.npy`) is its own reference.

See [outputs.md](outputs.md) for the `layers/` and `hotspots/` folders and the tabs of the page.

Problems are shown under the field they belong to (a number that is not a number, a window end before its start,
no voltage or calcium channel, a missing frame period or CSV, a refused results folder, a number of layers outside
2–10, a missing angle) and keep Run disabled. The line beside Run says how many recordings are analysed, where the
results go and what is run (*Main analysis + 5 rings + hotspots*).

Keys: Tab moves through the fields from top to bottom; Enter = Run (when enabled), Esc = Cancel; Alt+F = File…,
Alt+O = Folder…, Alt+R = Run. When the window does not fit the screen, the sections scroll and the bar with Run
stays visible.

## The same from Python

The region options are keywords of `analyze_video` (one recording) and of `analyze_batch` (every recording of a
batch; `references` chooses reference series):

```python
from transientkit import analyze_video

analyze_video("Org_01.lif", series="Series030", channels={"C35": "voltage", "CAM1": "calcium", "TL": "reference"},
              layers="parallel", n_layers=5, direction="manual", angle_deg=30,   # or layers="concentric"
              hotspots=True)
```

| keyword | values | default |
|---|---|---|
| `layers` | `"off"` (or `None`), `"concentric"` (rings), `"parallel"` (bands) | `"off"` |
| `n_layers` | 2 to 10 | 5 |
| `edge_exclusion_um` | µm left out at the ROI edge (rings) | 10 |
| `direction` | `"long_axis"` or `"manual"` (bands) | `"long_axis"` |
| `angle_deg` | degrees, needed with `direction="manual"`; 0 = vertical bands, left to right | `None` |
| `hotspots` | `True` / `False` | `False` |
| `references` | `analyze_batch` only: `{".lif file name": "series name"}`, the reference series chosen in the window (over `references.csv` and the default) | `None` |
| `hotspot_reference`, `hotspot_choice` | `analyze_video` only, set by batch and study modes (the reference's hotspots and how it was chosen); `None` for one recording | `None` |

```python
from transientkit import analyze_batch

analyze_batch("D:/data/day1", channels={"Ch0": "voltage", "Ch1": "calcium", "Ch2": "reference"}, pulses=None,
              binning=2, hotspots=True, references={"Org_02.lif": "Series029"})
```

The options are checked before anything is read or written (a wrong value raises `ValueError`; so does a
`references.csv` or `references` entry that names a file that is not a `.lif` file of the batch, a series it does
not have, or a series that is not a video). The region folders
are written after the main tables and before the page, so the page has the tabs. With both options off every
output is byte-identical to version 0.1.0. `hotspots=True` needs `transientkit.regions.hotspots`; a version without
it stops with a clear message before writing anything.
