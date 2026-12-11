# Try it on synthetic examples

These examples are generated on your computer: no download and no real recording. Each one has values we know, so
you can check that the program gives the right answer before you use it on your own data. Everything is seeded: you
get exactly the same files every time.

## 1. Make the examples

Double-click **`Make examples.bat`** (in this folder). It writes the folder `examples\data\` (a few seconds):

```
examples\data\
  videos\
    flat_export_V.raw  flat_export_V.json   one voltage video (RAW, 24 x 28 pixels, 16 beats at 2 Hz)
    flat_export_pulses.csv                  its stimulus pulse times, in ms
    brainvision_folder\                     one acquisition folder: CHV.raw (voltage), CHC.raw (calcium),
                                            the analog pulse file and the log
  traces\                                   plain traces (for Python, see tutorial.ipynb)
    voltage.npy voltage.csv calcium.npy calcium.csv pulses_ms.csv known_values.json
  study\                                    a small study: samples.csv, experiment.yaml, traces\
```

(From a terminal: `uv run --project . python examples/make_examples.py`. Delete `examples\data\` any time; making
the examples again gives the same files.)

## 2. Run each mode with `Run.bat`

Double-click **`Run.bat`** (in the main folder) and choose:

| To see | Choose | Answer |
|---|---|---|
| one video, RAW | the file `examples\data\videos\flat_export_V.raw` | channel `V` = voltage; stimulus pulses: **a CSV of pulse times** → `flat_export_pulses.csv`; ROI: *Full frame* |
| one video, BrainVision folder | the folder `examples\data\videos\brainvision_folder` | `CHV` = voltage, `CHC` = calcium; pulses from the recording; ROI: *Full frame* |
| a batch | the folder `examples\data\videos` | the same channel answers; both recordings are analysed |
| a study | the folder `examples\data\study` | nothing to answer; it takes about a minute |
| regions in a batch | the folder `examples\data\videos` | as for a batch, then open **Extra analyses by region**: *Parallel bands*, 3 layers; each page gets a **Layers** tab and the index links to it |

The synthetic videos have no bright-field image, so the ROI is the full frame (the window says so). Accept it.
They also have no pixel size and no bright spot, so rings (which leave out the outer 10 µm) and hotspots have
nothing to work on here; parallel bands do. On your own `.lif` files, hotspots are found on the reference series of
each file (its first series with the widest view, or the one you choose in the window) and moved onto its other
series by aligning the organoid outlines.

## 3. What you get

One video (a new folder `<name>_results_<date-time>` next to the video, or where you choose):

| File | What it is |
|---|---|
| `report.html` | the page of the recording: open it in a browser |
| `trace.csv` | the traces, one column per channel |
| `beats.csv` | one row per beat and channel, every metric as a column |
| `summary.csv` | one row per channel: medians, counts, rhythm, signal quality |
| `summary.json` | what was done: settings, ROI, pulses, warnings, versions |
| `roi.png`, `trace.png`, `average_beat.png` | the figures |

A batch gives one such folder per recording, an `index.html` and `batch.csv`. A study gives an `index.html`, a
`series\` folder (one folder per recording, like a single video), `statistics\` (`statistics.html`,
`statistics.csv`, `group_summary.csv`, `values.csv`) and `audit.json`. [docs/outputs.md](../docs/outputs.md)
describes every table.

## 4. What you should see

**The RAW video** (`flat_export_V`): 16 beats, rhythm *uniform*, a confirmed frequency of 2 Hz. Median APD50 about
78 ms, APD75 about 141 ms, APD90 about 228 ms.

**The BrainVision folder**: 16 beats in each of `CHV` and `CHC`, rhythm *uniform*, 2 Hz. Voltage APD75 about 141 ms
(the same trace as above). Calcium has its own, slower decay.

**The plain traces** (`traces\`; `known_values.json` lists them). Each beat rises for 15 ms and then decays
exponentially, so the true duration to *p* % recovery is `15 ms + tau × ln(1 / (1 − p/100))`:

| | tau | 25 % | 50 % | 75 % | 90 % |
|---|---|---|---|---|---|
| voltage (APD) | 100 ms | 43.8 | 84.3 | 153.6 | 245.3 |
| calcium (CTD) | 160 ms | 61.0 | 125.9 | 236.8 | 383.4 |

The measured medians agree with these within 5 % (noise, the frame period and the exact start of the rise).

**The study**: 2 groups (`control`, `mutant`) × 2 conditions (`baseline`, `drug`) × 2 pacing frequencies, 4
preparations per group, voltage and calcium. By construction the `mutant` group and the `drug` both slow the decay,
and a faster rate shortens it. In `statistics\group_summary.csv` the median APD75 at 1 Hz is about 106 ms (control,
baseline), 127 (control, drug), 142 (mutant, baseline) and 162 (mutant, drug); at 2 Hz about 89, 106, 117 and 133.
CTD75 is longer than APD75 in every cell. One calcium recording (mutant, drug, 2 Hz, preparation 1) is declared
missing on purpose: the study index lists it and that cell has 3 preparations instead of 4. With only 4 preparations
per group the smallest possible exact p-value is 0.029, so the tables say *not detected* where q does not reach 0.05
even though the differences are real: that is the program being careful, not a fault.

## 5. From Python: the tutorial notebook

`tutorial.ipynb` (in this folder) does all of the above with the Python interface: it makes the examples, analyses
one video and the study, reads `trace.csv` and `beats.csv`, plots a trace with its beats and APD75 / CTD75 per beat,
and checks that the known values are recovered. It needs no download and runs in about two minutes. Open it with:

```
uv run --project . --extra notebook jupyter lab examples/tutorial.ipynb
```

The notebook is stored without outputs; the automated tests run it from top to bottom.
