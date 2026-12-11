# The study folder

A study folder describes a whole experiment so that TransientKit can analyse every recording the same way and compare
groups and conditions. Choose it in `Run.bat` (or call `transientkit.analyze_study(folder)`).

```
my_study/
  samples.csv        what was recorded: one row per recording x channel
  experiment.yaml    the design: groups, conditions, doses, primary metrics
  decisions/         optional: what reviewers decided (windows, exclusions, approvals)
  traces/ ...        the files samples.csv names
```

Write `experiment.yaml` (above all the primary metrics) **before** looking at the results. `examples/generate.py`
writes a complete synthetic example (`make_study(folder)`).

## `samples.csv`

One row per recording × channel. Paths are relative to the study folder. Columns marked * are required.

| column | meaning |
|---|---|
| `recording`* | recording label; the channels of one recording share it |
| `channel`* | channel label, unique within a recording (e.g. `V`, `Ca`, or the camera channel name) |
| `kind`* | `voltage` or `calcium` |
| `file` | the trace (`.npy` or `.csv`, one value per frame) or a video file/folder; blank when there is no trace |
| `file_status` | why a row has no trace: `missing` (channel not recorded) or `truncated` (unusable file) |
| `dt_ms` | frame period in ms; required for trace files (videos state their own) |
| `roi` | video samples only: an ROI file (`.json`, as the package saves them, relative to the study folder) to average inside; blank = automatic ROI |
| `group`* | between-group factor (e.g. line or genotype) |
| `condition`* | within-preparation condition (e.g. baseline or a drug) |
| `dose`, `dose_unit` | dose of the treatment condition (numbers only); blank = the default of `experiment.yaml` |
| `preparation`* | the biological unit (one dish, slice, organoid …): **the statistical unit** |
| `session` | acquisition session (default: the preparation) |
| `date` | acquisition date (used by the leave-one-date-out check) |
| `protocol` | analysis set the recording belongs to (default `main`); each protocol is analysed separately |
| `frequency_hz`* | nominal pacing frequency in Hz |
| `pacing_frequency_hz` | frequency confirmed from the pulse train (reported only) |
| `pulses` | file of stimulus pulse times in ms (`.npy` or `.csv`) |
| `start_frame`, `end_frame` | analysed frames (default: all) |
| `start_time_ms` | pulse-clock time of `start_frame` (default `start_frame × dt_ms`) |
| `reference` | optional, used only by the hotspots (see *Region analyses* below): `yes` on the recording whose hotspots are moved onto the other recordings of its preparation; blank or `no` elsewhere |

Example (two channels of one recording):

```csv
recording,channel,kind,file,dt_ms,group,condition,dose,dose_unit,preparation,date,protocol,frequency_hz,pulses
dish1_base_1Hz,V,voltage,traces/dish1_base_1Hz_V.npy,2.0,control,baseline,,,dish1,2026-01-10,main,1.0,traces/dish1_base_1Hz_pulses.npy
dish1_base_1Hz,Ca,calcium,traces/dish1_base_1Hz_Ca.npy,2.0,control,baseline,,,dish1,2026-01-10,main,1.0,traces/dish1_base_1Hz_pulses.npy
dish1_drug_1Hz,V,voltage,traces/dish1_drug_1Hz_V.npy,2.0,control,drug,10,uM,dish1,2026-01-10,main,1.0,traces/dish1_drug_1Hz_pulses.npy
```

## `experiment.yaml`

```yaml
name: example study
groups: {reference: control, test: mutant}          # the two values of the group column
conditions: {reference: baseline, treatment: drug}  # the two values of the condition column
doses:
  default: 10            # dose of rows that give none
  unit: uM
  schemes:               # which doses each analysis uses; exactly one scheme has role main
    - {name: all_doses, doses: all, role: main}
metrics:                 # primary metric per signal kind, and sensitivity metrics
  voltage: {primary: APD75, sensitivity: [APD50, APD90]}
  calcium: {primary: CTD75, sensitivity: [CTD50, CTD90]}
lock: {auto_approve_kinds: [voltage, calcium]}       # or approve traces one by one in decisions/inclusions.csv
```

Optional keys (defaults in `transientkit/study/design.py`, `DEFAULT_EXPERIMENT`): `frequencies_hz` (default: every
frequency found), `protocols`, `multiplicity` (Benjamini–Hochberg families, `minimum_n: 3`), `statistics`
(`bootstrap_iterations`, report threshold `leave_one_out_report_q: 0.05`), `lock.require_rhythm` (default
`uniform`: only traces with a regular 1:1 rhythm enter the locked cohort).

### Region analyses (optional)

```yaml
regions:
  layers: concentric     # off | concentric (rings) | parallel (bands)
  n_layers: 5            # 2 to 10
  edge_exclusion_um: 10  # rings: left out at the ROI edge
  direction: long_axis   # bands: long_axis | manual (with angle_deg: 0 = vertical bands, left to right)
  hotspots: true         # the two most active areas H1, H2 (needs a voltage channel)
```

Every series read from a video gets `layers/` and/or `hotspots/` and the Layers and Hotspots tabs, as in single-video
mode (a trace file has no pixels: no regions). The regions are measured on the channels read from the same video
file as the series' first video channel. **Hotspots** are defined once per preparation (the `preparation` column):
on its first recording read from a video, in `samples.csv` order, or on the recording marked `yes` in the
`reference` column (one per preparation; its channels must agree). That reference is analysed first and its H1/H2
are moved onto the other recordings of the preparation by the translation that best overlaps the organoid outlines
(a recording at another zoom or frame size gets none); when it gives no hotspots, the others say why instead. The choice is written in each `hotspots/regions.json` and in
`audit.json`. The regions are descriptive: the statistics do not use them.

## `decisions/`

Every file is optional; a missing file means "no decision of that kind". Each names a trace by `recording` and
`channel` (as in `samples.csv`) and, where it applies, `window` (blank = the sample's own trace). The full reference
is the docstring of `transientkit/study/decisions.py`.

| file | columns | what it does |
|---|---|---|
| `trace_windows.csv` | `recording, channel, window, start_ms, end_ms, repair_terminal_frames, rhythm_class, uniform_eligible` | a reviewed analysis window (a row with `window`), or a change of the sample's own span (blank `window`) |
| `beat_exclusions.csv` | `recording, channel, window, event_frame, reason` | beats whose metrics are withheld |
| `qc_exclusions.csv` | `recording, channel, reason_code, reason` | traces excluded after visual review |
| `observations.csv` | `recording, channel, code, action, rhythm_class, amplitude_reliable, uniform_eligible, metric_scope, start_ms, end_ms` | reviewer notes: a manual rhythm class, unreliable amplitude, exclusions or approvals |
| `reviews.csv` | `recording, channel, window, action, decision, message` | the newest review of a trace before the lock |
| `inclusions.csv` | `recording, channel, window` | traces explicitly approved for the locked cohort |
| `condition_corrections.csv` | `recording, original_condition, corrected_condition, dose, dose_unit, correction_id` | approved corrections of a recording's condition |
| `transient_detectability_gate.json` | see `decisions.py` | the beat-to-beat similarity rule of the lock |

Examples:

```csv
# decisions/trace_windows.csv: analyse only 1-6 s of one calcium trace, as its own window
recording,channel,window,start_ms,end_ms,repair_terminal_frames,rhythm_class,uniform_eligible
dish1_base_1Hz,Ca,w1,1000,6000,,,
```

```csv
# decisions/beat_exclusions.csv: withhold one beat (event frame of the whole trace)
recording,channel,window,event_frame,reason
dish1_base_1Hz,V,,1520,motion artefact
```

```csv
# decisions/inclusions.csv: approve two traces for the locked cohort
recording,channel,window
dish1_base_1Hz,V,
dish1_base_1Hz,Ca,
```

(The `#` lines are explanations for this guide; do not put them in the files.)

## What the study writes

A new `results_<date-time>` folder (inside the study folder, or in the folder you choose in `Run.bat`); see
[outputs.md](outputs.md).
