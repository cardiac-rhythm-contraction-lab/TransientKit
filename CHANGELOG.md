# Changelog

## 0.2.0 (2026-12-11)

No new DOI for this version: cite the concept DOI 10.5281/zenodo.25018760 (all versions).

- Region analyses (optional; with both off the outputs are those of 0.1.0): **layers** (rings from the edge to the
  centre, or parallel bands) and **hotspots** (the two most active areas, H1 and H2, on the voltage channel), each
  with its own tab in the report and `regions.json`.
- Regions in batch and study modes: one reference series per preparation (by default the first widest view of each
  `.lif`, selectable in the window or in `references.csv`; in a study, a `reference` column); the other series get
  its hotspots moved by aligning the object outlines. A series with another zoom or frame shape gets no hotspots
  and the reason is written.
- One settings window replaces the chain of dialogs.
- New visual style (Estilo Cardiaco) for the report, figures and window, with the Manrope and Inter fonts bundled
  (SIL Open Font License 1.1). The style code in `transientkit/style/` is under the MIT licence.
- Hotspots: H1/H2 naming rule. H1 stays the most active area, but when the two candidate areas differ by
  less than 5 % in mean ΔF/F0 (relative, `near_equal_activity`) H1 is the larger one by area. `regions.json` records
  the rule (`ranking`) and both mean values; the Hotspots tab notes when the area rule was used. In batch and study
  modes the names still come from the reference series only.
