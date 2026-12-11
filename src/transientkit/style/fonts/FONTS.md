# Bundled fonts

Static instances of two variable fonts, cut by `tools/make_fonts.py` (fontTools
`varLib.instancer`) with only the weights the design system uses. Glyphs, metrics and
outlines are those of the originals at the given axis positions; only the name tables
(family, subfamily, weight) were set so Windows picks each file by family and weight.

| File | Family | Weight | Source |
|---|---|---|---|
| `Manrope-SemiBold.ttf` | Manrope | 600 | `Manrope[wght].ttf`, Manrope 4.505 |
| `Manrope-Bold.ttf` | Manrope | 700 | same |
| `Inter-Regular.ttf` | Inter | 400 | `Inter[opsz,wght].ttf`, Inter 4.001, opsz 14 |
| `Inter-Medium.ttf` | Inter | 500 | same |
| `Inter-SemiBold.ttf` | Inter | 600 | same |

Source: github.com/google/fonts (`ofl/manrope`, `ofl/inter`), downloaded 2026-12-10.
SHA-256 of the variable sources:

- `Manrope[wght].ttf` `3ae11c49db0455a3cc33e37d380f20fdb8c7f8b41dc07625c177e3d87a9d6ae6`
- `Inter[opsz,wght].ttf` `29160a80ff49ddcab2c97711247e08b1fab27a484a329ce8b813d820dc559031`

## Licence

Both fonts are under the SIL Open Font License 1.1; the licences are shipped here as
`OFL-Manrope.txt` ("Copyright 2018 The Manrope Project Authors") and `OFL-Inter.txt`
("Copyright 2020 The Inter Project Authors"). Neither declares a Reserved Font Name, so
these modified versions (weight instances) may keep the names Manrope and Inter. The
OFL allows bundling them with software as long as the licence travels with them; they
must not be sold on their own.
