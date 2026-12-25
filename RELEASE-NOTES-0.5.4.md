gpuwm-global 0.5.4 (ArWen Global)

ArWen Global 0.5.4 needs `gpuwm>=3.0.8,<3.2` (the PyTorch front needs gpuwm
3.0.9 with its `torch` extra); it was checked with gpuwm 3.0.19 and a 3.1 test build.
CHANGELOG.md has the full list with every figure.

The README's install is unchanged. `go` on a shipped day now starts from the
newest GDAS cycle; `--cycle config` runs the day of record:

```bash
pip install --upgrade "gpuwm-global[gpu-cu13]"
gpuwm fetch-bridges
gpuwm-global fetch-doors
gpuwm fetch-geog
gpuwm-global go arwen_global_gdas_t255_native_sl_si_24h --outdir out/today
```

## Forecasts change

These corrections are on in a plain run, so a 0.5.4 forecast differs from the
0.5.3 one of the same start. CHANGELOG.md gives each figure and the setting that
brings the old form back.

- The sun stands where it is and is as strong as measured (1361 W/m2).
- A start keeps the analysis's heights over mountains.
- High ground warms the air by all the heat its surface gives, all evaporation
  reaches the column, and ice and lakes lose what the air gains.
- The rain on the maps is the water the column lost.
- The off-centred step no longer drags balanced flow.
- Heights of pressure surfaces on the maps are read at the right level.

## Changed

- Every fast part of the atmosphere step is the default: `SPECTRAL`,
  `TRACER_FIXER` and `SKIP_CHECKS` join `PHYSICS`, `POSITIVITY`, `SPONGE` and
  `LIPSCHITZ`, and the default physics computes in binary32 where it still
  used binary64 (the mass and water sums stay in binary64). The two parts that
  hold card memory step back, with one line saying why, on a card that cannot
  hold them. On a T255 L40 day the warm median step is 242 to 248 ms against
  0.5.3's 363 to 387 ms on the same 96 GB card. To 48 h, no RMSE against ASOS
  stations moves by more than 0.02, and no distance from the GFS or IFS
  analyses by more than 0.06.
  `ARWEN_GLOBAL_TURBO=0` is the one switch back.
- `go` and `run` start from any analysis and run any length: `--cycle`,
  `--hours`, `--source era5`. A shipped day named by its name starts from the
  newest GDAS cycle.
- The shipped semi-Lagrangian native days filter the analysis terrain (T127,
  T255, T383) and set two cloud options (T127 to T1023): the rain-cell ripple
  off Ecuador and the closed 500 hPa contours over the Andes are gone, the
  planetary albedo at five days falls from about 0.38 to 0.33, and the
  radiosonde Z500 error falls to 72 h from three starts.
- Maps are drawn at the model's own spacing, never coarser than half a degree
  (T1023 at 1536 x 3072); `go` takes `--nlat` and `--nlon`.

## Fixed

- `score` reads the ECMWF open-data IFS analyses from 2024-03-18 12Z on. That
  covers 13 pressure levels before 2026-05-13, no orography before 2024-12-03
  (the terrain is derived from the surface pressure), and depth-layer soil
  records before 2024-11-12 12Z. Earlier instants, whose files carry
  incomplete soil, are named as missing IFS rows.
- `da fresh` reads the card before it fetches. Where the 16-member ensemble
  filter does not fit, the plain command runs the light method and says why;
  a named filter or member count that does not fit is refused before the
  download, with what fits.
- `score` on a day before last year skips the radiosonde fetch it cannot use
  (about 18 minutes) and says why the radiosonde table is empty.
- `gpuwm-global doctor` no longer exits 1 on an engine newer than its pins: a
  seam file whose bytes moved is a note, and only a missing one is a gap. The
  seam is pinned at gpuwm 3.0.19 and 3.1.0 too.
