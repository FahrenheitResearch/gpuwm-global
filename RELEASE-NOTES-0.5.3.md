gpuwm-global 0.5.3 (ArWen Global)

ArWen Global 0.5.3 needs `gpuwm>=3.0.8,<3.1` (the PyTorch front needs gpuwm
3.0.9 with its `torch` extra); it was checked with gpuwm 3.0.12, 3.0.14,
3.0.15 and 3.0.16. CHANGELOG.md has the full list with every figure.

The README's install and quick start are unchanged:

```bash
pip install --upgrade "gpuwm-global[gpu-cu13]"
gpuwm fetch-bridges
gpuwm-global fetch-doors
gpuwm-global fetch-analysis --cycle 2026-09-01T00 --out cases/baseline-2026090100
gpuwm fetch-geog
gpuwm-global go arwen_global_gdas_t255_native_sl_si_24h --outdir out/day
```

## Changed

- Four fast parts of the atmosphere step are the default: `PHYSICS`,
  `POSITIVITY`, `SPONGE` and `LIPSCHITZ`. `ARWEN_GLOBAL_TURBO=0` gives
  0.5.2's default run, byte for byte. On a T255 L40 48 h day against
  ASOS stations and the GFS analyses the scores are 0.5.2's within rounding
  changes, and the median step is 7.5 % shorter (16 GB sm_120 card).
- A run's receipt records the median and warm steps and the source commit; a
  timed ocean run writes `ocean-receipt.json`.

## New

- `gpuwm-global bench` (experimental): the benchmark recipe, its commands and
  a run's figures read from its own receipt (`docs/ARWEN_GLOBAL_BENCHMARKS.md`).
- `ARWEN_GLOBAL_TURBO=1` at T511 (experimental, opt-in): admitted by the run
  door on a card that holds the measured day.

## Fixed

- `gpuwm-global doctor` on gpuwm 3.0.15 and 3.0.16 no longer exits 1
  naming engine-seam files as moved: the seam is pinned at each engine
  release the package is proven on.
- The benchmark recipe's downloads retry a busy server and resume the ETOPO
  files until their digest is the pinned one.
