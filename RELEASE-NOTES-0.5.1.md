gpuwm-global 0.5.1 (ArWen Global)

ArWen Global 0.5.1 needs `gpuwm>=3.0.8,<3.1`; the PyTorch front needs gpuwm
3.0.9 with its `torch` extra. New features ship experimental and opt-in. The
defaults that change are defect fixes in the coupled ocean and the sea ice
(see CHANGELOG.md, Fixed).

The README's install and quick start are unchanged:

```bash
pip install --upgrade "gpuwm-global[gpu-cu13]"
gpuwm fetch-bridges
gpuwm-global fetch-doors
gpuwm-global fetch-analysis --cycle 2026-09-01T00 --out cases/baseline-2026090100
gpuwm fetch-geog
gpuwm-global go arwen_global_gdas_t255_native_sl_si_24h --outdir out/day
```

## New

- ArWen Global through gpuwm's PyTorch front (experimental, opt-in):
  `EngineModel.from_case("arwen-global", "t42" | "t127")` from `gpuwm.ad.torch`,
  so `torch.autograd` drives one-step windows whose backward is the package's
  own `Adjoint.gradient`. Example: `python -m arwen_global.ad.torch_example`.
  Page: `docs/adjoint.md`, "Through PyTorch".
- `gpuwm-global ocean build-grid --kind tripolar_1deg` (experimental): the
  1 degree tripolar ocean grid, 360 x 270 x 75.
- `arwen_global_gdas_t639_native_sl_si_24h` (experimental): a T639 day
  (about 21 km), a configuration row not yet run on a card.
- `GPUWM_OCEAN_FAST_CUDA=1` (experimental, off by default): fused CUDA kernels
  for the dynamic ocean and a CUDA graph for its barotropic and sea-ice
  subcycles; values differ from the default at rounding level.
- `ARWEN_SPECTRAL_COMPACT_GUARDS=1`, `ARWEN_CHECKPOINT_BATCHED_D2H=1`,
  `ARWEN_OCEAN_TAPE_SURFACE_CAST=1`, `ARWEN_ORDERED_DEVICE_RUNOFF=1`
  (experimental, off by default): each gives the same bytes as off.

## Fixed

- The run door prices the coupled ocean with the atmosphere. 0.5.0 priced the
  T127 day coupled to the 0.25 degree ocean at 6.43 GiB, the atmosphere
  alone; 0.5.1 prices it at 12.21 GiB at 8 bands.
- Moving sea ice drags the ocean in the ocean's implicit vertical solve, so
  the 2 m top layer can no longer be pushed past the ice in one step.
- Sea-ice advection counts the outflow through all four faces when it picks
  its substeps; a non-finite ice CFL is refused by name.
- Warm salty sea ice at its melting point melts whole.
- Snowfall's fresh water reaches the ocean where the snow fell.
- The ice surface temperature moves with the ice through ridging and
  rebinning.
- Forcing over dry cells no longer reaches wet ocean or ice cells.
- A grid with no wet cell gives finite books, and a layer thickness given as
  one row still diffuses.
- A map's source line names the model grid once.
