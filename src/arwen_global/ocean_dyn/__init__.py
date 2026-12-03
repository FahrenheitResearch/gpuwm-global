"""The dynamic ocean (stage 1): a hydrostatic Boussinesq primitive-equation
ocean on z* levels, Arakawa C grid, split-explicit free surface, KPP mixed
layer, GM eddy transport, Wright (1997) equation of state and two-band
shortwave penetration.

Design: docs/ARWEN_GLOBAL_DYNAMIC_OCEAN.md.  Off by default: nothing here is
imported unless ``[ocean] mode = "dynamic"`` (or an ``ocean`` subcommand).

Every module is array arithmetic on the module it is handed (numpy on the
host, cupy on the card), one code path for both, so the CPU tests exercise
the same arithmetic the card runs.  Written from the papers each module
names; no source is transcribed from MOM6, NEMO, POP, CICE, Icepack or CVMix.

Opt-in, experimental, off by default (the GFSv17-class configuration):
``tripolar`` (Murray 1996 conformal bipolar Arctic, 78S to 90N, 1440 x
1080 x 75 at 1/4 degree), ``sea_ice_mevp`` (5 thickness categories, 4-layer
Bitz and Lipscomb 1999 thermodynamics, C-grid mEVP after Hunke and
Dukowicz 1997 and Bouillon et al. 2013), and kpp's stage 2 (Langmuir
enhancement after Van Roekel et al. 2012, internal-tide mixing after
St. Laurent et al. 2002, LMD94 double diffusion).
"""
