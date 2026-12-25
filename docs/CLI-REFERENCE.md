# Command reference

Every door of `gpuwm-global`, with every option, generated from the parser by
`tools/build_cli_reference.py`.  Nothing on this page is typed by hand; run
the tool after changing an option and commit what it writes.

`gpuwm-global <command> --help` prints the same text at the terminal.

**70 commands.**

- `gpuwm-global pins`
- `gpuwm-global physics-manifest`
- `gpuwm-global doctor`
- `gpuwm-global fetch-doors`
- `gpuwm-global fetch-analysis`
- `gpuwm-global score`
- `gpuwm-global obs fetch`
- `gpuwm-global obs subscribe`
- `gpuwm-global obs hours`
- `gpuwm-global obs summary`
- `gpuwm-global obs streams`
- `gpuwm-global obs anchors`
- `gpuwm-global run-plan`
- `gpuwm-global sources`
- `gpuwm-global transform-check`
- `gpuwm-global run`
- `gpuwm-global statics`
- `gpuwm-global surface-series`
- `gpuwm-global climatology fetch`
- `gpuwm-global climatology build`
- `gpuwm-global climatology qflux`
- `gpuwm-global ocean build-grid`
- `gpuwm-global ocean build-init`
- `gpuwm-global ocean init-from-state`
- `gpuwm-global ocean run`
- `gpuwm-global bench list`
- `gpuwm-global bench show`
- `gpuwm-global bench config`
- `gpuwm-global bench report`
- `gpuwm-global assimilate`
- `gpuwm-global cycle`
- `gpuwm-global da init`
- `gpuwm-global da cycle`
- `gpuwm-global da analyze`
- `gpuwm-global da fresh`
- `gpuwm-global da forecast`
- `gpuwm-global da static-covariance`
- `gpuwm-global da localisation`
- `gpuwm-global inspect`
- `gpuwm-global check-receipt`
- `gpuwm-global export-parent`
- `gpuwm-global inspect-export`
- `gpuwm-global export`
- `gpuwm-global export-mapped-parent`
- `gpuwm-global microwave`
- `gpuwm-global abi-score`
- `gpuwm-global abi-reference`
- `gpuwm-global abi-fast-model`
- `gpuwm-global migrate-level4-checkpoint`
- `gpuwm-global check-migration`
- `gpuwm-global make-regional-target`
- `gpuwm-global inspect-regional-target`
- `gpuwm-global translate-regional-frame`
- `gpuwm-global inspect-regional-frame`
- `gpuwm-global make-parent-series`
- `gpuwm-global inspect-parent-series`
- `gpuwm-global native-qualify`
- `gpuwm-global check-native-evidence`
- `gpuwm-global check-native-candidate`
- `gpuwm-global go`
- `gpuwm-global render`
- `gpuwm-global configs`
- `gpuwm-global world list`
- `gpuwm-global world new`
- `gpuwm-global world describe`
- `gpuwm-global world twin`
- `gpuwm-global world perturb`
- `gpuwm-global world diff`
- `gpuwm-global adjoint-test`
- `gpuwm-global sensitivity`

---

## `gpuwm-global pins`

## `gpuwm-global physics-manifest`

## `gpuwm-global doctor`

| option | what it does | default |
|---|---|---|
| `--json` | machine-readable report on stdout instead of the human table |  |

## `gpuwm-global fetch-doors`

| option | what it does | default |
|---|---|---|
| `--from` `DIR_OR_ZIP` | stage from a local bundle archive or a directory of built doors instead of downloading, under identical verification |  |
| `--dest` `DIR` | stage somewhere other than the default companion door directory (gpuwm-global doctor prints the resolved path) |  |
| `--list` | print what would be staged, and from where, without staging it |  |

## `gpuwm-global fetch-analysis`

| option | what it does | default |
|---|---|---|
| `--source` `{gdas,era5}` | gdas: the NCEP GDAS 0.25-degree analysis (00/06/12/18Z, the archive the engine reads reaches back to 2021-03-22 12Z); era5: ECMWF ERA5 from Google's public ARCO store, any hour from 1940 to about six days ago, no key | `gdas` |
| `--out` `OUT` | directory the analysis object and its manifest land in (default data/gdas-analysis, or data/era5-analysis/YYYYMMDDHH with --source era5) |  |
| `--cycle` `YYYY-MM-DDTHH` | the analysis time to fetch; without it, the newest published GDAS cycle (required with --source era5) |  |
| `--engine` `{auto,rust,python}` | which transport the engine's GDAS fetch route uses | `auto` |
| `--quiet` | do not print the transport's own progress lines |  |

## `gpuwm-global score`

| option | what it does | default |
|---|---|---|
| `run_dir` (positional) | the output directory of `gpuwm-global run` (any truncation) |  |
| `--out` `OUT` | directory the scorecard (scorecard.json, scorecard.txt), the door records and the fetched analyses land in |  |
| `--hours` `HOURS` | the leads to score, in hours; default every checkpoint after the start |  |
| `--label` `LABEL` | the model's row label (default arwen-global-t<N>) |  |
| `--asos-record` `ASOS_RECORD` | a `rw_asos decode` record (gpuwm-obs.asos-surface.v2) covering the leads; default: fetch and decode one through rw_asos |  |
| `--igra2-table` `IGRA2_TABLE` | a `rw_igra2 table` neutral table covering the leads; default: fetch and decode one through rw_igra2 |  |
| `--reference` `LABEL=FILE` | an analysis already on disk, LABEL one of gfs, ifs; repeat per file | `[]` |
| `--families` `FAMILIES` | the reference centres to fetch analyses for (comma-separated) | `gfs,ifs` |
| `--no-fetch-references` | score only the --reference files given; fetch no analysis |  |
| `--initial-analysis` `INITIAL_ANALYSIS` | the run's initial analysis file when the receipt's recorded path is not on this machine (its SHA-256 must be the one the receipt recorded) |  |

## `gpuwm-global obs`

### `gpuwm-global obs fetch`

| option | what it does | default |
|---|---|---|
| `--stream` `{awc-metar,cdaac-ro,gnss-ro,goes-dmw,iem-metar,igra2,madis-aircraft,ndbc,nws-upper-air-text,wis2}` | _(the parser declares no help text for this option)_ |  |
| `--start` `START` | window start, ISO-8601 UTC |  |
| `--end` `END` | window end, ISO-8601 UTC |  |
| `--out` `OUT` | directory; the stream lands under <out>/<stream>/ |  |
| `--networks` `NETWORKS` | iem-metar: comma-separated IEM networks, or 'all' (default) |  |
| `--stations` `STATIONS` | igra2 or ndbc: comma-separated station ids (default all) |  |
| `--satellites` `SATELLITES` | goes-dmw: comma-separated, default G18,G19 |  |
| `--seconds` `SECONDS` | wis2: how long to subscribe (default 600) |  |
| `--missions` `MISSIONS` | cdaac-ro: comma-separated missions (default cosmic2,paz,kompsat5) |  |
| `--archive` `ARCHIVE` | wis2: a subscriber's archive directory to decode for the window instead of subscribing now |  |

### `gpuwm-global obs subscribe`

| option | what it does | default |
|---|---|---|
| `--stream` `{wis2}` | the stream to subscribe to; only doors that read a live feed are listed |  |
| `--out` `OUT` | directory; the archive lands under <out>/<stream>/archive/ |  |
| `--seconds` `SECONDS` | how long to stay subscribed (default 600) | `600` |

### `gpuwm-global obs hours`

| option | what it does | default |
|---|---|---|
| `--tables` `TABLES` | neutral tables (v2 or v1) |  |
| `--start` `START` | first analysis instant, ISO-8601 UTC |  |
| `--end` `END` | last analysis instant, ISO-8601 UTC |  |
| `--cycle-s` `CYCLE_S` | cycle length in seconds | `3600` |
| `--cutoff` `CUTOFF` | information cutoff: an ISO-8601 instant, or 'analysis' for each hour's own instant; rows received later are dropped and counted, rows without a receipt time are kept and counted |  |
| `--thin-grid` `THIN_GRID` | NLAT,NLON: keep one row per source, variable, cell and ln p layer, the one nearest the analysis instant |  |
| `--out` `OUT` | directory for the hourly tables and hours.json |  |

### `gpuwm-global obs summary`

| option | what it does | default |
|---|---|---|
| `--dir` `DIR` | the directory `fetch` wrote the streams under |  |

### `gpuwm-global obs streams`

### `gpuwm-global obs anchors`

## `gpuwm-global run-plan`

| option | what it does | default |
|---|---|---|
| `plan` (positional) | a gpuwm.run-plan.v1 document: which route to execute, which config to execute it with, and where the outputs land |  |
| `--resolve` | print the fully resolved configuration plus every automatic resolution as one JSON document, and run nothing |  |
| `--estimate` | print this plan's VRAM estimate and output-checkpoint counts as one JSON document, and run nothing |  |
| `--catalog` | print the renderer's product catalog as one JSON document -- what may be put in the render_products run option, and which of those a global tape can draw -- and run nothing; needs no plan |  |
| `--sources` | print the source registry as one JSON document -- every source this model initializes from or scores against, and whether the installed engine carries its authority mapping -- and run nothing; needs no plan |  |
| `--physics-profiles` | print the physics menu as one JSON document -- the reference suite and the native suite, which shipped experiments bind each, and what the INSTALLED engine can actually run -- and run nothing; needs no plan |  |
| `--probe` | print this machine's device inventory and readiness as one JSON document; needs no plan. The device inventory is NVML only and creates no CUDA context |  |
| `--no-readiness` | with --probe, report the device inventory only: the NVML-only half, safe to poll on a card that is busy |  |

## `gpuwm-global sources`

| option | what it does | default |
|---|---|---|
| `source` (positional) | print ONE row in full, named by its registry id or any alias it declares (omit for the listing) |  |
| `--json` | emit the registry document instead of the table -- the gpuwm.run-plan.sources.v1 schema, narrowed to the one row when ID is given |  |

## `gpuwm-global transform-check`

| option | what it does | default |
|---|---|---|
| `--truncation` `TRUNCATION` | _(the parser declares no help text for this option)_ | `15` |
| `--backend` `{numpy,cupy}` | _(the parser declares no help text for this option)_ | `numpy` |
| `--precision` `{float32,float64}` | _(the parser declares no help text for this option)_ | `float64` |
| `--dealias-factor` `DEALIAS_FACTOR` | _(the parser declares no help text for this option)_ | `1.5` |

## `gpuwm-global run`

| option | what it does | default |
|---|---|---|
| `config` (positional) | ArWen Global experiment TOML (truncation, vertical coordinate, physics suite, gates, and [time] integrator: 'sl_si', the two-time-level semi-Lagrangian core, is the default at every truncation and steps 300 s when dt_s is omitted, with its own drain and gather (order 16 at 720 s, the six-point gather, off-centring 0.55) when those are omitted (at equal cost it grades five scorecard rows better, four worse and nine level against the Eulerian core, better at the surface on temperature and wind and worse on dewpoint and aloft, the rows named on the door page, at about a quarter of the wall per forecast day); 'imex_ssp3', the Eulerian IMEX pair, is selectable by name, its step bounded by the wind and set by a rule when dt_s is omitted (the largest whole step keeping the strongest analysis day on disk under 0.70 of the CFL gate: 90 s at T255, 60 s at T383, 40 s at T533), its ten-step identity pinned) |  |
| `--outdir` `OUTDIR` | where the checkpoints and the self-hashed receipt are written (default out/arwen-global) | `out/arwen-global` |
| `--restart` `RESTART` | continue from this checkpoint instead of the cold state; the config hash it carries has to be this config's |  |
| `--member` `MEMBER` | ensemble member number for the config's [stochastic] table: with --ensemble-seed it keys every SPPT/SKEB pattern this member draws (refused without an enabled [stochastic] table) |  |
| `--ensemble-seed` `ENSEMBLE_SEED` | the ensemble's stochastic-physics seed (default: the table's seed, 53) |  |
| `--branch-from-other-config` | with --restart: admit a checkpoint written under another config hash, an exact twin that differs from its parent run by a deliberate config change; the receipt records both hashes under branch (default off: such a restart is refused) |  |
| `--overwrite` | replace this run's own files in --outdir; without it an existing output is refused rather than half-rewritten |  |
| `--until-s` `UNTIL_S` | stop the integration at this model time in seconds from the run's start instead of the config's duration_s (a cycling segment: the next segment restarts from the checkpoint this one ends on); the config identity is unchanged and the receipt records the segment end |  |
| `--tapes` `DIR` | also write the wrfout tape of every checkpoint this run writes into DIR, from the run's own state and beside the forecast: the same file `export` writes from that checkpoint, without a second process; a tape that fails is reported and left to `export`, and a run whose state is parked in host memory or spread over cards writes none; outside the config identity |  |
| `--tape-nlat` `TAPE_NLAT` | latitude points of the --tapes grid (default: the model's own spacing, never coarser than half a degree, as export's --nlat) |  |
| `--tape-nlon` `TAPE_NLON` | longitude points of the --tapes grid (default: the model's own, never below 720, as export's --nlon) |  |
| `--profile-steps` `PROFILE_STEPS` | time every operator of this many steps (after --profile-warmup unprofiled ones) on the host and on the device stream, write profile.json beside the receipt and print the table; the run itself is unchanged (default 0, off) | `0` |
| `--profile-warmup` `PROFILE_WARMUP` | steps left unprofiled before the profiled window (default 2: table builds, kernel compiles and the allocator's first shapes are not a step's steady cost) | `2` |
| `--surface-series` `NPZ` | follow this dated SST / sea-ice series (built by `gpuwm-global surface-series`): the SST every step, the sea ice at each record, the greenness daily; overrides [surface_update] series. Without one the surface holds its cold-start values |  |
| `--forcing` `RECORD[:OPTIONS]` | pull the run toward this stored record of large scales before every step, x <- x + a L (x_rec - x) with a = 1 - exp(-dt/tau), and write the pull per field and level to forcing_ledger.json (options key=value;...: tau_h (6; inf observes without pulling), full_degree (42), zero_degree (43), fields (vorticity,divergence,theta), start_h, end_h, offset_h, level_weights, window_h); off by default, outside the config identity, recorded in the receipt and in the checkpoints' forcing_history |  |
| `--write-forcing-record` `OUT.npz[:OPTIONS]` | write a record of this run's own low degrees for --forcing (options: degree (42), every_h (the output interval), fields (all five), dtype (complex128 or complex64)); off by default |  |
| `--coupled-ocean` `CASE_DIR` | experimental, off by default: couple the gpuwm-ocean ocean and sea ice (pip install "gpuwm-global[ocean]") to this run's atmosphere; CASE_DIR is a gpuwm-ocean real-Earth case (gpuwm-ocean init); couples every 1800 s with 900 s ocean steps ([ocean] coupled_interval_s / coupled_dt_ocn_s in the TOML set others) |  |
| `--coupled-ocean-rivers` `{routed,table}` | experimental, off by default: where the coupled ocean's river water comes from; routed (the default: the atmosphere's land outflow, routed to the nearest ocean columns) or table (the case's river table, gpuwm-ocean init --runoff dai2017; the routed outflow is then not handed over); [ocean] coupled_ocean_rivers in the TOML |  |
| `--cycle` `CYCLE` | the analysis the forecast starts from: newest (the newest published GDAS cycle), a cycle YYYY-MM-DDTHH (GDAS runs at 00, 06, 12 and 18Z; ERA5 any hour), or config (the analysis and instant the config names); fetched by the door into --analysis-dir and reused there (default: the config's own) |  |
| `--hours` `HOURS` | forecast length in hours (default: the config's duration_s; the shipped days run 24) |  |
| `--source` `{gdas,era5}` | gdas: the NCEP GDAS 0.25-degree analysis; era5: ECMWF ERA5 from Google's public ARCO store, any hour from 1940 to about six days ago, no key (needs --cycle YYYY-MM-DDTHH) (default gdas) |  |
| `--analysis-dir` `DIR` | where the fetched analysis lands (default data/<source>-analysis/<YYYYMMDDHH>) |  |
| `--latitude-bands` `N` | how many latitude bands grid space is streamed through (config [memory].latitude_bands, default 0 = the sizer chooses): 1 is the resident run, and above one every grid-space operator of the step runs a band at a time while spectral space stays whole. The Legendre contraction keeps K = N = nlat at every band count, so the band count changes no arithmetic and enters no identity: a banded run shares a config hash, a checkpoint lineage and a receipt with the resident run and reproduces its checkpoints byte for byte. It buys capacity, not speed: a truncation the card cannot hold resident runs, and one that fits gains nothing. NOTHING HAS TO BE SET: with no memory flag and no [memory] table the sizer reads the card first and chooses this and the host tier together, and the receipt's 'sizer' block says what it chose and why |  |
| `--host-spill` `{auto,on,off}` | whether the persistent grid state -- the ten grid tracers, the surface reservoirs and the native physics namespace -- lives in pinned host memory instead of on the card (config [memory].host_spill, default 'auto'). It reaches the card only as the copy its consumer builds anyway, so what stops existing is the original standing beside that copy for the life of the run. 'auto' parks the minimum the predicted peak needs, coldest slice first; 'on' parks all three; 'off' keeps every slice on the card. Memory only, same bits: a spilled run reproduces the resident run's checkpoints byte for byte and shares its config hash. WHAT IT BUYS, MEASURED 2026-09-06 at the ten-step probe of record with nothing set: T383 L40 (34.7 km) starts, fits and reports on a 16 GB RTX 5070 Ti, which it does not do resident at any radiation chunk, and T533 L40 (25.0 km) on a 32 GB RTX 5090, which ran out of memory at step 1 before this work. T533 on a 16 GB card, and T799 on either, are refused at the door by name |  |
| `--cards` `P` | how many GPUs share the band schedule (config [memory].cards, default 1). Grid space is partitioned by latitude band and spectral space is replicated; in the default 'gather' exchange the waist rows cross the wire and the Legendre contraction still runs at K = N = nlat on every card, so two cards return the single-card answer bit for bit. Every rank needs --card-rank and the same --card-addresses list. A link slower than the 2.0 GB/s the two-card speed figures assume does not fail the run: its receipt carries the measured rate and a named warning, and no two-card speedup is claimed |  |
| `--card-exchange` `{gather,partial}` | 'gather' (default) ships the Fourier waist's latitude rows and keeps the contraction whole, which is bit-identical to one card and enters no identity; 'partial' ships partial Legendre sums and adds them in rank order, which is a third of the bytes and a CHANGE OF ARITHMETIC that carries its own pin and joins the config hash |  |
| `--card-axis` `{band,order}` | which decomposition a run above one card uses (config [memory].card_axis, default 'band'). 'band' partitions grid space by latitude and gathers waist rows -- the SPEED axis, and the one a model run uses. 'order' partitions the Legendre orders and gathers coefficient columns, holding one card's fraction of the table -- the CAPACITY axis past the whole-table wall, proven bit-identical at the transform and refused for a model run until a truncation that needs it has a card that fits it |  |
| `--card-agreement` `{refuse,record}` | what a gather run above one card does when its cards return different bits for a contraction the step presents (config [memory].card_agreement, default 'refuse'). 'refuse' stops the run by name at that contraction, before the waist it feeds is assembled from both cards' rows. 'record' carries on, lists every disagreeing shape in the receipt and FAILS the run's two_card_contractions_agree gate row: a timing device for a pair of unlike cards whose bits do not agree, and never a run of record |  |
| `--card-rank` `R` | this process's rank, 0-based, inside --cards. On a CUDA backend the rank runs on its own card: its local rank among the ranks whose --card-addresses name the same host picks the card (CUDA_VISIBLE_DEVICES is narrowed to it; a single entry already set is kept, a list is indexed), and two ranks on one card are refused by device UUID |  |
| `--card-addresses` `H:P,H:P` | the rendezvous host:port of every rank IN RANK ORDER, comma separated. Use the address of the fast interconnect between the cards, not the management network |  |
| `--card-transport` `{auto,tcp,nccl}` | 'auto' (default) carries the device exchanges on NCCL when every rank runs on a CUDA device and can open it (in one box: NVLink or PCIe peer traffic, no host staging), and on the TCP mesh otherwise; it never refuses. When NCCL fails while it is brought up (the communicator or its first collective) on any rank, every rank drops it together and the TCP mesh carries the run; across hosts NCCL is given the interface that routes to the card addresses unless NCCL_SOCKET_IFNAME is set, and the receipt says which transport ran and why. The TCP mesh is always the rendezvous and the host channel. Both move bytes only, so the answer is the same on either; 'nccl' refuses by name where it cannot be built, 'tcp' never tries NCCL |  |
| `--card-weights` `W,W` | one relative card speed per rank, in rank order, overriding the per-band cost profile measured at run start. The assignment is outside the arithmetic (gate BIT-6), so this changes who computes a row and not what the row is |  |
| `--card-halo-rows` `N` | latitude rows exchanged across a card boundary for the meridional sweep's deep halo (default 16). It must cover 2n for the step's sub-step count n; a step that needs more is refused by name rather than swept from stale neighbour rows |  |
| `--spectral-chunk` `SPECTRAL_CHUNK` | widest field stack one transform call carries (config [memory].spectral_chunk, default 6): a smaller chunk bounds the complex Fourier temporaries a wide stack materializes and costs one more pass of the per-order loop; it is the Legendre GEMM's M dimension and moves bits at a narrow vertical ladder, so it carries its own config identity |  |
| `--synthesis-memo` `{on,off}` | serve repeated syntheses of one state within a step from a memo (default on); off recomputes every synthesis, which is the memory-tightest form and the same bits: a ten-step T255 native A/B is byte-identical across all 126 checkpoint arrays, so the two share one config hash and one lineage |  |
| `--legendre-band` `LEGENDRE_BAND` | orders per packed Legendre band (config [memory].legendre_band, default 32): the strided-batched GEMM's batch count on cupy, and ARITHMETIC there - a band other than 32 changes the analysis of a single plane by about 4e-06 at T255 float32 and takes a ten-step run to a different state, so it carries its own config and transform identity and a checkpoint written under it will not restart under another |  |
| `--streaming` `{on,off}` | hold no Legendre table and regenerate the basis one band of orders at a time (default off): the entry point for a truncation whose tables do not fit, at 37.7x a resident synthesis and 15,144x a resident analysis (MEASURED T383) |  |
| `--retain-legendre-bands` `{on,off}` | EXPERIMENTAL (config [memory].retain_legendre_bands, default off): hold every Legendre band's dense expansion on the card instead of rebuilding it per contraction; the same bits, about one dense table more per resident table, priced by the sizer and kept only when the card's free memory covers the run's predicted peak (cupy, one card, resident tables) |  |
| `--device-allocator` `{default,slab,async}` | which allocator the run spends its device bytes through (config [memory].device_allocator, default 'default'): 'default' is the CuPy pool the process already carries, which held the least over what the run had live and cost the least wall on both shapes measured on an RTX 5070 Ti 2026-09-06, and which the run holds to the pool figure of the plan the door priced, raising that limit when an allocation does not fit under it (a CUPY_GPU_MEMORY_LIMIT set in the environment stands instead, and the run then sets none of its own); 'slab' takes one contiguous arena before the first model byte and extends it, cutting it with an exact-fit coalescing free list, so what the card holds is the arena and no pool's binned free blocks; 'async' installs the driver's cudaMallocAsync pool. Memory only, same bits: a ten-step checkpoint gate is byte-identical under each (T85, 3 checkpoints, 45 arrays) |  |

## `gpuwm-global statics`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the experiment TOML whose grid (truncation, nlat, nlon, dealias) and [statics] table select the build |  |
| `--out` `OUT` | cache file to write; the default is the path the run itself reads, <cache_dir>/arwen-global-statics-T<t>-<nlat>x<nlon>-<geog_data_res>.npz (a different --out is not found by the run unless [statics] cache_dir names its directory) |  |
| `--overwrite` | replace an existing cache and its sidecar |  |
| `--sector-degrees` `SECTOR_DEGREES` | longitude width of one build sector (default 30; bounds the source window read at once) | `30.0` |
| `--geog-root` `GEOG_ROOT` | the WPS_GEOG archive to build from, overriding [statics] geog_root for this build only. Without it the config's own value is used, and without that the engine's archive search answers. A flag is here because the archive is a property of the MACHINE and the config is a property of the EXPERIMENT: pinning a machine path inside a shipped experiment is how a config stops working on the next machine |  |
| `--orographic` | build the sub-grid orography statistics (VAR, CON, OA1-4, OL1-4 from WPS_GEOG orogwd_10m) the orographic drag orographic_drag = "kim-gwdo" reads, instead of the land-surface statics; the land-surface cache for this grid must exist already (its land mask zeroes the water columns). Written beside it as <stem>-orogwd_10m.npz; --out names another file, as for the land-surface cache |  |

## `gpuwm-global surface-series`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the experiment whose grid and statics the series is built for |  |
| `--source` `SOURCE` | a row of arwen_global/data/surface_series_sources.json (gdas-analysis: hindcast; gfs-forecast: one cycle's own SST) |  |
| `--cycle` `YYYYMMDDHH` | the first record's time (the forecast cycle) |  |
| `--hours` `HOURS` | the span the records cover, at least the run's duration (required unless --anomaly-reference) |  |
| `--interval-hours` `INTERVAL_HOURS` | hours between records (default 24) | `24.0` |
| `--anomaly-reference` | build the [ocean] anomaly reference instead: --cycle is the run's start and the records are the 28 six-hourly analyses of the 7 days before it, read with the analysis sea ice as land in the open-water rule (for anomaly_reference_series) |  |
| `--out` `OUT` | the series .npz to write |  |
| `--table` `TABLE` | another source table (default: the packaged one) |  |

## `gpuwm-global climatology`

### `gpuwm-global climatology fetch`

| option | what it does | default |
|---|---|---|
| `--with-mld` | add the WOA18 monthly mixed-layer depth (row woa18-a5b7-mld, about 85 MB, looked for first in the regional engine's ocean cache) to the default OISST 1991-2020 SST and sea-ice row (about 77 MB) |  |
| `--cache` `DIR` | where the source files are staged and the built file goes by default (default: $GPUWM_GLOBAL_CLIMATOLOGY, else arwen-global-climatology beside the case data) |  |
| `--table` `TABLE` | another source table (default: the packaged arwen_global/data/surface_climatology_sources.json) |  |
| `--from` `DIR` | copy the files from this folder instead of the network; they are verified the same way |  |

### `gpuwm-global climatology build`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the experiment whose grid and real statics the climatology is built for |  |
| `--with-mld` | add the WOA18 monthly mixed-layer depth (row woa18-a5b7-mld, about 85 MB, looked for first in the regional engine's ocean cache) to the default OISST 1991-2020 SST and sea-ice row (about 77 MB) |  |
| `--cache` `DIR` | where the source files are staged and the built file goes by default (default: $GPUWM_GLOBAL_CLIMATOLOGY, else arwen-global-climatology beside the case data) |  |
| `--table` `TABLE` | another source table (default: the packaged arwen_global/data/surface_climatology_sources.json) |  |
| `--out` `NPZ` | the climatology file to write (default: in the cache, named by truncation, grid and geography selection) |  |

### `gpuwm-global climatology qflux`

| option | what it does | default |
|---|---|---|
| `qflux_args` (positional) | CHECKPOINT [CHECKPOINT ...] --out NPZ [--smoothing-truncation N], or second-pass QFLUX --climatology NPZ --slab-run DIR [--slab-run DIR ...] --out NPZ (F_cal corrected by long slab runs that read QFLUX), read by arwen_global.ocean_qflux.main |  |

## `gpuwm-global ocean`

### `gpuwm-global ocean build-grid`

| option | what it does | default |
|---|---|---|
| `--etopo-bed` `ETOPO_BED` | _(the parser declares no help text for this option)_ |  |
| `--etopo-surface` `ETOPO_SURFACE` | _(the parser declares no help text for this option)_ |  |
| `--out` `OUT` | _(the parser declares no help text for this option)_ |  |
| `--kind` `{regular_1deg,tripolar_025,tripolar_1deg}` | tripolar_025: the opt-in GFSv17-class grid; tripolar_1deg: the same grid at 1 degree (360 x 270 x 75, the one that fits beside a 60 km atmosphere on a 32 GB card) (both experimental) | `regular_1deg` |

### `gpuwm-global ocean build-init`

| option | what it does | default |
|---|---|---|
| `--grid` `GRID` | _(the parser declares no help text for this option)_ |  |
| `--valid` `VALID` | YYYYMMDDHH |  |
| `--godas-dir` `GODAS_DIR` | GODAS pentads (the default start) |  |
| `--woa-dir` `WOA_DIR` | _(the parser declares no help text for this option)_ |  |
| `--start` `{godas,rtofs}` | the start's source: godas (default) or, on a tripolar grid, rtofs (experimental, opt-in: the day's NOAA RTOFS nowcast; needs --rtofs-dir) | `godas` |
| `--rtofs-dir` `RTOFS_DIR` | with --start rtofs: the dated folder 'gpuwm-ocean fetch --date D --analysis rtofs' wrote (it holds rtofs/rtofs_0p25/) |  |
| `--barotropic` `{remove,godas}` | _(the parser declares no help text for this option)_ | `remove` |
| `--out` `OUT` | _(the parser declares no help text for this option)_ |  |

### `gpuwm-global ocean init-from-state`

| option | what it does | default |
|---|---|---|
| `--grid` `GRID` | _(the parser declares no help text for this option)_ |  |
| `--base-init` `BASE_INIT` | _(the parser declares no help text for this option)_ |  |
| `--state` `STATE` | _(the parser declares no help text for this option)_ |  |
| `--out` `OUT` | _(the parser declares no help text for this option)_ |  |

### `gpuwm-global ocean run`

The ocean-only run forced by GODAS pentad fluxes. RESUMES BY DEFAULT: a run into an --out folder that already holds state-*.npz continues from the newest of them (bit for bit the uninterrupted run) and says so on its first line; --fresh starts over instead.

| option | what it does | default |
|---|---|---|
| `--grid` `GRID` | _(the parser declares no help text for this option)_ |  |
| `--init` `INIT` | _(the parser declares no help text for this option)_ |  |
| `--godas-dir` `GODAS_DIR` | _(the parser declares no help text for this option)_ |  |
| `--start` `START` | YYYYMMDDHH |  |
| `--days` `DAYS` | _(the parser declares no help text for this option)_ |  |
| `--out` `OUT` | the run's folder; when it already holds state-*.npz the run resumes from the newest (see --fresh) |  |
| `--fresh` | start over from --init: remove this run's own files in --out first (state-*.npz, ice-state.npz, rows.jsonl, run.json, maps-day*/) instead of resuming from the newest state-*.npz there |  |
| `--xp` `{cupy,numpy}` | _(the parser declares no help text for this option)_ | `cupy` |
| `--checkpoint-days` `CHECKPOINT_DAYS` | _(the parser declares no help text for this option)_ | `5.0` |
| `--sst-restore-days` `SST_RESTORE_DAYS` | restore the top cell toward GODAS's own SST over this many days (the restored arm); on a tripolar grid it is on by default at GODAS's own rate (its 10 m over 5 days: 1 day on the 2 m top level); 0 turns it off |  |
| `--preset` `{stage1,gfsv17}` | the grid's own configuration when omitted: stage1 on the 1 degree grid, gfsv17 (the GFSv17-class configuration, 900 s) on a tripolar grid, where stage1 is refused |  |
| `--sea-ice` `{none,mevp_5cat}` | mevp_5cat: the opt-in 5-category mEVP sea ice of the GFSv17-class configuration (experimental; ocean-only, refused in a coupled run) | `none` |
| `--ice-start` `ICE_START` | OISST v2.1 daily file |  |
| `--maps` | draw maps with gpuwm's renderer |  |

## `gpuwm-global bench`

### `gpuwm-global bench list`

### `gpuwm-global bench show`

| option | what it does | default |
|---|---|---|
| `case` (positional) | _(the parser declares no help text for this option)_ |  |
| `--mode` `{plain,profile}` | plain, or profile (ARWEN_GLOBAL_TURBO=1, the package's one fast switch) | `plain` |
| `--out` `OUT` | the run's folder (default out/CASE-MODE) |  |

### `gpuwm-global bench config`

| option | what it does | default |
|---|---|---|
| `name` (positional) | the config's name (bench list shows them) |  |
| `--out` `OUT` | _(the parser declares no help text for this option)_ | `.` |

### `gpuwm-global bench report`

| option | what it does | default |
|---|---|---|
| `run_dir` (positional) | _(the parser declares no help text for this option)_ |  |
| `--json` | the figures as JSON |  |

## `gpuwm-global assimilate`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the experiment TOML the checkpoint was run under, or a shipped experiment's bare name |  |
| `--latitude-bands` `N` | how many latitude bands grid space is streamed through (config [memory].latitude_bands, default 0 = the sizer chooses): 1 is the resident run, and above one every grid-space operator of the step runs a band at a time while spectral space stays whole. The Legendre contraction keeps K = N = nlat at every band count, so the band count changes no arithmetic and enters no identity: a banded run shares a config hash, a checkpoint lineage and a receipt with the resident run and reproduces its checkpoints byte for byte. It buys capacity, not speed: a truncation the card cannot hold resident runs, and one that fits gains nothing. NOTHING HAS TO BE SET: with no memory flag and no [memory] table the sizer reads the card first and chooses this and the host tier together, and the receipt's 'sizer' block says what it chose and why |  |
| `--host-spill` `{auto,on,off}` | whether the persistent grid state -- the ten grid tracers, the surface reservoirs and the native physics namespace -- lives in pinned host memory instead of on the card (config [memory].host_spill, default 'auto'). It reaches the card only as the copy its consumer builds anyway, so what stops existing is the original standing beside that copy for the life of the run. 'auto' parks the minimum the predicted peak needs, coldest slice first; 'on' parks all three; 'off' keeps every slice on the card. Memory only, same bits: a spilled run reproduces the resident run's checkpoints byte for byte and shares its config hash. WHAT IT BUYS, MEASURED 2026-09-06 at the ten-step probe of record with nothing set: T383 L40 (34.7 km) starts, fits and reports on a 16 GB RTX 5070 Ti, which it does not do resident at any radiation chunk, and T533 L40 (25.0 km) on a 32 GB RTX 5090, which ran out of memory at step 1 before this work. T533 on a 16 GB card, and T799 on either, are refused at the door by name |  |
| `--cards` `P` | how many GPUs share the band schedule (config [memory].cards, default 1). Grid space is partitioned by latitude band and spectral space is replicated; in the default 'gather' exchange the waist rows cross the wire and the Legendre contraction still runs at K = N = nlat on every card, so two cards return the single-card answer bit for bit. Every rank needs --card-rank and the same --card-addresses list. A link slower than the 2.0 GB/s the two-card speed figures assume does not fail the run: its receipt carries the measured rate and a named warning, and no two-card speedup is claimed |  |
| `--card-exchange` `{gather,partial}` | 'gather' (default) ships the Fourier waist's latitude rows and keeps the contraction whole, which is bit-identical to one card and enters no identity; 'partial' ships partial Legendre sums and adds them in rank order, which is a third of the bytes and a CHANGE OF ARITHMETIC that carries its own pin and joins the config hash |  |
| `--card-axis` `{band,order}` | which decomposition a run above one card uses (config [memory].card_axis, default 'band'). 'band' partitions grid space by latitude and gathers waist rows -- the SPEED axis, and the one a model run uses. 'order' partitions the Legendre orders and gathers coefficient columns, holding one card's fraction of the table -- the CAPACITY axis past the whole-table wall, proven bit-identical at the transform and refused for a model run until a truncation that needs it has a card that fits it |  |
| `--card-agreement` `{refuse,record}` | what a gather run above one card does when its cards return different bits for a contraction the step presents (config [memory].card_agreement, default 'refuse'). 'refuse' stops the run by name at that contraction, before the waist it feeds is assembled from both cards' rows. 'record' carries on, lists every disagreeing shape in the receipt and FAILS the run's two_card_contractions_agree gate row: a timing device for a pair of unlike cards whose bits do not agree, and never a run of record |  |
| `--card-rank` `R` | this process's rank, 0-based, inside --cards. On a CUDA backend the rank runs on its own card: its local rank among the ranks whose --card-addresses name the same host picks the card (CUDA_VISIBLE_DEVICES is narrowed to it; a single entry already set is kept, a list is indexed), and two ranks on one card are refused by device UUID |  |
| `--card-addresses` `H:P,H:P` | the rendezvous host:port of every rank IN RANK ORDER, comma separated. Use the address of the fast interconnect between the cards, not the management network |  |
| `--card-transport` `{auto,tcp,nccl}` | 'auto' (default) carries the device exchanges on NCCL when every rank runs on a CUDA device and can open it (in one box: NVLink or PCIe peer traffic, no host staging), and on the TCP mesh otherwise; it never refuses. When NCCL fails while it is brought up (the communicator or its first collective) on any rank, every rank drops it together and the TCP mesh carries the run; across hosts NCCL is given the interface that routes to the card addresses unless NCCL_SOCKET_IFNAME is set, and the receipt says which transport ran and why. The TCP mesh is always the rendezvous and the host channel. Both move bytes only, so the answer is the same on either; 'nccl' refuses by name where it cannot be built, 'tcp' never tries NCCL |  |
| `--card-weights` `W,W` | one relative card speed per rank, in rank order, overriding the per-band cost profile measured at run start. The assignment is outside the arithmetic (gate BIT-6), so this changes who computes a row and not what the row is |  |
| `--card-halo-rows` `N` | latitude rows exchanged across a card boundary for the meridional sweep's deep halo (default 16). It must cover 2n for the step's sub-step count n; a step that needs more is refused by name rather than swept from stale neighbour rows |  |
| `--spectral-chunk` `SPECTRAL_CHUNK` | widest field stack one transform call carries (config [memory].spectral_chunk, default 6): a smaller chunk bounds the complex Fourier temporaries a wide stack materializes and costs one more pass of the per-order loop; it is the Legendre GEMM's M dimension and moves bits at a narrow vertical ladder, so it carries its own config identity |  |
| `--synthesis-memo` `{on,off}` | serve repeated syntheses of one state within a step from a memo (default on); off recomputes every synthesis, which is the memory-tightest form and the same bits: a ten-step T255 native A/B is byte-identical across all 126 checkpoint arrays, so the two share one config hash and one lineage |  |
| `--legendre-band` `LEGENDRE_BAND` | orders per packed Legendre band (config [memory].legendre_band, default 32): the strided-batched GEMM's batch count on cupy, and ARITHMETIC there - a band other than 32 changes the analysis of a single plane by about 4e-06 at T255 float32 and takes a ten-step run to a different state, so it carries its own config and transform identity and a checkpoint written under it will not restart under another |  |
| `--streaming` `{on,off}` | hold no Legendre table and regenerate the basis one band of orders at a time (default off): the entry point for a truncation whose tables do not fit, at 37.7x a resident synthesis and 15,144x a resident analysis (MEASURED T383) |  |
| `--retain-legendre-bands` `{on,off}` | EXPERIMENTAL (config [memory].retain_legendre_bands, default off): hold every Legendre band's dense expansion on the card instead of rebuilding it per contraction; the same bits, about one dense table more per resident table, priced by the sizer and kept only when the card's free memory covers the run's predicted peak (cupy, one card, resident tables) |  |
| `--device-allocator` `{default,slab,async}` | which allocator the run spends its device bytes through (config [memory].device_allocator, default 'default'): 'default' is the CuPy pool the process already carries, which held the least over what the run had live and cost the least wall on both shapes measured on an RTX 5070 Ti 2026-09-06, and which the run holds to the pool figure of the plan the door priced, raising that limit when an allocation does not fit under it (a CUPY_GPU_MEMORY_LIMIT set in the environment stands instead, and the run then sets none of its own); 'slab' takes one contiguous arena before the first model byte and extends it, cutting it with an exact-fit coalescing free list, so what the card holds is the arena and no pool's binned free blocks; 'async' installs the driver's cudaMallocAsync pool. Memory only, same bits: a ten-step checkpoint gate is byte-identical under each (T85, 3 checkpoints, 45 arrays) |  |
| `checkpoint` (positional) | background state to analyse |  |
| `--obs` `PATH_OR_URL` | observation CSV stream (URL or local path, gzip ok); repeatable |  |
| `--length-scale-km` `LENGTH_SCALE_KM` | horizontal influence radius of one report (default 300) |  |
| `--max-age-minutes` `MAX_AGE_MINUTES` | discard reports older than this before the analysis time (default 90) |  |
| `--elevation-limit-m` `ELEVATION_LIMIT_M` | discard a surface report whose station elevation differs from the model's by more than this (default 500) |  |
| `--wind-balance` `{rotational,unconstrained}` | how the wind increment enters the state: rotational (default) applies its streamfunction part only; unconstrained also applies the divergence the scalar spreading produced, which is gravity-wave energy, kept for measuring against the default |  |
| `--moisture-update` `{on,off}` | analyse dewpoint reports into specific humidity (default off): the dewpoint innovation spread with its own vertical localization, the vapor re-derived at every level, capped at saturation and floored at zero; selectable because on the graded 24 h cycle it won the 2 m dewpoint (18 h bias -2.76 to -0.97 K) and lost sea-level pressure (2.70 to 4.19 hPa rmse) beyond the admission rule; off leaves water untouched as the v1 door did |  |
| `--humidity-decay-height-m` `HUMIDITY_DECAY_HEIGHT_M` | e-folding height above the surface of a surface dewpoint report's moisture increment (default 1500) |  |
| `--out` `OUT` | checkpoint to write the analysis to; the o-minus-b/o-minus-a report is written beside it |  |
| `--analysis-time` `ANALYSIS_TIME` | ISO-8601 analysis instant; default is the newest decoded report |  |
| `--overwrite` | replace an existing analysis checkpoint and report |  |

## `gpuwm-global cycle`

| option | what it does | default |
|---|---|---|
| `config` (positional) | ArWen Global experiment TOML; its duration_s is the end of the whole run, cycle and forecast |  |
| `--latitude-bands` `N` | how many latitude bands grid space is streamed through (config [memory].latitude_bands, default 0 = the sizer chooses): 1 is the resident run, and above one every grid-space operator of the step runs a band at a time while spectral space stays whole. The Legendre contraction keeps K = N = nlat at every band count, so the band count changes no arithmetic and enters no identity: a banded run shares a config hash, a checkpoint lineage and a receipt with the resident run and reproduces its checkpoints byte for byte. It buys capacity, not speed: a truncation the card cannot hold resident runs, and one that fits gains nothing. NOTHING HAS TO BE SET: with no memory flag and no [memory] table the sizer reads the card first and chooses this and the host tier together, and the receipt's 'sizer' block says what it chose and why |  |
| `--host-spill` `{auto,on,off}` | whether the persistent grid state -- the ten grid tracers, the surface reservoirs and the native physics namespace -- lives in pinned host memory instead of on the card (config [memory].host_spill, default 'auto'). It reaches the card only as the copy its consumer builds anyway, so what stops existing is the original standing beside that copy for the life of the run. 'auto' parks the minimum the predicted peak needs, coldest slice first; 'on' parks all three; 'off' keeps every slice on the card. Memory only, same bits: a spilled run reproduces the resident run's checkpoints byte for byte and shares its config hash. WHAT IT BUYS, MEASURED 2026-09-06 at the ten-step probe of record with nothing set: T383 L40 (34.7 km) starts, fits and reports on a 16 GB RTX 5070 Ti, which it does not do resident at any radiation chunk, and T533 L40 (25.0 km) on a 32 GB RTX 5090, which ran out of memory at step 1 before this work. T533 on a 16 GB card, and T799 on either, are refused at the door by name |  |
| `--cards` `P` | how many GPUs share the band schedule (config [memory].cards, default 1). Grid space is partitioned by latitude band and spectral space is replicated; in the default 'gather' exchange the waist rows cross the wire and the Legendre contraction still runs at K = N = nlat on every card, so two cards return the single-card answer bit for bit. Every rank needs --card-rank and the same --card-addresses list. A link slower than the 2.0 GB/s the two-card speed figures assume does not fail the run: its receipt carries the measured rate and a named warning, and no two-card speedup is claimed |  |
| `--card-exchange` `{gather,partial}` | 'gather' (default) ships the Fourier waist's latitude rows and keeps the contraction whole, which is bit-identical to one card and enters no identity; 'partial' ships partial Legendre sums and adds them in rank order, which is a third of the bytes and a CHANGE OF ARITHMETIC that carries its own pin and joins the config hash |  |
| `--card-axis` `{band,order}` | which decomposition a run above one card uses (config [memory].card_axis, default 'band'). 'band' partitions grid space by latitude and gathers waist rows -- the SPEED axis, and the one a model run uses. 'order' partitions the Legendre orders and gathers coefficient columns, holding one card's fraction of the table -- the CAPACITY axis past the whole-table wall, proven bit-identical at the transform and refused for a model run until a truncation that needs it has a card that fits it |  |
| `--card-agreement` `{refuse,record}` | what a gather run above one card does when its cards return different bits for a contraction the step presents (config [memory].card_agreement, default 'refuse'). 'refuse' stops the run by name at that contraction, before the waist it feeds is assembled from both cards' rows. 'record' carries on, lists every disagreeing shape in the receipt and FAILS the run's two_card_contractions_agree gate row: a timing device for a pair of unlike cards whose bits do not agree, and never a run of record |  |
| `--card-rank` `R` | this process's rank, 0-based, inside --cards. On a CUDA backend the rank runs on its own card: its local rank among the ranks whose --card-addresses name the same host picks the card (CUDA_VISIBLE_DEVICES is narrowed to it; a single entry already set is kept, a list is indexed), and two ranks on one card are refused by device UUID |  |
| `--card-addresses` `H:P,H:P` | the rendezvous host:port of every rank IN RANK ORDER, comma separated. Use the address of the fast interconnect between the cards, not the management network |  |
| `--card-transport` `{auto,tcp,nccl}` | 'auto' (default) carries the device exchanges on NCCL when every rank runs on a CUDA device and can open it (in one box: NVLink or PCIe peer traffic, no host staging), and on the TCP mesh otherwise; it never refuses. When NCCL fails while it is brought up (the communicator or its first collective) on any rank, every rank drops it together and the TCP mesh carries the run; across hosts NCCL is given the interface that routes to the card addresses unless NCCL_SOCKET_IFNAME is set, and the receipt says which transport ran and why. The TCP mesh is always the rendezvous and the host channel. Both move bytes only, so the answer is the same on either; 'nccl' refuses by name where it cannot be built, 'tcp' never tries NCCL |  |
| `--card-weights` `W,W` | one relative card speed per rank, in rank order, overriding the per-band cost profile measured at run start. The assignment is outside the arithmetic (gate BIT-6), so this changes who computes a row and not what the row is |  |
| `--card-halo-rows` `N` | latitude rows exchanged across a card boundary for the meridional sweep's deep halo (default 16). It must cover 2n for the step's sub-step count n; a step that needs more is refused by name rather than swept from stale neighbour rows |  |
| `--spectral-chunk` `SPECTRAL_CHUNK` | widest field stack one transform call carries (config [memory].spectral_chunk, default 6): a smaller chunk bounds the complex Fourier temporaries a wide stack materializes and costs one more pass of the per-order loop; it is the Legendre GEMM's M dimension and moves bits at a narrow vertical ladder, so it carries its own config identity |  |
| `--synthesis-memo` `{on,off}` | serve repeated syntheses of one state within a step from a memo (default on); off recomputes every synthesis, which is the memory-tightest form and the same bits: a ten-step T255 native A/B is byte-identical across all 126 checkpoint arrays, so the two share one config hash and one lineage |  |
| `--legendre-band` `LEGENDRE_BAND` | orders per packed Legendre band (config [memory].legendre_band, default 32): the strided-batched GEMM's batch count on cupy, and ARITHMETIC there - a band other than 32 changes the analysis of a single plane by about 4e-06 at T255 float32 and takes a ten-step run to a different state, so it carries its own config and transform identity and a checkpoint written under it will not restart under another |  |
| `--streaming` `{on,off}` | hold no Legendre table and regenerate the basis one band of orders at a time (default off): the entry point for a truncation whose tables do not fit, at 37.7x a resident synthesis and 15,144x a resident analysis (MEASURED T383) |  |
| `--retain-legendre-bands` `{on,off}` | EXPERIMENTAL (config [memory].retain_legendre_bands, default off): hold every Legendre band's dense expansion on the card instead of rebuilding it per contraction; the same bits, about one dense table more per resident table, priced by the sizer and kept only when the card's free memory covers the run's predicted peak (cupy, one card, resident tables) |  |
| `--device-allocator` `{default,slab,async}` | which allocator the run spends its device bytes through (config [memory].device_allocator, default 'default'): 'default' is the CuPy pool the process already carries, which held the least over what the run had live and cost the least wall on both shapes measured on an RTX 5070 Ti 2026-09-06, and which the run holds to the pool figure of the plan the door priced, raising that limit when an allocation does not fit under it (a CUPY_GPU_MEMORY_LIMIT set in the environment stands instead, and the run then sets none of its own); 'slab' takes one contiguous arena before the first model byte and extends it, cutting it with an exact-fit coalescing free list, so what the card holds is the arena and no pool's binned free blocks; 'async' installs the driver's cudaMallocAsync pool. Memory only, same bits: a ten-step checkpoint gate is byte-identical under each (T85, 3 checkpoints, 45 arrays) |  |
| `--obs` `PATH_OR_URL` | observation CSV stream (URL or local path, gzip ok); repeatable |  |
| `--length-scale-km` `LENGTH_SCALE_KM` | horizontal influence radius of one report (default 300) |  |
| `--max-age-minutes` `MAX_AGE_MINUTES` | discard reports older than this before the analysis time (default 90) |  |
| `--elevation-limit-m` `ELEVATION_LIMIT_M` | discard a surface report whose station elevation differs from the model's by more than this (default 500) |  |
| `--wind-balance` `{rotational,unconstrained}` | how the wind increment enters the state: rotational (default) applies its streamfunction part only; unconstrained also applies the divergence the scalar spreading produced, which is gravity-wave energy, kept for measuring against the default |  |
| `--moisture-update` `{on,off}` | analyse dewpoint reports into specific humidity (default off): the dewpoint innovation spread with its own vertical localization, the vapor re-derived at every level, capped at saturation and floored at zero; selectable because on the graded 24 h cycle it won the 2 m dewpoint (18 h bias -2.76 to -0.97 K) and lost sea-level pressure (2.70 to 4.19 hPa rmse) beyond the admission rule; off leaves water untouched as the v1 door did |  |
| `--humidity-decay-height-m` `HUMIDITY_DECAY_HEIGHT_M` | e-folding height above the surface of a surface dewpoint report's moisture increment (default 1500) |  |
| `--outdir` `OUTDIR` | where the hourly checkpoints, each cycle's analysis checkpoint (arwen_global_analysis_step*.npz) and report (assimilation-report-step*.json), and the receipt are written |  |
| `--cycles` `CYCLES` | how many analyses to form, one every --interval-s of model time from the run's start; refused when they do not fit before the end of the run |  |
| `--interval-s` `INTERVAL_S` | model time between analyses in seconds (default 3600); must be a whole number of steps | `3600.0` |
| `--start-utc` `START_UTC` | ISO-8601 instant model time zero stands for, so each analysis time is this plus its model time; default is the run's forecast clock (the analysis valid time, else the config's physics start_time_utc), a value that disagrees with that clock is refused, and an undated run without one is refused |  |
| `--until-s` `UNTIL_S` | stop the integration at this model time in seconds from the run's start instead of the config's duration_s (equal to the last analysis time for a cycle without a forecast leg) |  |
| `--restart` `RESTART` | continue from this checkpoint instead of the cold state (an interrupted cycle resumes from its last analysis or hourly checkpoint); the config hash it carries has to be this config's |  |
| `--keep-backgrounds` | also write each analysis hour's background checkpoint; by default only the analysis is written there, the background's identity riding in the report and the chain |  |
| `--partial-analyses` `{on,off}` | when some variables fail the gate of record (default on): withdraw their reports and analyse the hour again with the rest, which have to pass on their own, carrying only the failed variables as the background; off carries the whole background whenever any variable fails, as the per-segment chain did | `on` |
| `--overwrite` | replace this cycle's own files in --outdir; without it an existing output is refused rather than half-rewritten |  |

## `gpuwm-global da`

### `gpuwm-global da init`

| option | what it does | default |
|---|---|---|
| `config` (positional) | ArWen Global experiment TOML, or a shipped experiment's bare name |  |
| `--outdir` `OUTDIR` | where the deterministic checkpoint, the ensemble manifest and the DA receipt are written |  |
| `--from-checkpoint` `FROM_CHECKPOINT` | the analysis checkpoint the ensemble is built from; default is the config's cold start written as step 0 into --outdir |  |
| `--members` `MEMBERS` | ensemble members (default 1: the deterministic filter carries one; more need --filter letkf) | `1` |
| `--analysis-time` `ANALYSIS_TIME` | ISO-8601 instant the analysis stands for, recorded in the manifest |  |
| `--filter` `{successive-correction,letkf}` | the analysis filter (default letkf on fresh since 2026-09-06, successive-correction on init and cycle: the deterministic v1 door); letkf is the dual-resolution ensemble filter (N members at their own truncation resident in one process; the control analysed from its own innovations through the ensemble covariance, the members recentred on it) |  |
| `--ensemble-truncation` `ENSEMBLE_TRUNCATION` | the ensemble members' spectral truncation for --filter letkf (default 127; at or below the deterministic truncation) |  |
| `--control-increment` `{control,ensemble-mean}` | letkf: how the control is updated (default control: its own innovations through the ensemble covariance; ensemble-mean is the comparison experiment, the ensemble-mean increment embedded) | `control` |
| `--recentre-fraction` `RECENTRE_FRACTION` | letkf: how far the ensemble mean moves to the control analysis restricted to the ensemble truncation (default 1.0, full; a fraction is partial recentring) | `1.0` |
| `--recentre-mode` `{increment,state}` | letkf: how the members follow the control analysis (default increment: the ensemble-mean increment is replaced by the control's, anchor included, at the ensemble truncation, so the members keep their own terrain-consistent background; state: the control analysis truncated to the ensemble truncation replaces the ensemble mean, which carries a finer orography's surface pressure onto the coarser grid) | `increment` |
| `--taper-full-degree` `TAPER_FULL_DEGREE` | letkf: the total degree up to which the control increment keeps full weight (default 0.6 of the ensemble truncation) |  |
| `--taper-zero-degree` `TAPER_ZERO_DEGREE` | letkf: the total degree at and above which the control increment is zero (default the ensemble truncation) |  |
| `--additive-inflation` `FRACTION` | letkf: additive inflation as a fraction of the initial perturbation amplitude re-drawn after every analysis (default off: RTPS is the one inflation mechanism) |  |
| `--filter-option` `NAME=VALUE` | letkf: one FilterOptions field set by name (repeatable), for example amv_height_assignment_sigma_pa=10000 or refractivity_vertical_cutoff_lnp=1.5; an unknown name is refused with the field list; the effective options ride in every analysis report and the ensemble manifest |  |
| `--hybrid-beta` `BETA` | letkf: the ensemble weight of the hybrid covariance beta B_ens + (1 - beta) B_static the control's gain is built from, in (0, 1] (default 0.75 on fresh, the completed system's, and 1 on init and cycle; 1 is the ensemble alone); below one the static covariance table is sampled into the localised solve |  |
| `--static-covariance` `TABLE` | letkf: the static covariance table for --hybrid-beta below one: 'packaged' (default, the lagged-forecast estimate shipped with the package), a path written by `gpuwm-global da static-covariance`, or 'none' (beta 1 only) | `packaged` |
| `--static-samples` `K` | letkf: draws from the static covariance per analysis for the augmented solve (default the package's 64) |  |
| `--letkf-solve-path` `{auto,device,host}` | letkf: where the localised solve runs (default auto: the members' own namespace, the card when the model is on one; host is the numpy reference the device path is compared against, the same code in the other array module); the receipt names the path taken and its wall |  |
| `--operator-precision` `{state,float64}` | letkf: how the point operators contract a device-resident state (default state: a float32 state's coefficients through float32 GEMMs over 256-term blocks summed in float64, the state's own precision; float64 forces the float64 contraction, the host path's arithmetic to rounding) |  |
| `--overwrite` | replace an existing manifest and cold-start checkpoint in --outdir |  |

### `gpuwm-global da cycle`

| option | what it does | default |
|---|---|---|
| `config` (positional) | ArWen Global experiment TOML; its duration_s is the end of the whole run, cycle and forecast |  |
| `--obs` `PATH_OR_URL` | observation table (URL or local path, gzip ok) in the obs-table vocabulary, decoded once for every cycle; repeatable |  |
| `--stream` `NAME[:key=value;...]` | observation stream fetched for every analysis window and recorded (URL or path, bytes, SHA-256, latency behind real time): iem-asos[:networks=IA_ASOS,IL_ASOS;bbox=W,S,E,N], local-tables:paths=A.csv,B.csv, atms[:satellites=noaa-20,noaa-21;cache=DIR] and goes-abi[:satellites=G19;bands=13,8;cache=DIR] (the radiance streams, letkf only); repeatable; the table is arwen_global.da_streams.STREAM_TABLE; fresh with no --stream and no --obs runs the shipped roster (da_door.DEFAULT_FRESH_STREAMS), and naming any stream replaces it |  |
| `--length-scale-km` `LENGTH_SCALE_KM` | horizontal influence radius of one report (default 300) |  |
| `--max-age-minutes` `MAX_AGE_MINUTES` | discard reports older than this before the analysis time (default 90) |  |
| `--elevation-limit-m` `ELEVATION_LIMIT_M` | discard a surface report whose station elevation differs from the model's by more than this (default 500) |  |
| `--wind-balance` `{rotational,unconstrained}` | how the wind increment enters the state: rotational (default) applies its streamfunction part only; unconstrained also applies the divergence the scalar spreading produced, which is gravity-wave energy, kept for measuring against the default |  |
| `--moisture-update` `{on,off}` | analyse dewpoint reports into specific humidity (default off): the dewpoint innovation spread with its own vertical localization, the vapor re-derived at every level, capped at saturation and floored at zero; selectable because on the graded 24 h cycle it won the 2 m dewpoint (18 h bias -2.76 to -0.97 K) and lost sea-level pressure (2.70 to 4.19 hPa rmse) beyond the admission rule; off leaves water untouched as the v1 door did |  |
| `--humidity-decay-height-m` `HUMIDITY_DECAY_HEIGHT_M` | e-folding height above the surface of a surface dewpoint report's moisture increment (default 1500) |  |
| `--outdir` `OUTDIR` | where the hourly checkpoints, each cycle's analysis checkpoint and report, the fetch manifests (fetch/), the ensemble manifest, the run receipt and the DA receipt are written |  |
| `--cycles` `CYCLES` | how many analyses to form, one every --interval-s of model time from the run's start |  |
| `--interval-s` `INTERVAL_S` | model time between analyses in seconds (default 3600) | `3600.0` |
| `--start-utc` `START_UTC` | ISO-8601 instant model time zero stands for; default the run's forecast clock (the analysis valid time, else the config's physics start_time_utc), refused when it disagrees with that clock or when the run has neither |  |
| `--until-s` `UNTIL_S` | stop the integration at this model time (default the config's duration_s; equal to the last analysis time for a cycle without a forecast leg) |  |
| `--restart` `RESTART` | continue from this checkpoint instead of the cold state |  |
| `--ensemble` `ENSEMBLE` | the ensemble manifest (da-ensemble.json) to cycle from; its deterministic checkpoint is the restart unless --restart names one |  |
| `--filter` `{successive-correction,letkf}` | the analysis filter (default letkf on fresh since 2026-09-06, successive-correction on init and cycle: the deterministic v1 door); letkf is the dual-resolution ensemble filter (N members at their own truncation resident in one process; the control analysed from its own innovations through the ensemble covariance, the members recentred on it) |  |
| `--ensemble-truncation` `ENSEMBLE_TRUNCATION` | the ensemble members' spectral truncation for --filter letkf (default 127; at or below the deterministic truncation) |  |
| `--control-increment` `{control,ensemble-mean}` | letkf: how the control is updated (default control: its own innovations through the ensemble covariance; ensemble-mean is the comparison experiment, the ensemble-mean increment embedded) | `control` |
| `--recentre-fraction` `RECENTRE_FRACTION` | letkf: how far the ensemble mean moves to the control analysis restricted to the ensemble truncation (default 1.0, full; a fraction is partial recentring) | `1.0` |
| `--recentre-mode` `{increment,state}` | letkf: how the members follow the control analysis (default increment: the ensemble-mean increment is replaced by the control's, anchor included, at the ensemble truncation, so the members keep their own terrain-consistent background; state: the control analysis truncated to the ensemble truncation replaces the ensemble mean, which carries a finer orography's surface pressure onto the coarser grid) | `increment` |
| `--taper-full-degree` `TAPER_FULL_DEGREE` | letkf: the total degree up to which the control increment keeps full weight (default 0.6 of the ensemble truncation) |  |
| `--taper-zero-degree` `TAPER_ZERO_DEGREE` | letkf: the total degree at and above which the control increment is zero (default the ensemble truncation) |  |
| `--additive-inflation` `FRACTION` | letkf: additive inflation as a fraction of the initial perturbation amplitude re-drawn after every analysis (default off: RTPS is the one inflation mechanism) |  |
| `--filter-option` `NAME=VALUE` | letkf: one FilterOptions field set by name (repeatable), for example amv_height_assignment_sigma_pa=10000 or refractivity_vertical_cutoff_lnp=1.5; an unknown name is refused with the field list; the effective options ride in every analysis report and the ensemble manifest |  |
| `--hybrid-beta` `BETA` | letkf: the ensemble weight of the hybrid covariance beta B_ens + (1 - beta) B_static the control's gain is built from, in (0, 1] (default 0.75 on fresh, the completed system's, and 1 on init and cycle; 1 is the ensemble alone); below one the static covariance table is sampled into the localised solve |  |
| `--static-covariance` `TABLE` | letkf: the static covariance table for --hybrid-beta below one: 'packaged' (default, the lagged-forecast estimate shipped with the package), a path written by `gpuwm-global da static-covariance`, or 'none' (beta 1 only) | `packaged` |
| `--static-samples` `K` | letkf: draws from the static covariance per analysis for the augmented solve (default the package's 64) |  |
| `--letkf-solve-path` `{auto,device,host}` | letkf: where the localised solve runs (default auto: the members' own namespace, the card when the model is on one; host is the numpy reference the device path is compared against, the same code in the other array module); the receipt names the path taken and its wall |  |
| `--operator-precision` `{state,float64}` | letkf: how the point operators contract a device-resident state (default state: a float32 state's coefficients through float32 GEMMs over 256-term blocks summed in float64, the state's own precision; float64 forces the float64 contraction, the host path's arithmetic to rounding) |  |
| `--observation-bin-s` `OBSERVATION_BIN_S` | compare every report with the state at the bin instant nearest its valid time, bins this many seconds wide (a whole multiple of the model step, dividing the interval); default: at the analysis instant on cycle, and on fresh under letkf 600 s or the smallest multiple of the step above it that divides the interval |  |
| `--increment-application` `{direct,iau}` | iau (default): the window re-integrated from its start with the increment added in equal parts at every step (the members take theirs over the next window); direct: the increment inserted at the analysis instant | `iau` |
| `--anchor` `PATH[:key=value;...]` | the external analysis as a weak low-pass constraint on the control: a checkpoint of this config or a GRIB analysis, with valid_utc=..., weight=0.1, full_degree=30, zero_degree=40, max_age_s=10800, fields=theta,log_surface_pressure,... |  |
| `--keep-backgrounds` | also write each analysis hour's background checkpoint |  |
| `--partial-analyses` `{on,off}` | when some variables fail the gate of record (default on): withdraw them and analyse the hour again with the rest | `on` |
| `--overwrite` | replace this cycle's own files in --outdir |  |

### `gpuwm-global da analyze`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the experiment TOML the checkpoint was run under, or a shipped experiment's bare name |  |
| `checkpoint` (positional) | background state to analyse |  |
| `--obs` `PATH_OR_URL` | observation CSV stream (URL or local path, gzip ok); repeatable |  |
| `--length-scale-km` `LENGTH_SCALE_KM` | horizontal influence radius of one report (default 300) |  |
| `--max-age-minutes` `MAX_AGE_MINUTES` | discard reports older than this before the analysis time (default 90) |  |
| `--elevation-limit-m` `ELEVATION_LIMIT_M` | discard a surface report whose station elevation differs from the model's by more than this (default 500) |  |
| `--wind-balance` `{rotational,unconstrained}` | how the wind increment enters the state: rotational (default) applies its streamfunction part only; unconstrained also applies the divergence the scalar spreading produced, which is gravity-wave energy, kept for measuring against the default |  |
| `--moisture-update` `{on,off}` | analyse dewpoint reports into specific humidity (default off): the dewpoint innovation spread with its own vertical localization, the vapor re-derived at every level, capped at saturation and floored at zero; selectable because on the graded 24 h cycle it won the 2 m dewpoint (18 h bias -2.76 to -0.97 K) and lost sea-level pressure (2.70 to 4.19 hPa rmse) beyond the admission rule; off leaves water untouched as the v1 door did |  |
| `--humidity-decay-height-m` `HUMIDITY_DECAY_HEIGHT_M` | e-folding height above the surface of a surface dewpoint report's moisture increment (default 1500) |  |
| `--out` `OUT` | directory for the analysis checkpoint, the report (with its scorecard) and the DA receipt |  |
| `--analysis-time` `ANALYSIS_TIME` | ISO-8601 analysis instant; default is the newest decoded report |  |
| `--filter` `{successive-correction,letkf}` | the analysis filter (default letkf on fresh since 2026-09-06, successive-correction on init and cycle: the deterministic v1 door); letkf is the dual-resolution ensemble filter (N members at their own truncation resident in one process; the control analysed from its own innovations through the ensemble covariance, the members recentred on it) |  |
| `--control-increment` `{control,ensemble-mean}` | letkf: how the control is updated (default control: its own innovations through the ensemble covariance; ensemble-mean is the comparison experiment, the ensemble-mean increment embedded) | `control` |
| `--recentre-fraction` `RECENTRE_FRACTION` | letkf: how far the ensemble mean moves to the control analysis restricted to the ensemble truncation (default 1.0, full; a fraction is partial recentring) | `1.0` |
| `--recentre-mode` `{increment,state}` | letkf: how the members follow the control analysis (default increment: the ensemble-mean increment is replaced by the control's, anchor included, at the ensemble truncation, so the members keep their own terrain-consistent background; state: the control analysis truncated to the ensemble truncation replaces the ensemble mean, which carries a finer orography's surface pressure onto the coarser grid) | `increment` |
| `--taper-full-degree` `TAPER_FULL_DEGREE` | letkf: the total degree up to which the control increment keeps full weight (default 0.6 of the ensemble truncation) |  |
| `--taper-zero-degree` `TAPER_ZERO_DEGREE` | letkf: the total degree at and above which the control increment is zero (default the ensemble truncation) |  |
| `--additive-inflation` `FRACTION` | letkf: additive inflation as a fraction of the initial perturbation amplitude re-drawn after every analysis (default off: RTPS is the one inflation mechanism) |  |
| `--filter-option` `NAME=VALUE` | letkf: one FilterOptions field set by name (repeatable), for example amv_height_assignment_sigma_pa=10000 or refractivity_vertical_cutoff_lnp=1.5; an unknown name is refused with the field list; the effective options ride in every analysis report and the ensemble manifest |  |
| `--hybrid-beta` `BETA` | letkf: the ensemble weight of the hybrid covariance beta B_ens + (1 - beta) B_static the control's gain is built from, in (0, 1] (default 0.75 on fresh, the completed system's, and 1 on init and cycle; 1 is the ensemble alone); below one the static covariance table is sampled into the localised solve |  |
| `--static-covariance` `TABLE` | letkf: the static covariance table for --hybrid-beta below one: 'packaged' (default, the lagged-forecast estimate shipped with the package), a path written by `gpuwm-global da static-covariance`, or 'none' (beta 1 only) | `packaged` |
| `--static-samples` `K` | letkf: draws from the static covariance per analysis for the augmented solve (default the package's 64) |  |
| `--letkf-solve-path` `{auto,device,host}` | letkf: where the localised solve runs (default auto: the members' own namespace, the card when the model is on one; host is the numpy reference the device path is compared against, the same code in the other array module); the receipt names the path taken and its wall |  |
| `--operator-precision` `{state,float64}` | letkf: how the point operators contract a device-resident state (default state: a float32 state's coefficients through float32 GEMMs over 256-term blocks summed in float64, the state's own precision; float64 forces the float64 contraction, the host path's arithmetic to rounding) |  |
| `--overwrite` | replace an existing analysis checkpoint and report |  |

### `gpuwm-global da fresh`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the BASE experiment TOML; fresh derives the run config from it (fresh-config.toml in --outdir: the fetched analysis as the initial state, duration = cycle span + --forecast-hours) |  |
| `--obs` `PATH_OR_URL` | observation table (URL or local path, gzip ok) in the obs-table vocabulary, decoded once for every cycle; repeatable |  |
| `--stream` `NAME[:key=value;...]` | observation stream fetched for every analysis window and recorded (URL or path, bytes, SHA-256, latency behind real time): iem-asos[:networks=IA_ASOS,IL_ASOS;bbox=W,S,E,N], local-tables:paths=A.csv,B.csv, atms[:satellites=noaa-20,noaa-21;cache=DIR] and goes-abi[:satellites=G19;bands=13,8;cache=DIR] (the radiance streams, letkf only); repeatable; the table is arwen_global.da_streams.STREAM_TABLE; fresh with no --stream and no --obs runs the shipped roster (da_door.DEFAULT_FRESH_STREAMS), and naming any stream replaces it |  |
| `--length-scale-km` `LENGTH_SCALE_KM` | horizontal influence radius of one report (default 300) |  |
| `--max-age-minutes` `MAX_AGE_MINUTES` | discard reports older than this before the analysis time (default 90) |  |
| `--elevation-limit-m` `ELEVATION_LIMIT_M` | discard a surface report whose station elevation differs from the model's by more than this (default 500) |  |
| `--wind-balance` `{rotational,unconstrained}` | how the wind increment enters the state: rotational (default) applies its streamfunction part only; unconstrained also applies the divergence the scalar spreading produced, which is gravity-wave energy, kept for measuring against the default |  |
| `--moisture-update` `{on,off}` | analyse dewpoint reports into specific humidity (default off): the dewpoint innovation spread with its own vertical localization, the vapor re-derived at every level, capped at saturation and floored at zero; selectable because on the graded 24 h cycle it won the 2 m dewpoint (18 h bias -2.76 to -0.97 K) and lost sea-level pressure (2.70 to 4.19 hPa rmse) beyond the admission rule; off leaves water untouched as the v1 door did |  |
| `--humidity-decay-height-m` `HUMIDITY_DECAY_HEIGHT_M` | e-folding height above the surface of a surface dewpoint report's moisture increment (default 1500) |  |
| `--outdir` `OUTDIR` | where the analysis fetch (analysis/), the stream fetches (fetch/), the cycle and the receipts are written |  |
| `--analysis-grib` `ANALYSIS_GRIB` | an analysis GRIB already on disk (with --analysis-cycle) instead of fetching the newest GDAS cycle |  |
| `--analysis-cycle` `ANALYSIS_CYCLE` | ISO-8601 instant of the analysis cycle to fetch or of --analysis-grib; default the newest published GDAS cycle |  |
| `--start-utc` `START_UTC` | for an analytic base config (a smoke or OSSE case, nothing fetched): the instant model time zero stands for |  |
| `--until-utc` `UNTIL_UTC` | the newest observation hour to cycle to (ISO-8601); default the current hour minus --observation-latency-s, floored to the hour |  |
| `--observation-latency-s` `OBSERVATION_LATENCY_S` | how far behind real time the observation streams are complete (default 3600) | `3600.0` |
| `--forecast-hours` `FORECAST_HOURS` | the forecast length the derived config allows after the last analysis (default 24) | `24.0` |
| `--interval-s` `INTERVAL_S` | model time between analyses in seconds (default 3600) | `3600.0` |
| `--members` `MEMBERS` | ensemble members when fresh has to init (default 32 under letkf, 1 under successive-correction) |  |
| `--filter` `{successive-correction,letkf}` | the analysis filter (default letkf on fresh since 2026-09-06, successive-correction on init and cycle: the deterministic v1 door); letkf is the dual-resolution ensemble filter (N members at their own truncation resident in one process; the control analysed from its own innovations through the ensemble covariance, the members recentred on it) |  |
| `--ensemble-truncation` `ENSEMBLE_TRUNCATION` | the ensemble members' spectral truncation for --filter letkf (default 127; at or below the deterministic truncation) |  |
| `--control-increment` `{control,ensemble-mean}` | letkf: how the control is updated (default control: its own innovations through the ensemble covariance; ensemble-mean is the comparison experiment, the ensemble-mean increment embedded) | `control` |
| `--recentre-fraction` `RECENTRE_FRACTION` | letkf: how far the ensemble mean moves to the control analysis restricted to the ensemble truncation (default 1.0, full; a fraction is partial recentring) | `1.0` |
| `--recentre-mode` `{increment,state}` | letkf: how the members follow the control analysis (default increment: the ensemble-mean increment is replaced by the control's, anchor included, at the ensemble truncation, so the members keep their own terrain-consistent background; state: the control analysis truncated to the ensemble truncation replaces the ensemble mean, which carries a finer orography's surface pressure onto the coarser grid) | `increment` |
| `--taper-full-degree` `TAPER_FULL_DEGREE` | letkf: the total degree up to which the control increment keeps full weight (default 0.6 of the ensemble truncation) |  |
| `--taper-zero-degree` `TAPER_ZERO_DEGREE` | letkf: the total degree at and above which the control increment is zero (default the ensemble truncation) |  |
| `--additive-inflation` `FRACTION` | letkf: additive inflation as a fraction of the initial perturbation amplitude re-drawn after every analysis (default off: RTPS is the one inflation mechanism) |  |
| `--filter-option` `NAME=VALUE` | letkf: one FilterOptions field set by name (repeatable), for example amv_height_assignment_sigma_pa=10000 or refractivity_vertical_cutoff_lnp=1.5; an unknown name is refused with the field list; the effective options ride in every analysis report and the ensemble manifest |  |
| `--hybrid-beta` `BETA` | letkf: the ensemble weight of the hybrid covariance beta B_ens + (1 - beta) B_static the control's gain is built from, in (0, 1] (default 0.75 on fresh, the completed system's, and 1 on init and cycle; 1 is the ensemble alone); below one the static covariance table is sampled into the localised solve |  |
| `--static-covariance` `TABLE` | letkf: the static covariance table for --hybrid-beta below one: 'packaged' (default, the lagged-forecast estimate shipped with the package), a path written by `gpuwm-global da static-covariance`, or 'none' (beta 1 only) | `packaged` |
| `--static-samples` `K` | letkf: draws from the static covariance per analysis for the augmented solve (default the package's 64) |  |
| `--letkf-solve-path` `{auto,device,host}` | letkf: where the localised solve runs (default auto: the members' own namespace, the card when the model is on one; host is the numpy reference the device path is compared against, the same code in the other array module); the receipt names the path taken and its wall |  |
| `--operator-precision` `{state,float64}` | letkf: how the point operators contract a device-resident state (default state: a float32 state's coefficients through float32 GEMMs over 256-term blocks summed in float64, the state's own precision; float64 forces the float64 contraction, the host path's arithmetic to rounding) |  |
| `--observation-bin-s` `OBSERVATION_BIN_S` | compare every report with the state at the bin instant nearest its valid time, bins this many seconds wide (a whole multiple of the model step, dividing the interval); default: at the analysis instant on cycle, and on fresh under letkf 600 s or the smallest multiple of the step above it that divides the interval |  |
| `--increment-application` `{direct,iau}` | iau (default): the window re-integrated from its start with the increment added in equal parts at every step (the members take theirs over the next window); direct: the increment inserted at the analysis instant | `iau` |
| `--anchor` `PATH[:key=value;...]` | the external analysis as a weak low-pass constraint on the control: a checkpoint of this config or a GRIB analysis, with valid_utc=..., weight=0.1, full_degree=30, zero_degree=40, max_age_s=10800, fields=theta,log_surface_pressure,... |  |
| `--cutoff-utc` `CUTOFF_UTC` | the information cutoff (ISO-8601): the analysis handed back is the latest constructible from information available by then (default now); the newest observation hour is the cutoff minus --observation-latency-s, floored |  |
| `--fetch-engine` `{auto,rust,python}` | the fetch engine for the GDAS analysis (default auto: rw_fetch when built) | `auto` |
| `--overwrite` | replace the derived config, the ensemble and the cycle in --outdir |  |
| `--keep-backgrounds` | also write each analysis hour's background checkpoint (the free forecast to the instant, beside the analysis handed back), so the increment can be read from the two files; what is analysed does not change |  |

### `gpuwm-global da forecast`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the experiment TOML the analysis was formed under (fresh writes fresh-config.toml) |  |
| `--analysis` `ANALYSIS` | the analysis checkpoint to start from (the DA receipt's analysis_checkpoint) |  |
| `--outdir` `OUTDIR` | where the forecast checkpoints and receipts are written |  |
| `--until-s` `UNTIL_S` | stop the forecast at this model time from the run's start (default the config's duration_s) |  |
| `--overwrite` | replace this run's own files in --outdir |  |

### `gpuwm-global da static-covariance`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the experiment TOML the forecasts ran under, or a shipped experiment's bare name (the transform and the level ladder the table is estimated on) |  |
| `--pair` `LATER,EARLIER` | one lagged pair: the checkpoint of the longer forecast and the checkpoint of the shorter one valid at the same instant (f024,f012); repeatable, at least two pairs |  |
| `--out` `OUT` | where the table (static-covariance.npz), its receipt and its charts are written |  |
| `--version` `VERSION` | the table's version label carried in the receipt (default the sample's date range) |  |
| `--ridge` `RIDGE` | the relative ridge of the balance regressions (default 1e-3) | `0.001` |
| `--no-charts` | skip the variance-spectrum and correlation charts |  |
| `--backend` `{numpy,cupy}` | the array backend the transform runs on (default the config's; numpy estimates on a host without a card) |  |
| `--precision` `{float32,float64}` | the transform precision of the estimation (default float64, whatever the run's precision) | `float64` |
| `--overwrite` | replace an existing table in --out |  |

### `gpuwm-global da localisation`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the experiment TOML the ensemble was built under, or a shipped experiment's bare name (its vertical coordinate) |  |
| `--ensemble` `ENSEMBLE` | the ensemble store (the directory holding the member checkpoints and their manifest, or the manifest itself) |  |
| `--out` `OUT` | where the derivation receipt is written (JSON) |  |
| `--step` `STEP` | read the members at this step instead of the manifest's |  |

## `gpuwm-global inspect`

| option | what it does | default |
|---|---|---|
| `checkpoint` (positional) | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global check-receipt`

| option | what it does | default |
|---|---|---|
| `receipt` (positional) | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global export-parent`

| option | what it does | default |
|---|---|---|
| `config` (positional) | _(the parser declares no help text for this option)_ |  |
| `checkpoint` (positional) | _(the parser declares no help text for this option)_ |  |
| `output` (positional) | _(the parser declares no help text for this option)_ |  |
| `--nlat` `NLAT` | _(the parser declares no help text for this option)_ |  |
| `--nlon` `NLON` | _(the parser declares no help text for this option)_ |  |
| `--overwrite` | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global inspect-export`

| option | what it does | default |
|---|---|---|
| `input` (positional) | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global export`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the experiment TOML the checkpoints were run under, or a shipped experiment's bare name |  |
| `checkpoints` (positional) | checkpoints to export, one tape each, in time order |  |
| `--outdir` `OUTDIR` | where the tapes are written |  |
| `--nlat` `NLAT` | latitude points of the regular output grid (default: the model's own spacing, never coarser than half a degree: 360 at T127, 576 at T383, 1536 at T1023; --nlon follows at twice it) |  |
| `--nlon` `NLON` | longitude points of the regular output grid (default: the model's own, never below 720; --nlat follows at half it) |  |
| `--start-date` `START_DATE` | analysis valid time as YYYY-MM-DD_HH:MM:SS. Optional: a run that starts from an analysis (or states start_time_utc) stamps its tapes from its own forecast clock, and a value that disagrees with that clock is refused; required only for an idealized run with no date |  |
| `--overwrite` | replace tapes that already exist |  |
| `--bbox` `('LAT_MIN', 'LAT_MAX', 'LON_MIN', 'LON_MAX')` | crop the tape to a lat/lon window (degrees, lon in -180..180) |  |

## `gpuwm-global export-mapped-parent`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the experiment TOML the checkpoints were run under (the copy the run left beside them), or a shipped experiment's bare name |  |
| `checkpoints` (positional) | checkpoints to export, one frame each, in time order; a lateral boundary series needs them uniformly spaced |  |
| `--outdir` `OUTDIR` | where the frames, the three documents and the receipt are written |  |
| `--nlat` `NLAT` | latitude points of the regular grid the window is cut from (default 360); give the run's own Gaussian row count (576 at T383) so the frames are not coarser than the model | `360` |
| `--nlon` `NLON` | longitude points of the regular grid the window is cut from (default 720); give the run's own Gaussian column count (1152 at T383) | `720` |
| `--bbox` `('LAT_MIN', 'LAT_MAX', 'LON_MIN', 'LON_MAX')` | write only this lat/lon window (degrees, lon in -180..180, west edge first: a window across the date line is refused); it must cover the regional domain with a margin |  |
| `--start-date` `START_DATE` | analysis valid time as YYYY-MM-DD_HH:MM:SS; needed only for an idealized run with no date, and refused when it disagrees with a dated run's own clock |  |
| `--overwrite` | replace this series' frames where they already exist; a folder holding other parent frames is refused either way |  |

## `gpuwm-global microwave`

| option | what it does | default |
|---|---|---|
| `microwave_args` (positional) | the microwave door's own subcommand and arguments: fetch, decode, thin, columns, calibrate, score (each with --help) |  |

## `gpuwm-global abi-score`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the experiment TOML the checkpoint was run under, or a shipped experiment's bare name |  |
| `checkpoint` (positional) | the checkpoint whose state is rendered (an analysis or a forecast) |  |
| `--start-date` `START_DATE` | analysis valid time as YYYY-MM-DD_HH:MM:SS; the checkpoint time offsets from it |  |
| `--out` `OUT` | where tapes, planes, packs, tables, charts and the receipt go |  |
| `--goes-rad` `BAND=FILE` | an ABI-L1b-Rad granule of the scan for one band, e.g. 13=OR_ABI-L1b-RadF-M6C13_...nc; repeatable |  |
| `--goes-acm` `GOES_ACM` | the ABI-L2-ACM clear-sky mask of the same scan (without it no pixel is obs-clear or obs-cloudy) |  |
| `--goes-cmip` `BAND=FILE` | an ABI-L2-CMIP granule of the same band and scan, cross-checking the L1b inversion; repeatable | `[]` |
| `--tile` `LABEL,LATMIN,LATMAX,LONMIN,LONMAX` | a render tile (every corner must be on the visible disk); default: the four GOES-East tiles of abi_operator.DEFAULT_TILES |  |
| `--bands` `BANDS` | ABI bands to score, comma-separated (default 13,8) | `13,8` |
| `--rw-goes` `RW_GOES` | the rw_goes front door (else GPUWM_RW_GOES, the tree, PATH) |  |
| `--simsat-cli` `SIMSAT_CLI` | simsat-render-ir, for the condensate mask that classes simulated columns clear or cloudy |  |
| `--threads` `THREADS` | SimSat render threads (default: rayon's) |  |
| `--block` `BLOCK` | block side in lattice pixels for the block table (default 24) | `24` |
| `--zenith-max` `ZENITH_MAX` | drop pairs beyond this satellite zenith angle (deg) |  |
| `--calibrate` | also plant skin and upper-vapor changes in the checkpoint and read them back in both bands |  |
| `--goes-received` `BAND=ISO` | when this system first held the band's radiance granule (the fetch manifest's fetched_at), recorded in the pack's provenance row; repeatable | `[]` |
| `--no-charts` | skip the matplotlib analysis charts |  |
| `--no-reuse-tapes` | export every tape again |  |
| `--nlat` `NLAT` | latitude points of the tape grid (default 720) | `720` |
| `--nlon` `NLON` | longitude points of the tape grid (default 1440) | `1440` |

## `gpuwm-global abi-reference`

| option | what it does | default |
|---|---|---|
| `mode` (positional) | columns: write the gpuwm-da.abi-columns.v1 stream; score: read CRTM outputs and score |  |
| `--blocks` `BAND=CSV` | the block table rw_goes colocate wrote for a band (band13-blocks.csv); repeatable |  |
| `--out` `OUT` | columns: the stream to write (its .json and .npz sidecars beside it); score: the directory |  |
| `--zenith-max` `ZENITH_MAX` | columns: keep blocks to this zenith (deg) | `70.0` |
| `--config` `CONFIG` | columns: the experiment TOML, or a shipped experiment's bare name (the vertical coordinate) |  |
| `--checkpoint` `CHECKPOINT` | columns: the checkpoint whose surface planes are read |  |
| `--tapes` `TAPES` | columns: glob of the export tapes the blocks were rendered from |  |
| `--valid` `VALID` | columns: the analysis valid time YYYY-MM-DD_HH:MM:SS (season) |  |
| `--emissivity` `BAND=VALUE` | columns: the per-band surface emissivity carried for the reference's user-emissivity run (default the operator's own 0.99 for every band asked) |  |
| `--columns` `COLUMNS` | score: the columns .npz the columns mode wrote |  |
| `--run` `NAME=OUT.bin` | score: a CRTM output stream by name; repeatable |  |
| `--primary` `PRIMARY` | score: the run with CRTM's own surface models (the reference) |  |
| `--simsat-emissivity-run` `SIMSAT_EMISSIVITY_RUN` | score: the run at the operator's emissivity (the absorption term reads against it) |  |
| `--zenith-gate` `ZENITH_GATE` | score: the gate's zenith bound (deg) | `60.0` |
| `--gate-k` `GATE_K` | score: the gate (default the operator's 1.5 K) |  |
| `--no-charts` | score: skip the analysis charts |  |
| `--table` `TABLE` | score: the fast-model table of the primary run; with it the door writes the operator entries the scorecard admits (operator-entries.json) and the four assessments |  |
| `--reference-run` `REFERENCE_RUN` | score: with --table, the run that is the numerical reference (CRTM with its own surface models); the entries' Jacobian agreement and brightness-temperature difference are measured against it |  |

## `gpuwm-global abi-fast-model`

| option | what it does | default |
|---|---|---|
| `mode` (positional) | train: fit the table from a reference run; forward: run rw_goes forward on a columns stream |  |
| `--columns` `COLUMNS` | train: the columns .npz the abi-reference columns door wrote; forward: the columns .bin stream |  |
| `--out` `OUT` | train: the table JSON; forward: the output stream |  |
| `--reference` `REFERENCE` | train: the reference run (gpuwm-da.abi-crtm.v1) whose layer optical depths are fitted |  |
| `--pack` `BAND=GOESPACK` | train: the gpuwm-obs.goes-bt.v1 pack whose Planck row the band uses; repeatable |  |
| `--planck` `BAND=fk1,fk2,bc1,bc2` | train: Planck constants given directly (instead of --pack); repeatable |  |
| `--form` `BAND=linear|two_term` | train: the layer model form per band (default 13=linear, others two_term) |  |
| `--provenance` `PROVENANCE` | train: a JSON file of reference provenance (CRTM version, coefficient hashes) copied into the table |  |
| `--satellite` `SATELLITE` | train: the instrument the Planck rows belong to (default G19) | `G19` |
| `--table` `TABLE` | forward: the coefficient table |  |
| `--rw-goes` `RW_GOES` | forward: the rw_goes front door |  |
| `--emis-mode` `EMIS_MODE` | forward: 0 the table's emissivity, 1 the columns' own | `0` |
| `--bands` `BANDS` | forward: bands to evaluate, comma-separated (default: the table's) |  |
| `--threads` `THREADS` | forward: worker threads |  |

## `gpuwm-global migrate-level4-checkpoint`

| option | what it does | default |
|---|---|---|
| `config` (positional) | target run config, or the name of a shipped experiment |  |
| `input` (positional) | _(the parser declares no help text for this option)_ |  |
| `output` (positional) | _(the parser declares no help text for this option)_ |  |
| `--receipt` `RECEIPT` | _(the parser declares no help text for this option)_ |  |
| `--allow-native-zero-moments` | _(the parser declares no help text for this option)_ |  |
| `--overwrite` | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global check-migration`

| option | what it does | default |
|---|---|---|
| `receipt` (positional) | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global make-regional-target`

| option | what it does | default |
|---|---|---|
| `input` (positional) | _(the parser declares no help text for this option)_ |  |
| `output` (positional) | _(the parser declares no help text for this option)_ |  |
| `--name` `NAME` | _(the parser declares no help text for this option)_ |  |
| `--grid-id` `GRID_ID` | _(the parser declares no help text for this option)_ |  |
| `--source-identity-json` `SOURCE_IDENTITY_JSON` | _(the parser declares no help text for this option)_ |  |
| `--overwrite` | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global inspect-regional-target`

| option | what it does | default |
|---|---|---|
| `input` (positional) | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global translate-regional-frame`

| option | what it does | default |
|---|---|---|
| `parent` (positional) | _(the parser declares no help text for this option)_ |  |
| `target` (positional) | _(the parser declares no help text for this option)_ |  |
| `output` (positional) | _(the parser declares no help text for this option)_ |  |
| `--overwrite` | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global inspect-regional-frame`

| option | what it does | default |
|---|---|---|
| `input` (positional) | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global make-parent-series`

| option | what it does | default |
|---|---|---|
| `target` (positional) | _(the parser declares no help text for this option)_ |  |
| `output` (positional) | _(the parser declares no help text for this option)_ |  |
| `frames` (positional) | _(the parser declares no help text for this option)_ |  |
| `--overwrite` | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global inspect-parent-series`

| option | what it does | default |
|---|---|---|
| `input` (positional) | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global native-qualify`

| option | what it does | default |
|---|---|---|
| `config` (positional) | _(the parser declares no help text for this option)_ |  |
| `--outdir` `OUTDIR` | _(the parser declares no help text for this option)_ |  |
| `--overwrite` | replace this door's own artifacts in --outdir (native-device-evidence.json, native-contract-candidate.json, continuous/, resumed/); other files are left untouched |  |

## `gpuwm-global check-native-evidence`

| option | what it does | default |
|---|---|---|
| `input` (positional) | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global check-native-candidate`

| option | what it does | default |
|---|---|---|
| `input` (positional) | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global go`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the experiment TOML, or the name of a shipped experiment |  |
| `--outdir` `OUTDIR` | the run directory; checkpoints, receipt, status.json and the log go here, and pictures under <outdir>/pictures |  |
| `--start-date` `START_DATE` | analysis valid time as YYYY-MM-DD_HH:MM:SS for the render stage. Optional: a config that starts from an analysis (or states start_time_utc) renders on its own forecast clock, and a value that disagrees with it is refused. An idealized config with no date and no --start-date still forecasts and skips the render stage out loud, because a tape with no valid time is a tape nobody can place in time |  |
| `--products` `LIST` | comma-separated products for the render stage |  |
| `--geog-root` `GEOG_ROOT` | the WPS_GEOG archive for the statics stage; without it the config's own [statics] geog_root is used |  |
| `--no-statics` | skip the statics stage even for a real planet |  |
| `--no-render` | stop after the forecast |  |
| `--overwrite` | replace an existing run directory's artifacts |  |
| `--nlat` `NLAT` | latitude points of the grid the maps are drawn on (default: the model's own spacing, never coarser than half a degree: 360 at T127, 576 at T383, 1536 at T1023; --nlon follows at twice it) |  |
| `--nlon` `NLON` | longitude points of that grid (default: the model's own, never below 720; --nlat follows at half it) |  |
| `--cycle` `CYCLE` | the analysis the forecast starts from: newest (the newest published GDAS cycle), a cycle YYYY-MM-DDTHH (GDAS runs at 00, 06, 12 and 18Z; ERA5 any hour), or config (the analysis and instant the config names); fetched by the door into --analysis-dir and reused there (default: newest for a shipped day named by its name, the config's own for a TOML path) |  |
| `--hours` `HOURS` | forecast length in hours (default: the config's duration_s; the shipped days run 24) |  |
| `--source` `{gdas,era5}` | gdas: the NCEP GDAS 0.25-degree analysis; era5: ECMWF ERA5 from Google's public ARCO store, any hour from 1940 to about six days ago, no key (needs --cycle YYYY-MM-DDTHH) (default gdas) |  |
| `--analysis-dir` `DIR` | where the fetched analysis lands (default data/<source>-analysis/<YYYYMMDDHH>) |  |

## `gpuwm-global render`

| option | what it does | default |
|---|---|---|
| `--config` `CONFIG` | the experiment TOML the checkpoints were run under, or the name of a shipped experiment. Optional: a run directory written by `run` or `go` carries a copy of its own config, and that copy is used when this flag is absent |  |
| `inputs` (positional) | checkpoints in time order, run directories (every arwen_global_step*.npz inside, sorted), or wrfout tapes that are already exported |  |
| `--outdir` `OUTDIR` | where the pictures go, laid out <outdir>/<domain>/<product>/<valid-day>/ |  |
| `--start-date` `START_DATE` | analysis valid time as YYYY-MM-DD_HH:MM:SS. Optional: a run that starts from an analysis (or states start_time_utc) stamps its tapes from its own forecast clock, and a value that disagrees with that clock is refused; required only for an idealized run with no date |  |
| `--products` `LIST` | comma-separated products, or 'all' (default: 2m_temperature,mslp_10m_winds,10m_wind_speed_and_direction,total_qpf) | `2m_temperature,mslp_10m_winds,10m_wind_speed_and_direction,total_qpf` |
| `--size` `WxH` | picture size in pixels (default 1600x1000) | `1600x1000` |
| `--nlat` `NLAT` | latitude points of the grid the maps are drawn on (default: the model's own spacing, never coarser than half a degree: 360 at T127, 576 at T383, 1536 at T1023; --nlon follows at twice it) |  |
| `--nlon` `NLON` | longitude points of that grid (default: the model's own, never below 720; --nlat follows at half it) |  |
| `--bbox` `('LAT_MIN', 'LAT_MAX', 'LON_MIN', 'LON_MAX')` | crop to a lat/lon window at export (degrees, lon in -180..180); checkpoints and run directories only, tapes already exported are refused |  |
| `--tapes-dir` `TAPES_DIR` | where the intermediate tapes are written (default: a directory under --outdir that is removed when the pictures are drawn) |  |
| `--keep-tapes` | keep the exported tapes and their receipt |  |
| `--overwrite` | replace tapes and pictures that already exist |  |
| `--own-coast` | draw the coast of the tapes' own land mask instead of Earth's map (automatic when the config's [world] changes the coast) |  |
| `--map-folder` `DIR` | draw land, coast and borders from this map folder (the natural_earth_10m, natural_earth_110m and us_counties_5m layout the renderer reads) instead of Earth's |  |
| `--title-suffix` `TEXT` | append TEXT to every panel title (default for a world that is not Earth: its label, and the tape's science or illustration class when the tape carries one) |  |

## `gpuwm-global configs`

| option | what it does | default |
|---|---|---|
| `--paths` | print full paths instead of names |  |

## `gpuwm-global world`

### `gpuwm-global world list`

### `gpuwm-global world new`

| option | what it does | default |
|---|---|---|
| `preset` (positional) | a shipped world's name (world list) |  |
| `--from` `BASE` | the Earth config to start from (a path or a shipped experiment's name) |  |
| `--out` `OUT` | the config to write |  |
| `--label` `LABEL` | the world's label (default: the preset's name) |  |
| `--overwrite` | _(the parser declares no help text for this option)_ |  |

### `gpuwm-global world describe`

| option | what it does | default |
|---|---|---|
| `config` (positional) | _(the parser declares no help text for this option)_ |  |

### `gpuwm-global world twin`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the world config (a path, or a shipped experiment's name) |  |
| `--outdir` `OUTDIR` | where the control config and the run folders go (default: beside the world config; a shipped experiment's go to the working directory) |  |
| `--seed` `SEED` | the perturbed control's seed (default 1) | `1` |
| `--overwrite` | _(the parser declares no help text for this option)_ |  |

### `gpuwm-global world perturb`

| option | what it does | default |
|---|---|---|
| `config` (positional) | the control's config (the checkpoint's own) |  |
| `checkpoint` (positional) | the control's step-0 checkpoint |  |
| `output` (positional) | the perturbed checkpoint to write |  |
| `--seed` `SEED` | _(the parser declares no help text for this option)_ |  |
| `--amplitude` `AMPLITUDE` | relative size of the move (default 2**-24, float32's unit roundoff) | `5.960464477539063e-08` |
| `--overwrite` | _(the parser declares no help text for this option)_ |  |

### `gpuwm-global world diff`

| option | what it does | default |
|---|---|---|
| `world` (positional) | the world's tapes (or checkpoints) |  |
| `control` (positional) | the control's tapes (or checkpoints) |  |
| `perturbed` (positional) | the perturbed control's tapes (or checkpoints) |  |
| `--out` `OUT` | _(the parser declares no help text for this option)_ |  |
| `--offset` `{auto,on,off}` | remove the uniform pressure and height offset over unchanged ground: auto (default) when the terrain moved | `auto` |
| `--label` `LABEL` | the world's label (default: from the world run's config copy) |  |
| `--overwrite` | _(the parser declares no help text for this option)_ |  |

## `gpuwm-global adjoint-test`

| option | what it does | default |
|---|---|---|
| `--config` `CONFIG` | a config path or a shipped experiment name (the suite must be the differentiated one) |  |
| `--steps` `STEPS` | window length in model steps (default 1) | `1` |
| `--spinup` `SPINUP` | engine steps run before the window, so the state is model-evolved (default 1; a start that has not been through an engine step is refused) | `1` |
| `--per-field` | also run G3 with a direction in each field alone |  |
| `--no-kernels` | skip the per-kernel dot tests (G2) |  |
| `--json` `PATH` | write the receipt to PATH |  |
| `--workdir` `WORKDIR` | keep the clean process's files here (default: a temporary folder) |  |
| `--compare-stored` | also run the window with its whole tape kept and compare it with the checkpointed window byte for byte (the stored tape grows with the window: about 8 GiB of card a step at T127 L40) |  |
| `--stride` `STRIDE` | checkpoint every STRIDE-th segment boundary (3 segments a step; default ceil(sqrt(segments))) |  |
| `--cloud-fraction` `{live,held}` | live (default): the cloud optics are differentiated; held: an approximation with no cloud-optics derivative in partial-cloud layers (the sensitivity of radiation to cloud fraction omitted) | `live` |
| `--pbl-top-width` `LEVELS` | damp YSU's derivative within this many levels of the boundary-layer top (0: off) | `0.0` |
| `--convection-trigger-width` `K` | taper New Tiedtke's derivative in columns whose heating per half step is below about this (0: off) | `0.0` |
| `--freeze-width-k` `K` | damp Morrison's tendency derivative within this many kelvin of freezing (0: off) | `0.0` |
| `--microphysics-threshold` `KG_PER_KG` | taper Morrison's tendency derivative where total condensate is below about this (0: off) | `0.0` |

## `gpuwm-global sensitivity`

| option | what it does | default |
|---|---|---|
| `--config` `CONFIG` | a config path or a shipped experiment name |  |
| `--steps` `STEPS` | window length in model steps |  |
| `--response` `RESPONSE` | FIELD or FIELD:lat0,lat1,lon0,lon1 (degrees); FIELD is sfc_temperature_k, sfc_soil_temperature_k (top layer), sfc_soil_water_fraction (top layer) or sfc_water_kg_m2 |  |
| `--spinup` `SPINUP` | engine steps run before the window (default 1; a start that has not been through an engine step is refused) | `1` |
| `--out` `OUT` | write the gradients to this .npz (and a .json beside it) |  |
| `--precision` `{float64,float32}` | the derivative kernels' precision about the float32 forecast (default float64; float32 is about four times faster) | `float64` |
| `--cloud-fraction` `{live,held}` | live (default): the cloud optics are differentiated; held: an approximation with no cloud-optics derivative in partial-cloud layers (the sensitivity of radiation to cloud fraction omitted) | `live` |
| `--pbl-top-width` `LEVELS` | damp YSU's derivative within this many levels of the boundary-layer top (0: off) | `0.0` |
| `--convection-trigger-width` `K` | taper New Tiedtke's derivative in columns whose heating per half step is below about this (0: off) | `0.0` |
| `--freeze-width-k` `K` | damp Morrison's tendency derivative within this many kelvin of freezing (0: off) | `0.0` |
| `--microphysics-threshold` `KG_PER_KG` | taper Morrison's tendency derivative where total condensate is below about this (0: off) | `0.0` |
