# StarViewer Data Assimilation

Experiments in atmospheric data assimilation (DA), from classical 3D-Var to a graph neural network. The repository has three parts:

1. **3D-Var prototypes on real observations.** Small, readable Python scripts that assimilate surface and radiosonde reports from the [NOAA-NASA Joint Archive](https://psl.noaa.gov/data/nnja_obs/) (NNJA), using Brightband's AI-ready version and the [`nnja-ai`](https://github.com/brightbandtech/nnja-ai) package.
2. **Background error covariance tools.** Estimates of the B matrix from forecast differences, analyses or an ensemble.
3. **AIDA, a neural network DA prototype.** A graph neural network on an icosahedral mesh that predicts the analysis increment, with differentiable satellite operators in its training loss.

This is research code. The forecast model that grew out of it is in [aiweathermodel](https://github.com/huangwei0123/aiweathermodel).

## Status

| Part | Observations | State |
|---|---|---|
| `test/` 3D-Var and sounding scripts | **Real** (NNJA-AI) | Run end to end; idealized background, small regional grid |
| `traditional/` global 3D-Var | **Real** (NNJA-AI radiosondes) | Prototype; has known errors in observation placement, listed below |
| `bmatrix/` | Not applicable | Standalone tools; the 3D-Var scripts do not read their output yet |
| `aida/` neural network | **Synthetic** | Prototype; no assimilation skill is claimed |

## Quick start: 3D-Var on real observations

This needs only [`uv`](https://docs.astral.sh/uv/) and an internet connection. It downloads one day of data from a public bucket, with no account needed.

```bash
git clone https://github.com/weihuang-jedi/starviewerdataassimilation.git
cd starviewerdataassimilation

RUN="uv run --no-project --python 3.12 --exclude-newer 2025-08-15 \
  --with nnja-ai[complete] --with scipy --with matplotlib --with netcdf4 --with xarray"

# One radiosonde profile, optimal interpolation in the vertical
$RUN python test/da_sounding.py

# Surface temperature, 2D 3D-Var
$RUN python test/3dvar_spatial.py

# Radiosonde temperature, 3D 3D-Var, NetCDF output
$RUN python test/3dvar_spatial_vertical.py --time 2021-01-01 --output 3dvar_analysis_output.nc
```

`--exclude-newer` pins the packages to August 2025. With the newest packages (December 2026), `nnja-ai` 1.0.0 stops with an error about a missing `OBS_DATE` field.

## The 3D-Var method

The scripts minimize the usual incremental cost function in a preconditioned control variable `v`, where the increment is `dx = L v` and `B = L L^T`:

```
J(v) = 1/2 v^T v + 1/2 (d - H L v)^T R^-1 (d - H L v),    d = y - H(x_b)
```

| | `test/3dvar_spatial.py` | `test/3dvar_spatial_vertical.py` | `traditional/run_gfs_3dvar_pipeline.py` |
|---|---|---|---|
| Domain | Regional, surface | Regional, 5 pressure levels | Global, 32 height levels |
| Variables | T | T | p, T, u, v, q |
| Background | Idealized | Standard atmosphere | GFS 6 h forecast |
| Observations | Surface stations | Radiosondes | Radiosondes |
| B matrix | Gaussian with Gaspari-Cohn localization | Horizontal and vertical parts combined by Kronecker product | Fixed variances with Gaussian smoothing |
| Quality control | Valid-value filter | Innovation check (5 sigma) | Valid-value and domain filter |
| Minimizer | L-BFGS-B | L-BFGS-B | L-BFGS-B |

To run the global case, make a GFS background with `data/utils/interpolate_to_heights.py`, then:

```bash
cd traditional
python fetch_nnja_obs.py --datetime 2023-07-01T12:00:00
python run_gfs_3dvar_pipeline.py \
  --bg ../data/regular_grid/gfs.20230701.t06z.1p00.f006.nc \
  --conv conv_adpupa_NC002001.nc \
  --output gfs.20230701.t12z.1p00.anal.nc
```

`fetch_nnja_obs.py` also downloads AMSU-A radiances, but the 3D-Var does not assimilate them yet: the `--amsua` option is accepted and ignored.

## Background error covariance

| Script | Method |
|---|---|
| `bmatrix/generate_bmatrix_nmc.py` | NMC method: 48 h minus 24 h forecasts valid at the same time |
| `bmatrix/generate_bmatrix_from_analyses.py` | Time anomalies of 6-hourly analyses |
| `bmatrix/estimate_bmatrix_from_ensemble.py` | Spread across a set of files |

## AIDA: the neural network prototype

The network takes a background state, gridded observations with a mask, and static fields. It returns an increment:

```
x_a = x_b + GNN(x_b, observations, mask, static fields)
```

- **State:** `[ln T, u, v, w, q, ln rho, ln p]`. Logarithms keep temperature, density and pressure positive and make the ideal gas law linear.
- **Grid:** M6 icosahedral mesh, 40,962 nodes and 32 terrain-following levels. It has no pole singularity.
- **Network:** 4 message-passing layers with 128 hidden channels and learned edge features.
- **Loss:** state error, observation misfits, and soft physical penalties such as pressure smoothness, lapse rate and boundary-layer drag.
- **Satellite operators:** differentiable PyTorch operators turn a temperature profile into brightness temperatures, using a weighting function for each channel. AMSU-A and IASI are switched on in the default configuration. HMS, ATMS, CrIS, SEVIRI, GOES and Himawari are written but have zero weight. They are simplified and do not replace CRTM or RTTOV.

### What it does not show yet

- **The observations are synthetic.** `data/utils/fetch_all_nnja_data.py` downloads NOAA GDAS files but does not decode them. It writes random values around climatological profiles.
- **The training target is a copy of the background**, so the network is rewarded for changing nothing except where the synthetic observations and penalties pull on it.

For both reasons, the scores in `aida/docs/` and in older slides are not evidence of assimilation skill and should not be compared with other systems.

### Running it

The job scripts were written for NOAA HPC. Change the paths in `svg.env` and the paths, account and partition in each script first.

```bash
# Mesh
cd graph
python build_icosahedral_mesh.py -k 6 -o graph-grid
python append_static_to_icosahedral.py -m graph-grid/global_icosahedral_mesh_m6.nc -e <ETOPO_2022 file>

# GFS data, then the Zarr store
cd ../data
bash get_data.sh
sbatch pack-data.sh
sbatch download.slurm        # synthetic observations

# Train, then produce an analysis
cd ../aida
sbatch training.slurm
sbatch runaida.slurm         # add --obs_dir in the script to pass observations
```

## Known issues

In `traditional/`, which place observations in the wrong grid cells, so its analyses should not be used yet:

- NNJA-AI labels pressure levels in Pa (`TMDB_PRLC85000` is 850 hPa), but `fetch_nnja_obs.py` reads them as hPa. Every radiosonde level ends up at the lowest model level.
- The grid lookup needs ascending coordinates, but GFS latitudes run north to south and the longitudes are wrapped to -180 to 180 without sorting.
- All reports from the day are used, not only those near the analysis time.

In `test/3dvar_spatial_vertical.py`:

- Levels are matched by partial name, so some reports get the wrong level (100 hPa is read as 1000 hPa, and 250 hPa as 500 hPa). The innovation check removes many of them, but not reliably.
- If no observations load, the script prints a warning and continues with synthetic ones.

## Next steps

1. Fix the observation placement in `traditional/` and add a time window.
2. Feed AIDA the real NNJA-AI observations.
3. Train AIDA on a 6 h forecast as background and the analysis as target.
4. Use the estimated B matrix in the 3D-Var, and assimilate AMSU-A.
5. Verify against independent observations, with 3D-Var as the baseline.

## Repository layout

| Path | Contents |
|---|---|
| `test/` | 3D-Var, optimal interpolation and data-access examples on NNJA-AI |
| `traditional/` | Global 3D-Var with a GFS background |
| `bmatrix/` | Background error covariance estimation |
| `aida/` | Neural network, satellite operators, training, analysis, plots |
| `data/` | GFS download, interpolation, Zarr packing, synthetic observations |
| `graph/` | Icosahedral mesh construction |

## Author

Wei Huang ([@weihuang-jedi](https://github.com/weihuang-jedi), [@huangwei0123](https://github.com/huangwei0123))
