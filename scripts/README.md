# 3D Polar Vortex Scripts

Scripts are organized by the physical variable and visualization method used to represent each Sudden Stratospheric Warming (SSW) event.

## Directory Structure

```text
scripts/
├── ght/                                        # Geopotential Height (GHT) anomalies (pressure levels, hPa)
│   └── 3d_SSWvortex_plev_ght_anom_1yr.py       # Public template — 3D scatter of GHT anomalies
└── pv/                                         # Potential Vorticity (PV) isosurface (isentropic levels, θ in K)
    └── 3d_SSWvortex_plev_pv_lait_1yr.py        # Public template — PV isosurface with Lait (1994) scaling
```

## Public Templates for Contributors

If you want to generate a visualization for the gallery, start from one of the clean public templates:

| Variable | Template script | Vertical coordinate | Output filename convention |
|----------|-----------------|---------------------|----------------------------|
| **Geopotential Height (GHT) anomalies** | `scripts/ght/3d_SSWvortex_plev_ght_anom_1yr.py` | Pressure (hPa, log scale) | `events/3d.ght.anom.animation.ssw.YYYY.YYYY.html` |
| **Potential Vorticity (PV) isosurface** (Lait scaling) | `scripts/pv/3d_SSWvortex_plev_pv_lait_1yr.py` | Potential temperature θ (K) | `events/3d.pv.lait_scaling.ssw.YYYY.YYYY.html` |

For minor SSW events, replace `ssw` with `sswm` in the output filename (e.g., `3d.ght.anom.animation.sswm.2011.2012.html`).

Both scripts can be configured either by editing the `DEFAULT CONFIGURATION` block at the top of the file or by passing command-line flags directly (run with `--help` to list all flags, including `--u-file`, `--z-file`/`--pv-file`, `--date-start`, `--date-end`, `--event`, `--output`, and `--json-out`).
