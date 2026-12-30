# 3D Polar Vortex Visualization

This repository contains the Python scripts and generated interactive Plotly figures to visualize the 3D structure of Sudden Stratospheric Warming (SSW) events from multiple atmospheric variables.

**Background:**  
The Geopotential Height (GHT) anomalies figures were originally generated as part of my BSc thesis (2025): *Impact of the stratospheric polar vortex on temperature and precipitation in the Northern Hemisphere climate*. Supervisor: [Cristina Peña-Ortiz](https://orcid.org/0000-0002-5451-8521).

## How it works

Scripts are organized by physical variable under [`scripts/`](scripts/README.md):

- **Geopotential Height (GHT) anomalies** (`scripts/ght/3d_SSWvortex_plev_ght_anom_1yr.py`): Processes ERA5 daily geopotential data on pressure levels to build a 3D animated timeline of the most extreme geopotential height anomalies.
- **Potential Vorticity (PV) isosurface** (`scripts/pv/3d_SSWvortex_plev_pv_lait_1yr.py`): Processes ERA5 potential vorticity on isentropic levels ($\theta$), applies Lait (1994) vertical scaling ($\theta_{\text{ref}} = 475\text{ K}$, exponent $-4.5$), and renders 3D polar vortex core isosurfaces. See [scripts/README.md](scripts/README.md) for usage details.

In all templates, the event onset (**Day 0**) is classified automatically by identifying at least 10 consecutive days where the zonal-mean zonal wind at 10 hPa (60°N) is negative (`u < 0`). Minor events follow the same rule at 1 hPa.

## Viewing the events

You can explore the interactive gallery directly via GitHub Pages:  
[https://oscarmtr.github.io/SSWs-vortex-plot/](https://oscarmtr.github.io/SSWs-vortex-plot/)

Each winter card in the gallery provides direct one-click launch buttons for **GHT** and **PV** 3D visualizations, plus a combinable **Filters** panel (`Class: Major / Minor`, `Morphology`, multi-select `Decade`, and `Variable: GHT / PV`).

The baseline events published by the repository maintainer: **2008–2009**, **2011–2012 (minor)**, **2012–2013**, **2016–2017**, **2018–2019**, and **2022–2023** (cards without contributor attribution) all follow the common data frameworks specified below. Community-contributed winters added later document their specific datasets and parameters in [`CONTRIBUTORS.md`](CONTRIBUTORS.md).

**Data**

- **Source:** ERA5 reanalysis
- **Geopotential Height (GHT) anomalies:** Daily data (2.5° resolution), anomalies computed relative to the 2000–2024 ERA5 average across 26 pressure levels: `1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 800, 900, 1000 hPa` **(commons)**.
- **Potential Vorticity (PV) isosurface:** Sub-daily/daily potential vorticity on isentropic levels ($\theta$, typically 400–1200 K), scaled with Lait (1994) normalization ($\theta_{\text{ref}} = 475\text{ K}$, $\gamma = -4.5$).

## Contributing

Anyone who wants to contribute is welcome - **no Git experience required**

1. Check [currently reserved events (`in-progress`)](https://github.com/oscarmtr/SSWs-vortex-plot/issues?q=is%3Aissue+is%3Aopen+label%3Ain-progress) and [claim your SSW winter + variable (10-day window)](https://github.com/oscarmtr/SSWs-vortex-plot/issues/new?template=claim-event.yml) so nobody duplicates your work.
2. Generate a GHT or PV animation using the templates in `scripts/` and submit a download link through the [guided submission form](https://github.com/oscarmtr/SSWs-vortex-plot/issues/new?template=submit-event.yml) (or open a Pull Request updating [`events.js`](events.js) and [`CONTRIBUTORS.md`](CONTRIBUTORS.md)). See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## License

Content is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The source code is licensed under [GNU AGPLv3](LICENSE).
