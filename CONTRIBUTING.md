# Contributing guide

Thank you for your interest in contributing to **3D Polar Vortex**. This collaborative gallery collects interactive 3D visualizations of Northern Hemisphere Sudden Stratospheric Warming (SSW) events across multiple physical variables (**Geopotential Height (GHT) anomalies** and **Lait-scaled Potential Vorticity (PV) isosurface**).

You can contribute a **new SSW winter** or add a **missing variable (GHT or PV)** to a winter already in the gallery.

---

## Overview of the contribution process

1. **Check & Reserve** *(20 seconds)*: Claim your winter + variable publicly for **10 days** so nobody duplicates your work.
2. **Generate** : Run one of the clean templates in [`scripts/`](scripts/README.md) to produce a self-contained `.html`<!-- (or Plotly `.json`)-->.
3. **Submit** : Send your file via the **guided GitHub form** (no Git needed) or an optional **Pull Request**.
4. **Review & Publish**: Every visualization is verified for security before going live on the gallery.

---

## Step 1 - Check & reserve your event *(10-day window)*

Before downloading ERA5 data or running scripts, check that nobody is already working on the same winter and variable:

1. **Check already published events:** [3D Polar Vortex Gallery](https://oscarmtr.github.io/SSWs-vortex-plot/)
2. **Check events currently in progress:** [Open `in-progress` reservations](https://github.com/oscarmtr/SSWs-vortex-plot/issues?q=is%3Aissue+is%3Aopen+label%3Ain-progress)
3. **Reserve your event:**
  [**Claim / Reserve an SSW event (10 days)**](https://github.com/oscarmtr/SSWs-vortex-plot/issues/new?template=claim-event.yml)

### How reservations work

- **Instant duplicate check:** As soon as you open the reservation, an automated check verifies that the winter + variable is not already published in [`events.js`](events.js) or reserved by another contributor, standardizes the issue title (`[In Progress] SSW YYYY-YYYY - GHT / PV`), and posts your exact **10-day deadline**.
- **Day-8 reminder:** If your reservation is still open after 8 days, you receive a friendly 48-hour reminder (`expiring-soon`).
- **Day-10 automatic release:** If no submission arrives within 10 days, the issue closes automatically (`expired`) so another contributor can pick up the event.
- **Need more time?** Reply in your reservation issue before Day 10 and the maintainer can pause auto-expiration (`keep-open`).
- **Fair-use limit:** Each user may hold up to **2 active reservations** at the same time.
- **No GitHub account?** Contact Óscar directly via [email](mailto:oscarmata.rom@gmail.com) (Subject: SSW Gallery) to check availability and reserve an event.

---

## Step 2 - Generate your 3D visualization

### 1. Prerequisites

- **ERA5 reanalysis data** from the [Copernicus Climate Data Store (CDS)](https://cds.climate.copernicus.eu/):
  - **Zonal wind (`u`):** Daily zonal wind at `10 hPa` (for major SSW Day 0 detection) or `1 hPa` (for minor SSWs).
  - **For GHT:** Daily geopotential (`z`) on pressure levels (ideally the 26 `commons` levels listed in [README.md](README.md)).
  - **For PV:** Sub-daily (e.g., 6h/12h) or daily potential vorticity (`pv`) on isentropic levels ($\theta$ in K, e.g., `400–1200 K`).
- **Conda environment:**

  ```bash
  conda env create -f SSW_env.yml
  conda activate SSW_env
  ```

### 2. Run one of the public templates

See [`scripts/README.md`](scripts/README.md) for the script catalog. You can either edit the `DEFAULT CONFIGURATION` block at the top of the matching template **or pass CLI flags directly** without modifying the script (run with `--help` to see all available flags):

- **Geopotential Height (GHT) anomalies:**

  ```bash
  # Either edit DEFAULT CONFIGURATION and run with no arguments, or pass CLI flags:
  python scripts/ght/3d_SSWvortex_plev_ght_anom_1yr.py \
      --u-file path/to/era5.u.10hPa.day.nc \
      --z-file path/to/era5.z.allhPa.day.lev.nc \
      --date-start 2020-12-01 --date-end 2021-03-31 \
      --event "SSW 2020-2021" \
      --output events/3d.ght.anom.animation.ssw.2020.2021.html
  ```

- **Potential Vorticity (PV) isosurface (Lait 1994 scaling):**

  ```bash
  # Either edit DEFAULT CONFIGURATION and run with no arguments, or pass CLI flags:
  python scripts/pv/3d_SSWvortex_plev_pv_lait_1yr.py \
      --pv-file path/to/era5.pv.theta.2020.2021.nc \
      --u-file path/to/era5.u.10hPa.day.nc \
      --date-start 2020-12-01 --date-end 2021-03-31 \
      --event "SSW 2020-2021" \
      --output events/3d.pv.lait_scaling.ssw.2020.2021.html
  ```

### Template standards

- **File size (< 95 MB):** Both public templates automatically produce ~50 MB self-contained `.html` files (well below GitHub's 100 MB per-file limit). If you write a custom script and exceed 95 MB, reduce `NX`/`NY`/`NZ` (`--nx`/`--ny`/`--nz`) or increase `FRAME_STEP_HOURS` (`--frame-step-hours`).
<!-- - **Optional Plotly JSON export (Option 1):** If you prefer sharing pure data without HTML, you can export your figure with `fig.write_json("ssw_YYYY_YYYY.json")` and submit that link via Option 1. -->
- **Automatic Day 0 detection:** Both templates define **Day 0** as the first day where zonal-mean zonal wind (`u`) at `LAT_REF` (`60°N`) stays negative for at least 10 consecutive days (`10 hPa` for major SSWs; `1 hPa` for minor SSWs). If you apply a different criterion, note it in your submission parameters.
- **Controls & styling:** Keep the uniform `▶ Play`, `⏸ Pause`, and `🔁 Loop` playback controls (600 ms per simulated day), the speed multiplier dropdown (`⏱ 1×`, from `0.25×` to `3×` in `0.25×` steps), and, for PV, the `20 / 30 / 40 PVU` isosurface levels (`30 PVU` preselected).
- **Vortex morphology (optional):** An event does not need to be strictly classified as **Split** (wave-2) or **Displacement** (wave-1). You may tag it as `split`, `displacement`, `mixed`, or `undetermined`, or omit `morphology` if it does not fit a single category.

---

## Step 3 - Submit your visualization *(2 options)*

### Option 1 - Quick submission form *(no Git required)*

1. **Upload your `.html`<!-- (or Plotly `.json`)--> file** to any file-sharing service (Google Drive, Zenodo, OneDrive, Nextcloud, WeTransfer, etc.).
2. **Open the guided submission form on GitHub:**
    [**Submit an SSW Visualization**](https://github.com/oscarmtr/SSWs-vortex-plot/issues/new?template=submit-event.yml)
3. **Reference your reservation issue `#`** (e.g., `#12`) in the *Reservation Issue #* field so your `in-progress` claim is closed once published, and fill in your technical parameters and optional attribution details.

> **No GitHub account?** Send your download link together with the winter, classification (Major/Minor), optional morphology (Split/Displacement/Mixed/Undetermined), variable (GHT/PV), Day 0, and basic parameters via [email](mailto:oscarmata.rom@gmail.com) (Subject: Submit SSW Gallery).

---

### Option 2 - Pull Request *(for Git users & `.html` files < 95 MB)*

<details>
<summary>Show step-by-step Git / Pull Request instructions</summary>

1. **Fork and clone** the repository:

   ```bash
   git clone https://github.com/YOUR_USERNAME/SSWs-vortex-plot.git
   cd SSWs-vortex-plot
   ```

2. **Place your `.html` file** inside `events/` using the canonical naming convention:
   - GHT anomalies: `events/3d.ght.anom.animation.ssw.YYYY.YYYY.html` (`sswm` for minor events)
   - PV isosurface: `events/3d.pv.lait_scaling.ssw.YYYY.YYYY.html` (`sswm` for minor events)
3. **Register the entry in [`events.js`](events.js)** (you do **not** need to edit `index.html`). The gallery automatically sorts all winters newest-first by `day0` and computes the **Decade** filter automatically from `day0`. Include `ght`, `pv`, or both:

   ```js
   // Append at the bottom of window.SSW_EVENTS in events.js:
   {
       year: 'YYYY-YYYY',                  // Required (shown as "SSW YYYY–YYYY")
       type: 'major',                      // Optional: 'major' (default) or 'minor'
       morphology: 'split',                // Optional: 'split' | 'displacement' | 'mixed' | 'undetermined' (or omit)
       day0: 'YYYY-MM-DD',                 // Required (onset date; used for sorting & decade)
       summary: 'Optional 1-2 sentence physical summary.',
       contributor: { initials: 'XY', anchor: 'your-full-name' },
       ght: 'events/3d.ght.anom.animation.ssw.YYYY.YYYY.html',
       pv:  'events/3d.pv.lait_scaling.ssw.YYYY.YYYY.html'
   },
   ```

   - *Contributing only one variable?* Omit the other line (`ght` or `pv`).
   - *Adding a missing variable to an existing winter?* Add a `pv: { file: 'events/3d.pv.lait_scaling.ssw.YYYY.YYYY.html', contributor: { initials: 'XY', anchor: 'your-full-name' } }` (or `ght`) block inside that winter's existing entry so each variable credits its author cleanly.
4. **Add your profile & technical parameters** to [`CONTRIBUTORS.md`](CONTRIBUTORS.md) using the template at the top of that file.
5. **Commit, push, and open a Pull Request** (include `Closes #<claim-issue-number>` in the PR description):

   ```bash
   git checkout -b add-ssw-YYYY-YYYY
   git add events/<your-file>.html events.js CONTRIBUTORS.md
   git commit -m "Add SSW YYYY-YYYY visualization"
   git push origin add-ssw-YYYY-YYYY
   ```

> **Automated PR checks:** GitHub Actions automatically verifies that `events/` only contains valid UTF-8 `.html` files under 95 MB and that `events.js` contains only pure data entries referencing existing files.

</details>

---

## Step 4 - Security review & Publication

Because the gallery is hosted publicly on GitHub Pages:

- **Every submitted visualization is audited and rebuilt cleanly before publication** to ensure self-contained Plotly rendering without untrusted scripts, external network requests, or tracking.
- Once approved and merged:
  - Your event appears live in the gallery with full support for the `Class`, `Morphology`, `Decade`, and `Variable` filters.
  - Your initials on the event card link directly to your profile and technical table in [`CONTRIBUTORS.md`](CONTRIBUTORS.md).
  - Your `in-progress` reservation issue is closed automatically.

---

## Conventions & Licenses

- **Never upload raw NetCDF files** - only the generated `.html`<!-- (or Plotly `.json`)--> visualization.
- **Pressure levels notation:** The 26 standard GHT pressure levels are listed in [README.md](README.md) as `commons`. Report additions/omissions as `commons + X hPa` / `commons - X hPa`. For PV, report the $\theta$ range in K.
- **Temperature:** If contributing temperature fields, report values in °C.
- **Licenses:** Contributions are published under **CC BY-NC-SA 4.0** (visualizations and content) and **GNU AGPLv3** (source code).

We look forward to your contribution! 🌍
