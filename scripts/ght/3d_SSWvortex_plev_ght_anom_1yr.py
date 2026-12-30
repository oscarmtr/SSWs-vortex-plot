#!/usr/bin/env python3
"""
3D Polar Vortex — Geopotential Height (GHT) Anomalies 3D Animation
==================================================================
Generates an interactive 3D Plotly animation of Northern Hemisphere
Geopotential Height (GHT) anomalies on pressure levels during a Sudden
Stratospheric Warming (SSW) event.

You can configure parameters either by editing the DEFAULT CONFIGURATION
block below OR by passing command-line flags (run with `--help` for all
options).

Example (CLI flags — no need to edit the file):
    python scripts/ght/3d_SSWvortex_plev_ght_anom_1yr.py \\
        --u-file path/to/era5.u.10hPa.day.nc \\
        --z-file path/to/era5.z.allhPa.day.lev.nc \\
        --date-start 2020-12-01 --date-end 2021-03-31 \\
        --event "SSW 2020-2021" \\
        --output events/3d.ght.anom.animation.ssw.2020.2021.html
"""

import argparse
import os
import warnings
from datetime import timedelta

import cartopy.feature as cfeature
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import xarray as xr

warnings.filterwarnings("ignore")


# ============================================================
# DEFAULT CONFIGURATION — edit here or override via CLI flags
# ============================================================

# File paths (local ERA5 NetCDF files)
# U_NC_FILE: Daily zonal wind (u) at 10 hPa (major SSW) or 1 hPa (minor SSW).
# Z_NC_FILE: Daily geopotential (z) across pressure levels.
U_NC_FILE = "path/to/your/era5.u.10hPa.day.nc"
Z_NC_FILE = "path/to/your/era5.z.allhPa.day.lev.nc"

# Output HTML file name (move to events/ once generated)
OUTPUT_HTML = "3d.ght.anom.animation.ssw.YYYY.YYYY.html"

# Search period for Day 0 (the event onset date)
# Day 0 is defined as the first day with MIN_CONSECUTIVE_DAYS of u < 0 at LAT_REF.
DATE_START = "YYYY-MM-DD"
DATE_END = "YYYY-MM-DD"

# Animation window (days relative to Day 0)
DAYS_BEFORE = 10
DAYS_AFTER = 20

# Percentile threshold to filter anomalies (0.8 = show only the 20% most extreme values)
PERCENTILE = 0.8

# Reference latitude and minimum consecutive negative-wind days for Day 0 detection
LAT_REF = 60.0
MIN_CONSECUTIVE_DAYS = 10

# Event title displayed in the plot header
EVENT_NAME = "SSW YYYY-YYYY"

# Plotly.js bundling: True makes every HTML 100% self-contained (offline & file://)
INCLUDE_PLOTLYJS = True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate a 3D Plotly animation of Geopotential Height (GHT) anomalies for an SSW event."
    )
    parser.add_argument("--u-file", default=U_NC_FILE, help="Path to daily zonal wind (u) NetCDF file")
    parser.add_argument("--z-file", default=Z_NC_FILE, help="Path to daily geopotential (z) NetCDF file")
    parser.add_argument("-o", "--output", default=OUTPUT_HTML, help="Output HTML file path")
    parser.add_argument("--json-out", default=None, help="Optional path to also export pure Plotly JSON (fig.write_json)")
    parser.add_argument("--date-start", default=DATE_START, help="Start of Day 0 search window (YYYY-MM-DD)")
    parser.add_argument("--date-end", default=DATE_END, help="End of Day 0 search window (YYYY-MM-DD)")
    parser.add_argument("--days-before", type=int, default=DAYS_BEFORE, help="Days before Day 0 to include (default: %(default)s)")
    parser.add_argument("--days-after", type=int, default=DAYS_AFTER, help="Days after Day 0 to include (default: %(default)s)")
    parser.add_argument("--percentile", type=float, default=PERCENTILE, help="Anomaly threshold quantile in (0, 1) (default: %(default)s)")
    parser.add_argument("--lat-ref", type=float, default=LAT_REF, help="Reference latitude in deg N for Day 0 detection (default: %(default)s)")
    parser.add_argument("--min-days", type=int, default=MIN_CONSECUTIVE_DAYS, help="Minimum consecutive days with u < 0 (default: %(default)s)")
    parser.add_argument("--event", default=EVENT_NAME, help="Event title prefix (e.g., 'SSW 2020-2021' or 'SSW minor 2011-2012')")
    parser.add_argument(
        "--plotlyjs",
        choices=["inline", "cdn"],
        default="inline" if INCLUDE_PLOTLYJS is True else "cdn",
        help="Bundle plotly.js inline (default, self-contained) or load from CDN",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    u_nc_file = args.u_file
    z_nc_file = args.z_file
    output_html = args.output
    date_start = args.date_start
    date_end = args.date_end
    days_before = args.days_before
    days_after = args.days_after
    percentile = args.percentile
    lat_ref = args.lat_ref
    min_days = args.min_days
    event_name = args.event
    include_plotlyjs = True if args.plotlyjs == "inline" else "cdn"

    # ============================================================
    # PART A: Detect Day 0 (first day with u < 0 at reference lat)
    # ============================================================

    print("Loading zonal wind file...")
    ds_u = xr.open_dataset(u_nc_file)

    u_var = "u" if "u" in ds_u else list(ds_u.data_vars)[0]
    u_data = ds_u[u_var]

    lat_coord = "latitude" if "latitude" in u_data.dims else "lat"
    lon_coord = "longitude" if "longitude" in u_data.dims else "lon"

    u_ref = u_data.sel({lat_coord: lat_ref}, method="nearest").mean(dim=lon_coord)

    u_series = u_ref.to_series()
    u_series.index = pd.to_datetime(u_series.index)

    period_mask = (u_series.index >= date_start) & (u_series.index <= date_end)
    u_period = u_series[period_mask]

    day0 = None
    for i in range(len(u_period) - min_days + 1):
        if (u_period.iloc[i : i + min_days] < 0).all():
            day0 = u_period.index[i].date()
            break

    if day0 is None:
        raise ValueError(
            f"Could not find {min_days} consecutive days with u < 0 in the period {date_start} - {date_end}"
        )

    print(f"✓ Day 0 detected (start of {min_days}-day negative wind): {day0}")
    ds_u.close()

    selected_dates = pd.date_range(
        start=day0 - timedelta(days=days_before),
        end=day0 + timedelta(days=days_after),
        freq="1D",
    )
    print(f"✓ Selected dates: {selected_dates[0].date()} → {selected_dates[-1].date()} ({len(selected_dates)} days)")

    # ============================================================
    # PART B: Load geopotential and calculate anomalies
    # ============================================================

    print("\nLoading geopotential file (lazy)...")
    ds_z = xr.open_dataset(z_nc_file)

    z_var = "z" if "z" in ds_z else list(ds_z.data_vars)[0]
    lat_dim = "lat" if "lat" in ds_z.dims else "latitude"
    lon_dim = "lon" if "lon" in ds_z.dims else "longitude"
    lev_dim = "plev" if "plev" in ds_z.dims else "level"
    time_dim = "time" if "time" in ds_z.dims else "valid_time"

    z_data = ds_z[z_var]

    # Convert pressure to hPa if stored in Pa
    levels_raw = z_data[lev_dim].values
    if levels_raw.max() > 2000:
        levels_hpa = levels_raw / 100.0
        z_data = z_data.assign_coords({lev_dim: levels_hpa})
    else:
        levels_hpa = levels_raw

    lats = z_data[lat_dim].values
    lons = z_data[lon_dim].values

    # Filter for Northern Hemisphere (0–90°N)
    z_nh = z_data.sel({lat_dim: slice(90, 0) if lats[0] > lats[-1] else slice(0, 90)})
    lats_nh = z_nh[lat_dim].values

    print(f"✓ Resolution: {len(lons)} lon × {len(lats_nh)} lat × {len(levels_hpa)} levels")

    print("Converting to geopotential height...")
    z_gh = z_nh / 9.80665  # [m²/s²] → [m]

    print("Calculating anomalies (climatology)...")
    z_clim = z_gh.mean(dim=time_dim)
    z_anom = z_gh - z_clim

    print("Applying log10(level) weighting...")
    log_weights = xr.DataArray(
        np.log10(levels_hpa + 1),
        coords={lev_dim: z_anom[lev_dim]},
        dims=[lev_dim],
    )
    z_weighted = z_anom * log_weights

    print("Selecting animation dates...")
    z_sel = z_weighted.sel({time_dim: selected_dates}, method="nearest")

    print("Loading selected data into RAM...")
    z_sel = z_sel.load()
    ds_z.close()
    print(f"✓ Array loaded: {z_sel.shape} — {z_sel.nbytes / 1e6:.1f} MB")

    print("Calculating global color limits...")
    all_values = z_sel.values.ravel()
    all_values = all_values[~np.isnan(all_values)]
    max_abs = np.ceil(np.percentile(np.abs(all_values), 99) / 500) * 500
    global_min = -max_abs
    global_max = max_abs
    print(f"✓ Color range: [{global_min:.0f}, {global_max:.0f}] m")

    print("Pre-calculating polar coordinates...")
    lon_rad = np.deg2rad(lons)
    r_polar = 90.0 - lats_nh
    x_polar = r_polar[:, None] * np.cos(lon_rad[None, :])
    y_polar = r_polar[:, None] * np.sin(lon_rad[None, :])

    # ============================================================
    # PART C: Map outlines in polar coordinates
    # ============================================================

    print("\nGenerating coastline outlines...")
    try:
        coastlines = cfeature.COASTLINE.geometries()
        x_coast, y_coast, z_coast = [], [], []

        for geom in coastlines:
            coords_list = [list(g.coords) for g in geom.geoms] if hasattr(geom, "geoms") else [list(geom.coords)]

            for coords in coords_list:
                coords_arr = np.array(coords)
                lat_c, lon_c = coords_arr[:, 1], coords_arr[:, 0]

                mask_nh = lat_c >= 0
                if mask_nh.sum() < 2:
                    continue

                lat_c, lon_c = lat_c[mask_nh], lon_c[mask_nh]
                r_c = 90.0 - lat_c
                x_c = r_c * np.cos(np.deg2rad(lon_c))
                y_c = r_c * np.sin(np.deg2rad(lon_c))

                x_coast.extend(x_c.tolist() + [None])
                y_coast.extend(y_c.tolist() + [None])
                z_coast.extend([1200.0] * len(x_c) + [None])

    except Exception:
        print("  (cartopy not available, using reference circle instead)")
        theta = np.linspace(0, 2 * np.pi, 360)
        r_60 = 90 - 60
        x_coast = (r_60 * np.cos(theta)).tolist()
        y_coast = (r_60 * np.sin(theta)).tolist()
        z_coast = [1200.0] * 360

    coast_trace = go.Scatter3d(
        x=x_coast,
        y=y_coast,
        z=z_coast,
        mode="lines",
        line=dict(color="black", width=1.5),
        name="Coastlines",
        showlegend=False,
    )

    # Colorscale RdBu reversed (negative anomalies = blue, positive = red)
    colorscale = [
        [0.0, "#053061"], [0.1, "#2166ac"], [0.2, "#4393c3"],
        [0.3, "#92c5de"], [0.4, "#d1e5f0"], [0.5, "#f7f7f7"],
        [0.6, "#fddbc7"], [0.7, "#f4a582"], [0.8, "#d6604d"],
        [0.9, "#b2182b"], [1.0, "#67001f"],
    ]

    # ============================================================
    # PART D: Generate animation frames
    # ============================================================

    print("\nGenerating animation frames...")

    def make_frame(date, show_colorbar=False):
        """Generate a 3D scatter trace for a given date."""
        diff_days = (date.date() - day0).days
        diff_text = f"+{diff_days}" if diff_days > 0 else str(diff_days)

        z_t = z_sel.sel({time_dim: date}, method="nearest")

        dims = list(z_t.dims)
        lev_ax = dims.index(lev_dim)
        lat_ax = dims.index(lat_dim)
        lon_ax = dims.index(lon_dim)

        z_np = np.transpose(z_t.values, axes=[lev_ax, lat_ax, lon_ax])

        lev_mean = np.nanmean(z_np, axis=(1, 2), keepdims=True)
        z_anom_t = z_np - lev_mean

        abs_anom = np.abs(z_anom_t)
        thresholds = np.nanpercentile(
            abs_anom.reshape(len(levels_hpa), -1),
            percentile * 100,
            axis=1,
        )

        thresh_mask = abs_anom >= thresholds[:, None, None]

        x_all = np.broadcast_to(x_polar[None, :, :], z_anom_t.shape)
        y_all = np.broadcast_to(y_polar[None, :, :], z_anom_t.shape)
        lev_all = np.broadcast_to(levels_hpa[:, None, None], z_anom_t.shape)

        x_pts = x_all[thresh_mask]
        y_pts = y_all[thresh_mask]
        z_pts = lev_all[thresh_mask]
        col_pts = z_anom_t[thresh_mask]

        trace = go.Scatter3d(
            x=x_pts,
            y=y_pts,
            z=z_pts,
            mode="markers",
            marker=dict(
                color=col_pts,
                size=8,
                opacity=1,
                cmin=global_min,
                cmax=global_max,
                colorscale=colorscale,
                showscale=show_colorbar,
                colorbar=dict(
                    title=dict(text="m", side="right", font=dict(size=12)),
                    len=0.5,
                    thickness=20,
                    x=0.95,
                    y=0.50,
                    tickvals=list(range(int(global_min), int(global_max) + 1, 500)),
                    tickfont=dict(size=12),
                ),
            ),
            name=str(date.date()),
            showlegend=False,
        )
        return trace, diff_text

    init_trace, init_diff_text = make_frame(selected_dates[0], show_colorbar=True)
    print(f"  Frame 1/{len(selected_dates)} ✓", end="\r")

    frames = []
    for i, date in enumerate(selected_dates):
        trace, diff_text = make_frame(date, show_colorbar=True)
        frames.append(
            go.Frame(
                name=str(date.date()),
                data=[trace, coast_trace],
                layout=go.Layout(
                    title=dict(
                        text=(
                            f"{event_name} — GHT anomalies (p={1 - percentile:.1f})"
                            f"<br><span style='font-size:14px'>Day: {diff_text}</span>"
                        )
                    )
                ),
            )
        )
        print(f"  Frame {i + 1}/{len(selected_dates)} ✓", end="\r")

    print(f"\n✓ {len(frames)} frames generated")

    # ============================================================
    # PART E: Build final Plotly figure
    # ============================================================

    print("\nBuilding Plotly figure...")

    slider_steps = [
        dict(
            label=str(d.date()),
            method="animate",
            args=[
                [str(d.date())],
                dict(
                    mode="immediate",
                    frame=dict(duration=500, redraw=True),
                    transition=dict(duration=200),
                ),
            ],
        )
        for d in selected_dates
    ]

    fig = go.Figure(
        data=[init_trace, coast_trace],
        frames=frames,
        layout=go.Layout(
            title=dict(
                text=(
                    f"{event_name} — GHT anomalies (p={1 - percentile:.1f})"
                    f"<br><span style='font-size:14px'>Day: {init_diff_text}</span>"
                ),
                font=dict(size=16, family="Georgia, serif", color="#1a1a2e"),
                x=0.5,
                xanchor="center",
                y=0.97,
                yanchor="top",
            ),
            scene=dict(
                xaxis=dict(
                    title="",
                    showgrid=True,
                    gridcolor="rgba(200,200,200,0.3)",
                    zeroline=False,
                    showticklabels=False,
                    showbackground=False,
                    dtick=30,
                ),
                yaxis=dict(
                    title="",
                    showgrid=True,
                    gridcolor="rgba(200,200,200,0.3)",
                    zeroline=False,
                    showticklabels=False,
                    showbackground=False,
                    dtick=30,
                ),
                zaxis=dict(
                    title="Pressure (hPa)",
                    autorange="reversed",
                    type="log",
                    showgrid=True,
                    gridcolor="rgba(200,200,200,0.3)",
                    showbackground=False,
                    title_font=dict(size=11),
                ),
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
                bgcolor="rgba(0,0,0,0)",
                domain=dict(x=[0.0, 0.95], y=[0.08, 1.0]),
            ),
            paper_bgcolor="white",
            plot_bgcolor="rgba(0,0,0,0)",
            updatemenus=[
                dict(
                    type="buttons",
                    direction="left",
                    showactive=True,
                    x=0.05,
                    y=0.02,
                    xanchor="left",
                    yanchor="bottom",
                    pad=dict(r=10, t=0),
                    font=dict(size=11),
                    buttons=[
                        dict(label="▶ Play", method="skip", args=[None]),
                        dict(label="⏸ Pause", method="skip", args=[None]),
                        dict(label="🔁 Loop", method="skip", args=[None]),
                    ],
                ),
                dict(
                    type="dropdown",
                    direction="up",
                    showactive=True,
                    active=8,  # 1x default
                    x=0.93,
                    y=0.02,
                    xanchor="right",
                    yanchor="bottom",
                    pad=dict(r=0, t=0),
                    font=dict(size=11),
                    bgcolor="rgba(255,255,255,0.92)",
                    bordercolor="rgba(180,180,180,0.75)",
                    buttons=[
                        dict(label=f"⏱ {s:g}×", method="skip", args=[None])
                        for s in [3, 2.75, 2.5, 2.25, 2, 1.75, 1.5, 1.25, 1, 0.75, 0.5, 0.25]
                    ],
                ),
            ],
            sliders=[
                dict(
                    active=0,
                    currentvalue=dict(
                        prefix="",
                        font=dict(size=12, color="#333"),
                        xanchor="center",
                    ),
                    pad=dict(t=15, b=20),
                    x=0.08,
                    len=0.85,
                    xanchor="left",
                    y=0.02,
                    yanchor="top",
                    font=dict(size=12),
                    steps=slider_steps,
                )
            ],
            margin=dict(l=0, r=0, t=60, b=50),
        ),
    )

    # ============================================================
    # PART F: Save to HTML (and optional pure Plotly JSON)
    # ============================================================

    resize_script = """
(function() {
  var gd = document.getElementById('{plot_id}');
  var container = gd.parentElement;

  document.body.style.margin = '0';
  document.body.style.padding = '0';
  document.body.style.overflow = 'hidden';
  document.body.style.background = 'white';
  container.style.width = '100vw';
  container.style.height = '100vh';

  function resize() {
    Plotly.relayout(gd, { width: window.innerWidth, height: window.innerHeight });
  }

  window.addEventListener('resize', resize);
  setTimeout(resize, 100);

  // Unified Play / Pause / Loop + Speed Multiplier (0.25x to 3x) controller
  var baseFrameDur = 600;
  var baseTransDur = 250;
  var playTimer = null;
  window.playbackMode = 'idle'; // 'idle' | 'play' | 'loop'
  window.isLooping = false;
  window.playbackSpeed = 1;
  window.loopCurrentIndex = 0;

  function getSteps() {
    return (gd.layout && gd.layout.sliders && gd.layout.sliders[0] && gd.layout.sliders[0].steps) || [];
  }

  function getDurations() {
    var spd = window.playbackSpeed || 1;
    var fDur = Math.max(40, Math.round(baseFrameDur / spd));
    var tDur = Math.max(0, Math.min(fDur - 15, Math.round(baseTransDur / spd)));
    return { frame: fDur, transition: tDur };
  }

  function stopPlayback() {
    window.playbackMode = 'idle';
    window.isLooping = false;
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
    }
  }

  function stepAnimation() {
    var steps = getSteps();
    if (!steps.length || window.playbackMode === 'idle') {
      stopPlayback();
      return;
    }
    var nextIdx = window.loopCurrentIndex + 1;
    if (nextIdx >= steps.length) {
      if (window.playbackMode === 'loop') {
        nextIdx = 0;
      } else {
        stopPlayback();
        return;
      }
    }
    window.loopCurrentIndex = nextIdx;
    var nextFrame = steps[nextIdx].args[0][0];
    var durs = getDurations();
    Plotly.animate(gd, [nextFrame], {
      mode: 'immediate',
      transition: { duration: durs.transition },
      frame: { duration: durs.frame, redraw: true }
    });
  }

  function startPlayback(mode) {
    var steps = getSteps();
    if (!steps.length) return;
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
    }
    window.playbackMode = mode;
    window.isLooping = (mode === 'loop');
    if (mode === 'play' && window.loopCurrentIndex >= steps.length - 1) {
      window.loopCurrentIndex = 0;
      var durs0 = getDurations();
      Plotly.animate(gd, [steps[0].args[0][0]], {
        mode: 'immediate',
        transition: { duration: 0 },
        frame: { duration: durs0.frame, redraw: true }
      });
    }
    var durs = getDurations();
    playTimer = setInterval(stepAnimation, durs.frame);
  }

  gd.on('plotly_sliderchange', function(e) {
    var steps = getSteps();
    for (var i = 0; i < steps.length; i++) {
      if (steps[i].args && steps[i].args[0] && steps[i].args[0][0] === e.step.value) {
        window.loopCurrentIndex = i;
        break;
      }
    }
  });

  function handleControlLabel(rawLabel) {
    var text = String(rawLabel || '').trim();
    if (!text) return;

    var speedMatch = text.match(/([0-9]+(?:\\.[0-9]+)?)\\s*[×x]/i);
    if (speedMatch) {
      var parsed = parseFloat(speedMatch[1]);
      if (Number.isFinite(parsed) && parsed > 0) {
        window.playbackSpeed = parsed;
        if (window.playbackMode !== 'idle') {
          startPlayback(window.playbackMode);
        }
      }
      return;
    }

    if (text.indexOf('Loop') !== -1) {
      startPlayback('loop');
    } else if (text.indexOf('Play') !== -1) {
      startPlayback('play');
    } else if (text.indexOf('Pause') !== -1) {
      stopPlayback();
    }
  }

  gd.on('plotly_buttonclicked', function(e) {
    if (e && e.button && e.button.label) {
      handleControlLabel(e.button.label);
    }
  });
})();
"""

    print(f"\nSaving HTML to: {output_html}")
    pio.write_html(
        fig,
        file=output_html,
        include_plotlyjs=include_plotlyjs,
        full_html=True,
        auto_open=False,
        auto_play=False,
        post_script=resize_script,
        config={"responsive": True},
    )

    if args.json_out:
        print(f"Saving Plotly JSON to: {args.json_out}")
        fig.write_json(args.json_out)

    size_mb = os.path.getsize(output_html) / 1e6
    print(f"\n{'=' * 50}")
    print(f"✓ HTML saved: {size_mb:.1f} MB")
    print(f"✓ Day 0: {day0}")
    print(f"✓ Frames: {len(frames)}")
    print(f"✓ Color range: [{global_min:.0f}, {global_max:.0f}] m")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
