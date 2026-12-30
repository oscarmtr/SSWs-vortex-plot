#!/usr/bin/env python3
"""
3D Polar Vortex — Potential Vorticity (PV) Isosurface 3D Animation
==================================================================
Generates an interactive 3D Plotly animation of Northern Hemisphere
Lait-scaled Potential Vorticity (PV) isosurfaces on isentropic levels
(theta in K) during a Sudden Stratospheric Warming (SSW) event.

You can configure parameters either by editing the DEFAULT CONFIGURATION
block below OR by passing command-line flags (run with `--help` for all
options).

Example (CLI flags — no need to edit the file):
    python scripts/pv/3d_SSWvortex_plev_pv_lait_1yr.py \\
        --pv-file path/to/era5.pv.theta.YYYY.nc \\
        --u-file path/to/era5.u.10hPa.day.nc \\
        --date-start 2020-12-01 --date-end 2021-03-31 \\
        --event "SSW 2020-2021" \\
        --output events/3d.pv.lait_scaling.ssw.2020.2021.html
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
# PV_NC_FILE: Daily or sub-daily potential vorticity on isentropic levels (theta in K).
# U_NC_FILE:  Daily zonal wind (u) at 10 hPa (major SSW) or 1 hPa (minor SSW).
PV_NC_FILE = "path/to/your/era5.pv.theta.YYYY.nc"
U_NC_FILE = "path/to/your/era5.u.10hPa.day.nc"

# Output HTML file name (move to events/ once generated)
OUTPUT_HTML = "3d.pv.lait_scaling.ssw.YYYY.YYYY.html"

# Search period for Day 0 (the event onset date)
# Day 0 is defined as the first day with MIN_CONSECUTIVE_DAYS of u < 0 at LAT_REF.
DATE_START = "YYYY-MM-DD"
DATE_END = "YYYY-MM-DD"
LAT_REF = 60.0
MIN_CONSECUTIVE_DAYS = 10

# Animation window (days relative to Day 0)
DAYS_BEFORE = 6
DAYS_AFTER = 20

# Time step & animation playback
# 300 ms per 12h frame = 600 ms per simulated day (matches daily GHT playback speed)
FRAME_STEP_HOURS = 12        # 24 = daily, 12 = 12-hourly, 6 = 6-hourly (depends on NetCDF resolution)
FRAME_DURATION_MS = 300      # Milliseconds per frame during playback (600 ms / simulated day)
TRANSITION_DURATION_MS = 100 # Smooth transition duration between frames (ms)

# Lait (1994) vertical scaling of Potential Vorticity
# ERA5 PV comes in SI units (K m^2 kg^-1 s^-1); 1 PVU = 1e-6 K m^2 kg^-1 s^-1.
PV_SCALE = 1e6      # Use 1e6 for ERA5 SI units, or 1.0 if already in PVU
THETA_REF = 475.0   # Reference potential temperature (K)
LAIT_EXP = -4.5     # Standard Lait (1994) scaling exponent

# Isosurfaces (Scaled PVU, comparable to PVU at THETA_REF = 475 K)
# All 3 levels appear in the legend; only DEFAULT_VISIBLE_ISO starts enabled on load.
ISO_VALUES = [20, 30, 40]
DEFAULT_VISIBLE_ISO = [30]
ISO_ALPHA = 1.0
ISO_COLORS = ["#7bccc4", "#43a2ca", "#0868ac", "#08306b"]

# Isentropic level range (K)
THETA_MIN = 400
THETA_MAX = 1200

# Minimum Northern Hemisphere latitude (0.0 = full Northern Hemisphere)
LAT_MIN_NH = 0.0

# Cartesian grid resolution for 3D isosurface rendering
NX, NY, NZ = 70, 70, 10

# Plotly.js bundling: True makes every HTML 100% self-contained (offline & file://)
INCLUDE_PLOTLYJS = True

# Event title displayed in the plot header
EVENT_NAME = "SSW YYYY-YYYY"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate a 3D Plotly animation of Lait-scaled Potential Vorticity (PV) isosurfaces for an SSW event."
    )
    parser.add_argument("--pv-file", default=PV_NC_FILE, help="Path to isentropic potential vorticity (pv) NetCDF file")
    parser.add_argument("--u-file", default=U_NC_FILE, help="Path to daily zonal wind (u) NetCDF file")
    parser.add_argument("-o", "--output", default=OUTPUT_HTML, help="Output HTML file path")
    parser.add_argument("--json-out", default=None, help="Optional path to also export pure Plotly JSON (fig.write_json)")
    parser.add_argument("--date-start", default=DATE_START, help="Start of Day 0 search window (YYYY-MM-DD)")
    parser.add_argument("--date-end", default=DATE_END, help="End of Day 0 search window (YYYY-MM-DD)")
    parser.add_argument("--days-before", type=int, default=DAYS_BEFORE, help="Days before Day 0 to include (default: %(default)s)")
    parser.add_argument("--days-after", type=int, default=DAYS_AFTER, help="Days after Day 0 to include (default: %(default)s)")
    parser.add_argument("--lat-ref", type=float, default=LAT_REF, help="Reference latitude in deg N for Day 0 detection (default: %(default)s)")
    parser.add_argument("--min-days", type=int, default=MIN_CONSECUTIVE_DAYS, help="Minimum consecutive days with u < 0 (default: %(default)s)")
    parser.add_argument("--frame-step-hours", type=int, default=FRAME_STEP_HOURS, help="Hours between frames (default: %(default)s)")
    parser.add_argument("--frame-duration-ms", type=int, default=FRAME_DURATION_MS, help="Playback duration per frame in ms (default: %(default)s)")
    parser.add_argument("--transition-duration-ms", type=int, default=TRANSITION_DURATION_MS, help="Transition duration in ms (default: %(default)s)")
    parser.add_argument("--pv-scale", type=float, default=PV_SCALE, help="Multiplier to convert PV to PVU (default: %(default)s)")
    parser.add_argument("--theta-ref", type=float, default=THETA_REF, help="Lait reference potential temperature in K (default: %(default)s)")
    parser.add_argument("--lait-exp", type=float, default=LAIT_EXP, help="Lait scaling exponent (default: %(default)s)")
    parser.add_argument("--iso-values", type=float, nargs="+", default=ISO_VALUES, help="PV isosurface levels in scaled PVU (default: 20 30 40)")
    parser.add_argument("--default-iso", type=float, nargs="+", default=DEFAULT_VISIBLE_ISO, help="Isosurface level(s) visible on initial load (default: 30)")
    parser.add_argument("--theta-min", type=float, default=THETA_MIN, help="Minimum isentropic level in K (default: %(default)s)")
    parser.add_argument("--theta-max", type=float, default=THETA_MAX, help="Maximum isentropic level in K (default: %(default)s)")
    parser.add_argument("--lat-min-nh", type=float, default=LAT_MIN_NH, help="Minimum NH latitude in deg N (default: %(default)s)")
    parser.add_argument("--nx", type=int, default=NX, help="Cartesian X grid points (default: %(default)s)")
    parser.add_argument("--ny", type=int, default=NY, help="Cartesian Y grid points (default: %(default)s)")
    parser.add_argument("--nz", type=int, default=NZ, help="Vertical grid points (default: %(default)s)")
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

    pv_nc_file = args.pv_file
    u_nc_file = args.u_file
    output_html = args.output
    date_start = args.date_start
    date_end = args.date_end
    lat_ref = args.lat_ref
    min_days = args.min_days
    days_before = args.days_before
    days_after = args.days_after
    frame_step_hours = args.frame_step_hours
    frame_duration_ms = args.frame_duration_ms
    transition_duration_ms = args.transition_duration_ms
    pv_scale = args.pv_scale
    theta_ref = args.theta_ref
    lait_exp = args.lait_exp
    iso_values = [int(v) if float(v).is_integer() else v for v in args.iso_values]
    default_visible_iso = [int(v) if float(v).is_integer() else v for v in args.default_iso]
    theta_min = args.theta_min
    theta_max = args.theta_max
    lat_min_nh = args.lat_min_nh
    nx, ny, nz = args.nx, args.ny, args.nz
    event_name = args.event
    include_plotlyjs = True if args.plotlyjs == "inline" else "cdn"

    # ============================================================
    # PART A: Detect Day 0 (first day with consecutive days u < 0)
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

    mask_period = (u_series.index >= date_start) & (u_series.index <= date_end)
    u_period = u_series[mask_period]

    day0 = None
    for i in range(len(u_period) - min_days + 1):
        if (u_period.iloc[i : i + min_days] < 0).all():
            day0 = u_period.index[i].date()
            break

    if day0 is None:
        raise ValueError(
            f"Could not find {min_days} consecutive days with u < 0 in the period {date_start} - {date_end}"
        )

    print(f"✓ Day 0 detected: {day0}")
    ds_u.close()

    selected_dates = pd.date_range(
        start=day0 - timedelta(days=days_before),
        end=day0 + timedelta(days=days_after),
        freq=f"{frame_step_hours}h",
    )
    print(f"✓ Selected timestamps: {selected_dates[0]} → {selected_dates[-1]} ({len(selected_dates)} frames)")

    # ============================================================
    # PART B: Load Potential Vorticity on isentropic levels
    # ============================================================

    print("\nLoading potential vorticity file (lazy)...")
    ds_pv = xr.open_dataset(pv_nc_file)

    pv_var = next((v for v in ["pv", "PV", "ertel_pv", "q"] if v in ds_pv), list(ds_pv.data_vars)[0])
    lat_dim = next((d for d in ["lat", "latitude"] if d in ds_pv.dims), None)
    lon_dim = next((d for d in ["lon", "longitude"] if d in ds_pv.dims), None)
    lev_dim = next((d for d in ["lev", "level", "theta", "plev", "isentropic_level"] if d in ds_pv.dims), None)
    time_dim = next((d for d in ["time", "valid_time"] if d in ds_pv.dims), None)

    if None in (lat_dim, lon_dim, lev_dim, time_dim):
        print(f"  Available dimensions: {list(ds_pv.dims)}")
        raise ValueError("Could not auto-detect all dimensions. Check coordinate names in the NetCDF file.")

    pv_data = ds_pv[pv_var]

    # Detect vertical coordinate units (Pa vs K)
    levels_raw = pv_data[lev_dim].values
    if levels_raw.max() > 2000:
        print("  Detected levels > 2000 (assuming Pa -> converting to hPa)...")
        levels_k = levels_raw / 100.0
        pv_data = pv_data.assign_coords({lev_dim: levels_k})
        z_axis_label = "Pressure (hPa)"
        z_axis_reversed = True
        z_log = True
    else:
        levels_k = levels_raw
        z_axis_label = "Potential Temperature θ (K)"
        z_axis_reversed = False
        z_log = False

    # Filter isentropic range and Northern Hemisphere
    lev_mask = (levels_k >= theta_min) & (levels_k <= theta_max)
    levels_sel = levels_k[lev_mask]

    lats_all = pv_data[lat_dim].values
    lat_mask = lats_all >= lat_min_nh
    lats_nh = lats_all[lat_mask]
    lons = pv_data[lon_dim].values

    print(f"✓ PV variable: '{pv_var}'")
    print(f"✓ Selected levels ({len(levels_sel)}): {levels_sel[0]:.0f}–{levels_sel[-1]:.0f} K")
    print(f"✓ Source grid: {len(lons)} lon × {len(lats_nh)} lat")

    print("Selecting animation timestamps...")
    pv_sel = pv_data.sel(
        {
            time_dim: selected_dates,
            lev_dim: levels_sel,
            lat_dim: lats_nh if lats_all[0] < lats_all[-1] else lats_nh[::-1],
        },
        method="nearest",
    )

    # Spatial downsampling to keep output HTML size manageable (~2.5 deg)
    n_lons_total = len(pv_sel[lon_dim])
    stride = max(1, n_lons_total // 144)
    if stride > 1:
        print(f"Applying spatial downsampling (stride={stride}) to reduce HTML size...")
        pv_sel = pv_sel.isel({lat_dim: slice(None, None, stride), lon_dim: slice(None, None, stride)})
        lats_nh = pv_sel[lat_dim].values
        lons = pv_sel[lon_dim].values

    # Append cyclic longitude point to prevent a seam along the prime meridian
    delta_lon = lons[1] - lons[0]
    pv_cyclic = pv_sel.isel({lon_dim: 0}).copy()
    pv_cyclic[lon_dim] = lons[-1] + delta_lon
    pv_sel = xr.concat([pv_sel, pv_cyclic], dim=lon_dim)
    lons = pv_sel[lon_dim].values

    print("Loading selected data into RAM...")
    pv_sel = pv_sel.load() * pv_scale  # -> PVU
    ds_pv.close()
    print(f"✓ Array loaded: {pv_sel.shape} — {pv_sel.nbytes / 1e6:.1f} MB")

    # ============================================================
    # PART C: Regular Cartesian interpolation for go.Isosurface
    # ============================================================

    print("\nInterpolating to regular Cartesian grid (for Isosurface)...")
    r_max = 90.0 - lat_min_nh

    x_cart = np.linspace(-r_max, r_max, nx)
    y_cart = np.linspace(-r_max, r_max, ny)

    x_grid, y_grid = np.meshgrid(x_cart, y_cart)
    r_grid = np.sqrt(x_grid**2 + y_grid**2)

    lon_grid = np.degrees(np.arctan2(y_grid, x_grid))
    if lons.min() >= 0:
        lon_grid = lon_grid % 360

    lat_grid = 90.0 - r_grid

    lon_xr = xr.DataArray(lon_grid, dims=("y", "x"), coords={"y": y_cart, "x": x_cart})
    lat_xr = xr.DataArray(lat_grid, dims=("y", "x"), coords={"y": y_cart, "x": x_cart})

    z_cart = np.linspace(levels_sel[0], levels_sel[-1], nz)

    print("  Interpolating horizontally and vertically with xarray...")
    pv_sel_cart = pv_sel.interp({lat_dim: lat_xr, lon_dim: lon_xr, lev_dim: z_cart}, method="linear")
    levels_sel = z_cart

    disk_mask = xr.DataArray(r_grid <= r_max, dims=("y", "x"), coords={"y": y_cart, "x": x_cart})
    pv_sel_cart = pv_sel_cart.where(disk_mask, 0).fillna(0)

    # ============================================================
    # PART D: Lait (1994) vertical scaling
    # ============================================================

    print(f"\nApplying Lait scaling (Ref: {theta_ref} K, Exp: {lait_exp})...")
    lait_factor = (levels_sel / theta_ref) ** lait_exp

    dims_ordered = [time_dim, lev_dim, "y", "x"]
    pv_np = pv_sel_cart.transpose(*dims_ordered).values  # (ntime, nlev, ny, nx)
    pv_norm = (pv_np * lait_factor[None, :, None, None]).astype(np.float32)

    print(f"✓ Lait-scaled PV range: [{np.nanmin(pv_norm):.2f}, {np.nanmax(pv_norm):.2f}] Scaled PVU")

    print("\nPreparing flattened 3D grid for go.Isosurface (float32)...")
    lev_3d = np.broadcast_to(levels_sel[:, None, None], (len(levels_sel), ny, nx))
    x_3d = np.broadcast_to(x_cart[None, None, :], (len(levels_sel), ny, nx))
    y_3d = np.broadcast_to(y_cart[None, :, None], (len(levels_sel), ny, nx))

    x_flat = np.ascontiguousarray(x_3d.ravel(), dtype=np.float32)
    y_flat = np.ascontiguousarray(y_3d.ravel(), dtype=np.float32)
    lev_flat = np.ascontiguousarray(lev_3d.ravel(), dtype=np.float32)

    # ============================================================
    # PART E: Coastline outlines in polar coordinates
    # ============================================================

    print("\nGenerating coastline outlines...")
    try:
        coastlines = cfeature.COASTLINE.geometries()
        xc, yc, zc = [], [], []
        for geom in coastlines:
            segs = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
            for seg in segs:
                coords = np.array(list(seg.coords))
                lat_c, lon_c = coords[:, 1], coords[:, 0]
                nh = lat_c >= lat_min_nh
                if nh.sum() < 2:
                    continue
                r_c = 90.0 - lat_c[nh]
                x_c = r_c * np.cos(np.deg2rad(lon_c[nh]))
                y_c = r_c * np.sin(np.deg2rad(lon_c[nh]))

                # Place coastlines near winter Arctic surface potential temperature (~270 K)
                z_coast = 270.0
                xc.extend(x_c.tolist() + [None])
                yc.extend(y_c.tolist() + [None])
                zc.extend([z_coast] * len(x_c) + [None])
    except Exception:
        xc, yc, zc = [], [], []

    coast_trace = go.Scatter3d(
        x=xc,
        y=yc,
        z=zc,
        mode="lines",
        line=dict(color="rgba(20,20,20,0.7)"),
        name="Coastlines",
        showlegend=False,
    )

    # ============================================================
    # PART F: Generate animation frames
    # ============================================================

    iso_colors = [ISO_COLORS[i % len(ISO_COLORS)] for i in range(len(iso_values))]

    def make_pv_frame(date_idx: int, is_frame: bool = False):
        date = selected_dates[date_idx]
        diff_total_days = (date - pd.Timestamp(day0)).total_seconds() / 86400.0
        diff_text = f"+{diff_total_days:g}" if diff_total_days > 0 else f"{diff_total_days:g}"

        val_flat = pv_norm[date_idx].ravel()
        traces = []

        for iso_val, color in zip(iso_values, iso_colors):
            if not is_frame:
                traces.append(
                    go.Isosurface(
                        x=x_flat,
                        y=y_flat,
                        z=lev_flat,
                        value=val_flat,
                        isomin=iso_val,
                        isomax=iso_val,
                        surface_count=1,
                        colorscale=[[0, color], [1, color]],
                        showscale=False,
                        opacity=ISO_ALPHA,
                        visible=(True if iso_val in default_visible_iso else "legendonly"),
                        caps=dict(x_show=False, y_show=False, z_show=False),
                        name=f"{iso_val} PVU",
                        showlegend=(date_idx == 0),
                        lighting=dict(
                            ambient=0.7,
                            diffuse=0.9,
                            specular=0.2,
                            roughness=0.5,
                            fresnel=0.2,
                        ),
                        lightposition=dict(x=100, y=200, z=0),
                    )
                )
            else:
                # Reuse fixed x, y, z coordinates and user legend visibility from initial traces
                traces.append(
                    go.Isosurface(
                        value=val_flat,
                        isomin=iso_val,
                        isomax=iso_val,
                        surface_count=1,
                        showscale=False,
                    )
                )

        return traces, diff_text

    print("\nGenerating animation frames...")
    init_traces, init_diff = make_pv_frame(0, is_frame=False)

    title_prefix = f"{event_name} — PV isosurface"
    iso_trace_indices = list(range(len(iso_values)))
    frames = []
    for i, date in enumerate(selected_dates):
        traces, diff_text = make_pv_frame(i, is_frame=True)
        frames.append(
            go.Frame(
                name=str(date),
                data=traces,
                traces=iso_trace_indices,
                layout=go.Layout(
                    title=dict(
                        text=(
                            f"{title_prefix}"
                            f"<br><span style='font-size:14px'>"
                            f"Day: {diff_text}</span>"
                        )
                    )
                ),
            )
        )
        print(f"  Frame {i + 1}/{len(selected_dates)} ✓", end="\r")

    print(f"\n✓ {len(frames)} frames generated")

    # ============================================================
    # PART G: Build final Plotly figure
    # ============================================================

    print("\nBuilding Plotly figure...")

    slider_steps = [
        dict(
            label=d.strftime("%Y-%m-%d %H:%M"),
            method="animate",
            args=[
                [str(d)],
                dict(
                    mode="immediate",
                    frame=dict(duration=frame_duration_ms, redraw=True),
                    transition=dict(duration=transition_duration_ms),
                ),
            ],
        )
        for d in selected_dates
    ]

    fig = go.Figure(
        data=init_traces + [coast_trace],
        frames=frames,
        layout=go.Layout(
            title=dict(
                text=(
                    f"{title_prefix}"
                    f"<br><span style='font-size:14px'>"
                    f"Day: {init_diff}</span>"
                ),
                font=dict(size=16, family="Georgia, serif", color="#1a1a2e"),
                x=0.5,
                xanchor="center",
                y=0.97,
                yanchor="top",
            ),
            scene=dict(
                aspectmode="manual",
                aspectratio=dict(x=1.23, y=1.23, z=0.66),
                xaxis=dict(
                    title="",
                    showgrid=True,
                    gridcolor="rgba(180,180,180,0.2)",
                    zeroline=False,
                    showticklabels=False,
                    showbackground=False,
                    range=[-r_max, r_max],
                ),
                yaxis=dict(
                    title="",
                    showgrid=True,
                    gridcolor="rgba(180,180,180,0.2)",
                    zeroline=False,
                    showticklabels=False,
                    showbackground=False,
                    range=[-r_max, r_max],
                ),
                zaxis=dict(
                    title=z_axis_label,
                    autorange="reversed" if z_axis_reversed else True,
                    type="log" if z_log else "linear",
                    showgrid=True,
                    gridcolor="rgba(180,180,180,0.3)",
                    showbackground=False,
                    title_font=dict(size=11),
                ),
                camera=dict(
                    eye=dict(x=1.4, y=1.4, z=1.0),
                    up=dict(x=0, y=0, z=1),
                ),
                domain=dict(x=[0.0, 0.93], y=[0.08, 1.0]),
            ),
            legend=dict(
                x=0.01,
                y=0.98,
                bgcolor="rgba(255,255,255,0.7)",
                bordercolor="rgba(100,100,100,0.3)",
                borderwidth=1,
                font=dict(size=12),
                title=dict(text="PV isosurfaces", font=dict(size=12)),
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
                    font=dict(size=11),
                    steps=slider_steps,
                )
            ],
            margin=dict(l=0, r=0, t=65, b=55),
        ),
    )

    # ============================================================
    # PART H: Save to HTML (and optional pure Plotly JSON)
    # ============================================================

    resize_script = (
        """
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
  var baseFrameDur = __BASE_FRAME_DUR__;
  var baseTransDur = __BASE_TRANS_DUR__;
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
        .replace("__BASE_FRAME_DUR__", str(frame_duration_ms))
        .replace("__BASE_TRANS_DUR__", str(transition_duration_ms))
    )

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
    print(f"\n{'=' * 55}")
    print(f"✓ HTML saved: {size_mb:.1f} MB")
    print(f"✓ Day 0: {day0}")
    print(f"✓ Frames: {len(frames)}")
    print(f"✓ Isosurfaces (Scaled PVU): {iso_values}")
    print(f"✓ Isentropic levels: {levels_sel[0]:.0f}–{levels_sel[-1]:.0f} K")
    print(f"{'=' * 55}")


if __name__ == "__main__":
    main()
