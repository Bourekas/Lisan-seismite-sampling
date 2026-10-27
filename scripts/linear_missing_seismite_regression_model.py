from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Run the missing-seismite regression and export weights.")
parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "outcrop_data_files")
parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "linear_regression")
parser.add_argument("--no-show", action="store_true", help="Run without opening plot windows.")
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if args.no_show:
    import matplotlib
    matplotlib.use("Agg")

import stratigraphic_boxcar_plotting as op
import os
import numpy as np
import math
import re
import matplotlib.pyplot as plt

"""
Lamina-based seismite statistics per outcrop
============================================

Goal
----
Work entirely in **lamina units** so that model and observations are
directly comparable, but also provide a secondary axis that shows
"seismite-equivalent" counts for intuition.

Key quantities per outcrop
--------------------------

1. Total lamina count in the log:
   M = Σ_i t_i(cm) * ρ_i(lamina/cm)
      → units: [cm] * [lamina/cm] = [lamina]

2. Expected number of *hit lamina* from the horizontal model:
   μ_s = p * M
   where p = P_HIT. Units: [dimensionless] * [lamina] = [lamina].

3. Observed number of **deformed lamina** in the vertical log:

   We treat each deformation layer (seismite) j with thickness t_j(cm)
   and lamina density ρ_j (lamina/cm). Then:

       N_L_obs = Σ_{j in seismite layers} t_j(cm) * ρ_j(lamina/cm)
               = [lamina]

   ρ_j is chosen as:
     - if the layer has a valid L_lamina_per_cm → use it,
     - otherwise, take the mean of lamina densities from immediately
       adjacent layers (above/below),
     - if still missing → use the global mean mld.

4. Missed lamina:
   N_miss = μ_s - N_L_obs   [lamina]

Secondary "seismite-equivalent" axis
------------------------------------
We also estimate a *global* mean lamina-per-seismite:

   λ_global = (Σ N_L_obs) / (Σ N_seismite_obs)

over all outcrops where N_L_obs > 0 and N_seismite_obs > 0.

Then we define seismite-equivalent counts:

   N_seis_eq = N_lamina / λ_global

and plot N_L_obs / λ_global as a semi-transparent bar plot on a 
secondary y-axis on the right.

Error model (simplified)
------------------------
- thickness uncertainty per layer: σ_t_cm ≈ 1 cm
- lamina-density uncertainty per layer: σ_ρ ≈ std of all lamina densities (mls_std)
- p uncertainty: σ_p = 0.16

For each outcrop:

M = Σ_i t_i ρ_i
σ_M² = Σ_i [ ρ_i² σ_t² + t_i² σ_ρ² ]

μ_s = p M
σ_μ² = p² σ_M² + M² σ_p²

N_L_obs = Σ_j t_j ρ_j (seismite layers only)
σ_{N_L}² = Σ_j [ ρ_j² σ_t² + t_j² σ_ρ² ]

N_miss = μ_s - N_L_obs
σ_{N_miss}² = σ_μ² + σ_{N_L}²
"""


# ============================================================
#  0. Helper: lamina density with neighbor fallback
# ============================================================

def get_rho_with_neighbors(trace, idx, mld, mls_std):
    """
    Returns an effective lamina density ρ_eff for layer `idx` in `trace`
    in units of [lamina/cm].

    Rule:
    -----
    1. If this layer has a valid L_lamina_per_cm → use it.
    2. Otherwise, look at neighbors (idx-1, idx+1); collect any valid
       lamina densities and use their mean.
    3. If none exist → fall back to global mean mld.

    Parameters
    ----------
    trace : list of dict
        Outcrop layers as returned by op.table_to_directory.
    idx : int
        Index of the current layer in trace.
    mld : float
        Global mean lamina density [lamina/cm].
    mls_std : float
        Global std of lamina density [lamina/cm] (not used directly here,
        but passed for consistency/future refinements).

    Returns
    -------
    rho_eff : float
        Effective lamina density [lamina/cm].
    """
    # 1. try this layer
    this = trace[idx].get("L_lamina_per_cm")
    try:
        rho = float(this)
        if np.isfinite(rho) and rho > 0:
            return rho
    except (TypeError, ValueError):
        pass

    # 2. try neighbors
    neighbor_vals = []
    for j in (idx - 1, idx + 1):
        if 0 <= j < len(trace):
            neigh = trace[j].get("L_lamina_per_cm")
            try:
                rj = float(neigh)
            except (TypeError, ValueError):
                continue
            if np.isfinite(rj) and rj > 0:
                neighbor_vals.append(rj)

    if neighbor_vals:
        return float(np.mean(neighbor_vals))

    # 3. fallback: global mean
    return mld


# ============================================================
#  1. Load outcrops and compute global lamina-density stats
# ============================================================

data_dir = str(args.data_dir)

files = [
    os.path.join(data_dir, fn)
    for fn in os.listdir(data_dir)
    if fn.lower().endswith(".csv")
]

# each element of data is a list of layer-dicts for one outcrop
data = [op.table_to_directory(fn) for fn in files]

lamina_rho = []
filtered_traces = []   # traces excluding outcrop 14

for trace in data:
    if not trace:
        continue

    oc_num = trace[0].get("outcrop_number")
    try:
        oc_num_int = int(str(oc_num))
    except (TypeError, ValueError):
        oc_num_int = None

    # skip Outcrop 14 #################################################################################### skip whatever i need
    if oc_num_int == 14: #or oc_num == 'ICDP-5017':
        continue

    filtered_traces.append(trace)

    # collect lamina densities, skipping bad / nan values
    for layer in trace:
        val = layer.get("L_lamina_per_cm")
        if val is None:
            continue
        try:
            v = float(val)
        except ValueError:
            continue
        if not np.isfinite(v) or v <= 0:
            continue
        lamina_rho.append(v)

lamina_rho = np.array(lamina_rho, dtype=float)
lamina_rho = lamina_rho[np.isfinite(lamina_rho)]
mld = np.mean(lamina_rho)       # global mean lamina density [lamina/cm]
mls_std = np.std(lamina_rho)    # global std  [lamina/cm]

print(f"Global mean lamina density mld = {mld:.2f} lamina/cm, std = {mls_std:.2f}")


# ============================================================
#  2. Distance from mid-lake (for x-axis)
# ============================================================

lat0 =  31.490547#31.315833   # N ########################3 trying the direction of the paleowavefront
lon0 = 35.573327#35.421227   # E

def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points on Earth (km)."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2 +
         math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def parse_lat_lon(coord_str):
    """Parse 'Coordinates' string into (lat, lon) in degrees."""
    if coord_str is None:
        raise ValueError("No coordinate string found")
    nums = re.findall(r"[-+]?\d+\.?\d*", coord_str)
    if len(nums) < 2:
        raise ValueError(f"Could not parse lat/lon from: {coord_str!r}")
    lat = float(nums[0])
    lon = float(nums[1])
    return lat, lon

outcrop_dist_km = {}
for trace in filtered_traces:
    if not trace:
        continue
    oc_num = trace[0].get("outcrop_number")
    name = f"outcrop_{oc_num}"
    coord_str = trace[0].get("coordinates")
    lat, lon = parse_lat_lon(coord_str)
    d_km = haversine(lat0, lon0, lat, lon)
    outcrop_dist_km[name] = d_km

print("\nDistances from reference:")
for name, d in sorted(outcrop_dist_km.items(), key=lambda x: x[1]):
    print(f"{name}: {d:.2f} km from reference")


# ============================================================
#  3. Global φ(k), T(k) (kept for completeness)
# ============================================================

p = 0.38
sigma_p = 0.16

phi_vals = {1: 0.02, 2: 0.05, 3: 0.10, 4: 0.14}
phi_errs = {1: 0.03, 2: 0.06, 3: 0.10, 4: 0.11}

def phi(k):
    """Return (φ_k, σ_φ_k), dimensionless deformation fractions."""
    return phi_vals.get(k, 0.0), phi_errs.get(k, 0.0)

T_vals = {1: 0.03, 2: 0.04, 3: 0.10, 4: 0.10}
T_errs = {1: 0.03, 2: 0.04, 3: 0.11, 4: 0.15}

def T(k):
    """Return (T_k, σ_T_k), deformation thickness stats (dimensionless here)."""
    return T_vals.get(k, 0.0), T_errs.get(k, 0.0)

phi_sum = sum(phi_vals[k] for k in range(1, 5))
sigma_phi_sum = math.sqrt(sum(phi_errs[k]**2 for k in range(1, 5)))

print(f"\nphi_sum = {phi_sum:.3f}, sigma_phi_sum = {sigma_phi_sum:.3f} (not used directly now)")


# ============================================================
#  4. M and σ_M: total lamina per outcrop
# ============================================================

Ms = []
sigma_Ms = []
traces_for_M = []

sigma_t_cm = 1.0   # thickness error per layer [cm]

for trace in filtered_traces:
    M_trace = 0.0
    sigma_M_sq = 0.0
    used_any_layer = False

    for layer in trace:
        # thickness in cm: prefer 'thickness_cm', else 'thickness' in m
        t_cm = layer.get("thickness_cm")
        t_cm_val = None
        if t_cm is not None:
            try:
                t_cm_val = float(t_cm)
            except ValueError:
                t_cm_val = None

        if t_cm_val is None:
            t_m = layer.get("thickness")
            if t_m is None:
                continue
            try:
                t_cm_val = float(t_m) * 100.0
            except ValueError:
                continue

        if not np.isfinite(t_cm_val) or t_cm_val <= 0:
            continue

        # lamina density ρ_i [lamina/cm]; if missing → global mean
        rho_layer = layer.get("L_lamina_per_cm")
        try:
            rho_val = float(rho_layer)
        except (TypeError, ValueError):
            rho_val = mld
        if not np.isfinite(rho_val) or rho_val <= 0:
            rho_val = mld

        # add to M: [cm] * [lamina/cm] = [lamina]
        M_trace += t_cm_val * rho_val

        # error propagation:
        # σ_M² += (ρ_i σ_t)² + (t_i σ_ρ)²
        sigma_M_sq += (rho_val * sigma_t_cm)**2 + (t_cm_val * mls_std)**2

        used_any_layer = True

    if not used_any_layer:
        continue

    Ms.append(M_trace)
    sigma_Ms.append(math.sqrt(sigma_M_sq))
    traces_for_M.append(trace)

Ms = np.array(Ms, dtype=float)
sigma_Ms = np.array(sigma_Ms, dtype=float)

print("\nPer-outcrop M (lamina) and σ_M:")
for M, sM, trace in zip(Ms, sigma_Ms, traces_for_M):
    oc_num = trace[0].get("outcrop_number")
    print(f"Outcrop {oc_num}: M = {M:.1f} ± {sM:.1f} lamina")


# ============================================================
#  5. Observed deformed lamina & missed lamina
# ============================================================

misses = {}

for M, sigma_M, trace in zip(Ms, sigma_Ms, traces_for_M):
    oc_num = trace[0].get("outcrop_number")
    name = f"outcrop_{oc_num}"

    # ---------- total outcrop length (m) ----------
    length_m = 0.0
    for layer in trace:
        # thickness in cm: prefer 'thickness_cm', else 'thickness' in m
        t_cm = layer.get("thickness_cm")
        t_cm_val = None
        if t_cm is not None:
            try:
                t_cm_val = float(t_cm)
            except ValueError:
                t_cm_val = None

        if t_cm_val is None:
            t_m = layer.get("thickness")
            if t_m is None:
                continue
            try:
                t_cm_val = float(t_m) * 100.0
            except ValueError:
                continue

        if not np.isfinite(t_cm_val) or t_cm_val <= 0:
            continue

        length_m += t_cm_val / 100.0  # convert cm → m

    # 5a. Expected hit lamina from the model:
    mu_s_trace = M * p
    sigma_mu = math.sqrt((p**2) * (sigma_M**2) + (M**2) * (sigma_p**2))
    sigma_s_binom = math.sqrt(M * p * (1.0 - p))

    # 5b. Observed deformed lamina:
    N_L_obs = 0.0
    sigma_NL_sq = 0.0

    for idx, layer in enumerate(trace):
        if layer.get("name") != "Deformation layer":
            continue

        # thickness in cm
        t_cm = layer.get("thickness_cm")
        t_cm_val = None
        if t_cm is not None:
            try:
                t_cm_val = float(t_cm)
            except ValueError:
                t_cm_val = None

        if t_cm_val is None:
            t_m = layer.get("thickness")
            if t_m is None:
                continue
            try:
                t_cm_val = float(t_m) * 100.0
            except ValueError:
                continue

        if not np.isfinite(t_cm_val) or t_cm_val <= 0:
            continue

        # effective lamina density with neighbor fallback
        rho_eff = get_rho_with_neighbors(trace, idx, mld, mls_std)

        # contribution to observed deformed lamina:
        N_L_obs += t_cm_val * rho_eff

        # error on observed lamina from this layer
        sigma_NL_sq += (rho_eff * sigma_t_cm)**2 + (t_cm_val * mls_std)**2

    sigma_N_L_obs = math.sqrt(sigma_NL_sq)

    # 5c. Missed lamina:
    N_miss = mu_s_trace - N_L_obs
    sigma_nmiss = math.sqrt(sigma_mu**2 + sigma_N_L_obs**2)

    # 5d. Seismite structure count (for reference)
    signal = op.outcrop_to_boxcar(trace)
    seismites_segment_lists = [op.compute_segments(signal, k) for k in range(1, 5)]
    seismites_number = sum(len(seg_list) for seg_list in seismites_segment_lists)

    misses[name] = {
        'M_lamina': M,
        'sigma_M': sigma_M,
        'mu_s': mu_s_trace,
        'sigma_s': sigma_mu,
        'sigma_s_binom': sigma_s_binom,
        'N_L_lamina_obs': N_L_obs,
        'sigma_N_L_obs': sigma_N_L_obs,
        'N_miss': N_miss,
        'N_miss_std': sigma_nmiss,
        'seismite_number_obs': seismites_number,
        'length_m': length_m,   # <-- NEW: total outcrop thickness
    }

# ============================================================
#  6. Build arrays for plotting (lamina-based)
# ============================================================

common_names = [name for name in misses.keys() if name in outcrop_dist_km]
common_names = sorted(common_names, key=lambda nm: outcrop_dist_km[nm])

# distance (km) for info / tick labels
x_dist = np.array([outcrop_dist_km[name] for name in common_names], dtype=float)

# pull lamina-based quantities from dict
mu_s_vals      = np.array([misses[name]['mu_s']           for name in common_names], dtype=float)
mu_s_std       = np.array([misses[name]['sigma_s']        for name in common_names], dtype=float)
N_L_obs_arr    = np.array([misses[name]['N_L_lamina_obs'] for name in common_names], dtype=float)
N_L_std_arr    = np.array([misses[name]['sigma_N_L_obs']  for name in common_names], dtype=float)
N_miss_raw     = np.array([misses[name]['N_miss']         for name in common_names], dtype=float)
N_miss_std     = np.array([misses[name]['N_miss_std']     for name in common_names], dtype=float)
N_struct_obs_arr = np.array(
    [misses[name]['seismite_number_obs'] for name in common_names],
    dtype=float
)
length_m_arr   = np.array([misses[name]['length_m']       for name in common_names], dtype=float)

# for the curves, we plot |N_miss|
N_miss_plot = np.abs(N_miss_raw)

print("\nN_L_obs (lamina):", N_L_obs_arr)
print("N_miss (raw lamina):", N_miss_raw)
print("sigma_N_miss:", N_miss_std)


# ============================================================
#  7. Global lamina-per-seismite and seismite-equivalent axis
# ============================================================

mask_seis = (N_struct_obs_arr > 0) & (N_L_obs_arr > 0)
if np.any(mask_seis):
    lambda_global = N_L_obs_arr[mask_seis].sum() / N_struct_obs_arr[mask_seis].sum()
else:
    lambda_global = 1.0  # fallback

print(f"\nGlobal lamina-per-seismite λ_global ≈ {lambda_global:.2f} lamina/seismite")

Ns_eq_obs = N_L_obs_arr / lambda_global   # [seismites]


# ============================================================
#  8. Missing fraction (in lamina units)
# ============================================================

N_miss_raw = mu_s_vals - N_L_obs_arr

missing_ratio = np.full_like(N_miss_raw, np.nan, dtype=float)
valid = mu_s_vals > 0

# clamp at zero: if obs > expected, treat missing fraction as 0
missing_ratio[valid] = np.maximum(N_miss_raw[valid], 0.0) / mu_s_vals[valid]

missing_pct = 100.0 * missing_ratio

print("Missing fraction (% of expected):", missing_pct)

##################################################################################take DD in concideration when calculating global lamina per seismite - more accurate
# ============================================================
#  9. Plots:
#     - top: lamina + seismite-equivalent
#     - bottom: % missing vs distance + outcrop length
# ============================================================

fig, (ax, ax_pct) = plt.subplots(
    2, 1,
    figsize=(10, 8),
    gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.10}
)

x_pos = np.arange(len(common_names))

# ---------- TOP PANEL: lamina + seismite-equivalent ----------

# Observed deformed lamina – BLUE
ax.errorbar(
    x_pos, N_L_obs_arr, yerr=N_L_std_arr,
    fmt='^', capsize=4, color='blue',
    label='Observed deformed lamina $N_{L,\\mathrm{obs}}$'
)

# Expected hit lamina μ_s – GREEN
ax.errorbar(
    x_pos, mu_s_vals, yerr=mu_s_std,
    fmt='s', capsize=4, color='green',
    label='Expected hit lamina $\\mu_s$'
)

# Missed lamina – RED (absolute value for visibility)
ax.errorbar(
    x_pos, N_miss_plot, yerr=N_miss_std,
    fmt='o', capsize=4, color='red',
    label='Estimated missed lamina $N_{\\mathrm{miss}}$'
)

ax.set_ylabel("Counts (lamina)")
ax.grid(True, axis='y', alpha=0.3)

# we still need ticks for alignment, but hide them on the top panel
ax.set_xticks(x_pos)
ax.set_xticklabels([])           # no numbers under the top plot
ax.tick_params(axis='x', length=0)  # hide tick marks as well

# top x-axis of upper panel → outcrop IDs
ax_top = ax.twiny()
ax_top.set_xlim(ax.get_xlim())
ax_top.set_xticks(x_pos)
outcrop_labels = [name.split("_", 1)[1] for name in common_names]
ax_top.set_xticklabels(outcrop_labels)
ax_top.set_xlabel("Outcrop ID")

ax.set_title("Lamina-based seismite metrics vs distance from mid-lake")

# Right y-axis of upper panel: seismite-equivalent bars
ax2 = ax.twinx()
ymin, ymax = ax.get_ylim()
ax2.set_ylim(ymin / lambda_global, ymax / lambda_global)
ax2.set_ylabel("Seismite-equivalent counts")

ax2.bar(
    x_pos, Ns_eq_obs,
    width=0.6,
    alpha=0.25,
    color='gray',
    edgecolor='none',
    label='Observed deformed lamina (seismite-equivalent)'
)

# combine legends for top panel
handles1, labels1 = ax.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax.legend(
    handles1 + handles2,
    labels1 + labels2,
    loc='upper right',
    fontsize=8
)

# ---------- BOTTOM PANEL: % missing + outcrop length ----------

# % missing in lamina units vs distance – BLACK line
ax_pct.plot(
    x_pos, missing_pct,
    '-o', color='black',
    label=r'$100 \times \frac{\mu_s - N_{L,\mathrm{obs}}}{\mu_s}$'
)

# zero line: model = observations in lamina units
ax_pct.axhline(0, color='gray', linestyle='--', linewidth=1)

ax_pct.set_ylabel("% missing\n(lamina units)")
ax_pct.grid(True, axis='y', alpha=0.3)

# x axis = equal spacing, labels = real distances
ax_pct.set_xticks(x_pos)
ax_pct.set_xticklabels([f"{d:.1f}" for d in x_dist], rotation=45)
ax_pct.set_xlabel("Distance from reference point (km)")

# Secondary y-axis on bottom panel: outcrop length (m)
ax_len = ax_pct.twinx()
ax_len.bar(
    x_pos, length_m_arr,
    width=0.5,
    alpha=0.3,
    color='purple',
    edgecolor='none',
    label='Outcrop thickness (m)'
)
ax_len.set_ylabel("Outcrop thickness (m)")

# Combine legends for bottom panel
h1, l1 = ax_pct.get_legend_handles_labels()
h2, l2 = ax_len.get_legend_handles_labels()
ax_pct.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8)

plt.tight_layout()
if args.no_show:
    plt.close("all")
else:
    plt.show()



###########################################################################################################################################
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

# -------------------------------------------------
# Build per–outcrop features for regression
#   (lon/lat, thickness, lamina stats, vorticity,
#    B/D, dip, vergence; M etc kept only as diagnostics)
# -------------------------------------------------

features = {}   # key: "outcrop_XX", value: dict of per-outcrop stats

for trace in filtered_traces:
    if not trace:
        continue

    oc_num = trace[0].get("outcrop_number")
    name = f"outcrop_{oc_num}"

    # Only consider outcrops that made it into "misses"
    if name not in misses:
        continue

    # --- location (lon/lat) from coordinates string ---
    coord_str = trace[0].get("coordinates")
    try:
        lat, lon = parse_lat_lon(coord_str)   # assumes parse_lat_lon is defined as before
    except Exception:
        lat, lon = (np.nan, np.nan)

    # Total thickness (m) – stored in 'misses' from earlier code
    length_m = misses[name]['length_m']

    # M (total lamina) from misses (diagnostic only)
    M_lamina = misses[name]['M_lamina']

    # Observed deformed lamina (diagnostic only)
    N_L_obs = misses[name]['N_L_lamina_obs']

    # Number of observed seismite structures (diagnostic only)
    N_struct_obs = misses[name]['seismite_number_obs']

    # ---- Per-outcrop lamina-density stats ----
    rho_vals = []
    # ---- Deformation thickness & vorticity (for fractions & averages) ----
    total_thick_cm = 0.0
    deform_thick_cm = 0.0
    vort_weighted_sum = 0.0

    # ---- Geometry-related stats: B/D, dip, vergence ----
    B_vals   = []
    dip_vals = []
    verg_vals = []

    for layer in trace:
        # thickness in cm (for stats)
        t_cm = layer.get("thickness_cm")
        t_cm_val = None
        if t_cm is not None:
            try:
                t_cm_val = float(t_cm)
            except ValueError:
                t_cm_val = None
        # if cm not available, fall back to thickness in m
        if t_cm_val is None:
            t_m = layer.get("thickness")
            if t_m is not None:
                try:
                    t_cm_val = float(t_m) * 100.0
                except ValueError:
                    t_cm_val = None

        if t_cm_val is None or not np.isfinite(t_cm_val) or t_cm_val <= 0:
            continue

        total_thick_cm += t_cm_val

        # lamina density
        rho = layer.get("L_lamina_per_cm")
        try:
            rho_val = float(rho)
        except (TypeError, ValueError):
            rho_val = np.nan
        if np.isfinite(rho_val) and rho_val > 0:
            rho_vals.append(rho_val)

        # deformation & vorticity
        if layer.get("name") == "Deformation layer":
            deform_thick_cm += t_cm_val
            vort = layer.get("vorticity")
            try:
                vort_val = float(vort)
            except (TypeError, ValueError):
                vort_val = np.nan
            if np.isfinite(vort_val):
                vort_weighted_sum += vort_val * t_cm_val

        # ---- B_over_D ----
        B = layer.get("B_over_D")
        try:
            B_val = float(B)
        except (TypeError, ValueError):
            B_val = np.nan
        if np.isfinite(B_val):
            B_vals.append(B_val)

        # ---- dip of constraining layer (deg) ----
        dip = layer.get("dip_constraining_deg")
        try:
            dip_val = float(dip)
        except (TypeError, ValueError):
            dip_val = np.nan
        if np.isfinite(dip_val):
            dip_vals.append(dip_val)

        # ---- vergence (deg) ----
        verg = layer.get("avg_vergence_deg")
        try:
            verg_val = float(verg)
        except (TypeError, ValueError):
            verg_val = np.nan
        if np.isfinite(verg_val):
            verg_vals.append(verg_val)

    # mean / std lamina density in this outcrop
    if len(rho_vals) > 0:
        rho_vals_arr = np.array(rho_vals, dtype=float)
        mean_rho = float(np.mean(rho_vals_arr))
        std_rho  = float(np.std(rho_vals_arr))
    else:
        # fallback to global mld if really nothing
        mean_rho = float(mld)
        std_rho  = float(mls_std)

    # fraction of thickness that is deformation
    if total_thick_cm > 0:
        frac_deform = deform_thick_cm / total_thick_cm
        # thickness-weighted mean vorticity over deformation layers
        mean_vort = vort_weighted_sum / deform_thick_cm if deform_thick_cm > 0 else 0.0
    else:
        frac_deform = 0.0
        mean_vort = 0.0

    # simple (unweighted) means for B/D, dip, vergence
    mean_B_over_D = float(np.mean(B_vals)) if len(B_vals) > 0 else np.nan
    mean_dip      = float(np.mean(dip_vals)) if len(dip_vals) > 0 else np.nan
    mean_verg     = float(np.mean(verg_vals)) if len(verg_vals) > 0 else np.nan

    features[name] = {
        # predictors we WILL use:
        "lon": lon,
        "lat": lat,
        "length_m": length_m,
        "mean_rho": mean_rho,
        "std_rho": std_rho,
        "frac_deformed_thickness": frac_deform,
        "mean_vorticity": mean_vort,
        "mean_B_over_D": mean_B_over_D,
        "mean_dip_constraining_deg": mean_dip,
        "mean_vergence_deg": mean_verg,
        # extra diagnostics we KEEP but do NOT use as predictors:
        "M_lamina": M_lamina,
        "N_L_obs": N_L_obs,
        "N_struct_obs": N_struct_obs,
    }

# -------------------------------------------------
# Build design matrix X and target y
# -------------------------------------------------

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer  # <-- NEW

# -------------------------------------------------
# Build design matrix X and target y
# -------------------------------------------------

rows = []
row_index = []

for name in common_names:
    if name not in features:
        continue
    rows.append(features[name])
    # label rows by outcrop ID (e.g. "5", "13", "ICDP-5017")
    row_index.append(name.split("_", 1)[1])

# full DataFrame with ALL columns (predictors + diagnostics)
df_feat = pd.DataFrame(rows, index=row_index)

# select ONLY external predictors for regression
predictor_cols = [
    "lon",
    "lat",
    "length_m",
    "mean_rho",
    "std_rho",
    "frac_deformed_thickness",
    "mean_vorticity",
    "mean_B_over_D",
    "mean_dip_constraining_deg",
    "mean_vergence_deg",
]

X = df_feat[predictor_cols].astype(float)  # ensure numeric dtype

# Target: percentage of missing lamina (same order as common_names)
# missing_pct MUST already be computed as 100 * N_miss / N_L_obs
y = missing_pct[:len(X)]   # ensure same length

# ----------------------------------------
# Standardized linear regression with imputation:
#   X -> imputer -> scaler -> OLS
# ----------------------------------------

pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),  # <-- handles NaNs
    ("scaler", StandardScaler()),
    ("linreg", LinearRegression())
])

pipe.fit(X.values, y)

# Imputation can drop predictors that have no measurements in any outcrop.
fitted_names = pipe.named_steps["imputer"].get_feature_names_out(X.columns)
coefs = pipe.named_steps["linreg"].coef_
intercept = pipe.named_steps["linreg"].intercept_
r2 = pipe.score(X.values, y)

print("\nLinear regression on % missing (lamina units)")
print(f"R^2 = {r2:.3f}")
print(f"Intercept = {intercept:.2f} (% missing when all features are at their mean)\n")

for name, coef in zip(fitted_names, coefs):
    print(f"{name:28s}: {coef:+.2f}  (percentage-point change per 1σ increase)")

# Print and save the fitted weights for this regression block.
weights_table = pd.DataFrame({
    "predictor": list(fitted_names) + ["intercept"],
    "weight": list(coefs) + [intercept],
})
print("\nRegression weights table:")
print(weights_table.to_string(index=False, float_format=lambda value: f"{value:+.6f}"))
weights_csv_path = os.path.join(
    str(args.output_dir),
    "linear_regression_weights_block_1.csv",
)
weights_table.to_csv(weights_csv_path, index=False)
print(f"Weights saved to: {weights_csv_path}")


# ----------------------------------------
# Diagnostic plot: predicted vs observed
# ----------------------------------------

y_pred = pipe.predict(X.values)

plt.figure(figsize=(5, 5))
plt.scatter(y, y_pred)
lim = [min(y.min(), y_pred.min()), max(y.max(), y_pred.max())]
plt.plot(lim, lim, 'k--', alpha=0.5)
plt.xlabel("Observed % missing")
plt.ylabel("Predicted % missing")
plt.title("Linear regression fit quality")
plt.grid(True, alpha=0.3)
plt.tight_layout()
if args.no_show:
    plt.close("all")
else:
    plt.show()




#####################################################################################chat rewritten#########################################################################
import stratigraphic_boxcar_plotting as op
import os
import numpy as np
import math
import re
import matplotlib.pyplot as plt

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


# ============================================================
#  0. Helper: lamina density with neighbor fallback
# ============================================================

def get_rho_with_neighbors(trace, idx, mld, mls_std):
    this = trace[idx].get("L_lamina_per_cm")
    try:
        rho = float(this)
        if np.isfinite(rho) and rho > 0:
            return rho
    except (TypeError, ValueError):
        pass

    neighbor_vals = []
    for j in (idx - 1, idx + 1):
        if 0 <= j < len(trace):
            neigh = trace[j].get("L_lamina_per_cm")
            try:
                rj = float(neigh)
            except (TypeError, ValueError):
                continue
            if np.isfinite(rj) and rj > 0:
                neighbor_vals.append(rj)

    if neighbor_vals:
        return float(np.mean(neighbor_vals))

    return mld


# ============================================================
#  1. Load outcrops and compute global lamina-density stats
# ============================================================

data_dir = str(args.data_dir)
# data_dir = r"D:\Lisan\outcrop data files"  # laptop

files = [
    os.path.join(data_dir, fn)
    for fn in os.listdir(data_dir)
    if fn.lower().endswith(".csv")
]

data = [op.table_to_directory(fn) for fn in files]

lamina_rho = []
filtered_traces = []

for trace in data:
    if not trace:
        continue

    oc_num = trace[0].get("outcrop_number")
    try:
        oc_num_int = int(str(oc_num))
    except (TypeError, ValueError):
        oc_num_int = None

    # skip Outcrop 14 (and you can add ICDP skip here if you want)
    if oc_num_int == 14:
        continue

    filtered_traces.append(trace)

    for layer in trace:
        val = layer.get("L_lamina_per_cm")
        if val is None:
            continue
        try:
            v = float(val)
        except ValueError:
            continue
        if not np.isfinite(v) or v <= 0:
            continue
        lamina_rho.append(v)

lamina_rho = np.array(lamina_rho, dtype=float)
lamina_rho = lamina_rho[np.isfinite(lamina_rho)]
mld = np.mean(lamina_rho)       # [lamina/cm]
mls_std = np.std(lamina_rho)    # [lamina/cm]

print(f"Global mean lamina density mld = {mld:.2f} lamina/cm, std = {mls_std:.2f}")


# ============================================================
#  2. Distance from reference point (km)
# ============================================================

lat0 = 31.490547
lon0 = 35.573327

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2 +
         math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def parse_lat_lon(coord_str):
    if coord_str is None:
        raise ValueError("No coordinate string found")
    nums = re.findall(r"[-+]?\d+\.?\d*", coord_str)
    if len(nums) < 2:
        raise ValueError(f"Could not parse lat/lon from: {coord_str!r}")
    lat = float(nums[0])
    lon = float(nums[1])
    return lat, lon

outcrop_dist_km = {}
for trace in filtered_traces:
    if not trace:
        continue
    oc_num = trace[0].get("outcrop_number")
    name = f"outcrop_{oc_num}"
    coord_str = trace[0].get("coordinates")
    lat, lon = parse_lat_lon(coord_str)
    d_km = haversine(lat0, lon0, lat, lon)
    outcrop_dist_km[name] = d_km

print("\nDistances from reference:")
for name, d in sorted(outcrop_dist_km.items(), key=lambda x: x[1]):
    print(f"{name}: {d:.2f} km from reference")


# ============================================================
#  3. Model controls
# ============================================================

p = 0.38
sigma_p = 0.16


# ============================================================
#  4. M and σ_M: total lamina per outcrop
# ============================================================

Ms = []
sigma_Ms = []
traces_for_M = []

sigma_t_cm = 1.0  # thickness error per layer [cm]

for trace in filtered_traces:
    M_trace = 0.0
    sigma_M_sq = 0.0
    used_any_layer = False

    for layer in trace:
        t_cm = layer.get("thickness_cm")
        t_cm_val = None
        if t_cm is not None:
            try:
                t_cm_val = float(t_cm)
            except ValueError:
                t_cm_val = None

        if t_cm_val is None:
            t_m = layer.get("thickness")
            if t_m is None:
                continue
            try:
                t_cm_val = float(t_m) * 100.0
            except ValueError:
                continue

        if not np.isfinite(t_cm_val) or t_cm_val <= 0:
            continue

        rho_layer = layer.get("L_lamina_per_cm")
        try:
            rho_val = float(rho_layer)
        except (TypeError, ValueError):
            rho_val = mld
        if not np.isfinite(rho_val) or rho_val <= 0:
            rho_val = mld

        M_trace += t_cm_val * rho_val
        sigma_M_sq += (rho_val * sigma_t_cm)**2 + (t_cm_val * mls_std)**2
        used_any_layer = True

    if not used_any_layer:
        continue

    Ms.append(M_trace)
    sigma_Ms.append(math.sqrt(sigma_M_sq))
    traces_for_M.append(trace)

Ms = np.array(Ms, dtype=float)
sigma_Ms = np.array(sigma_Ms, dtype=float)

print("\nPer-outcrop M (lamina) and σ_M:")
for M, sM, trace in zip(Ms, sigma_Ms, traces_for_M):
    oc_num = trace[0].get("outcrop_number")
    print(f"Outcrop {oc_num}: M = {M:.1f} ± {sM:.1f} lamina")


# ============================================================
#  5. Observed deformed lamina & missed lamina
# ============================================================

misses = {}

for M, sigma_M, trace in zip(Ms, sigma_Ms, traces_for_M):
    oc_num = trace[0].get("outcrop_number")
    name = f"outcrop_{oc_num}"

    # total outcrop length (m)
    length_m = 0.0
    for layer in trace:
        t_cm = layer.get("thickness_cm")
        t_cm_val = None
        if t_cm is not None:
            try:
                t_cm_val = float(t_cm)
            except ValueError:
                t_cm_val = None

        if t_cm_val is None:
            t_m = layer.get("thickness")
            if t_m is None:
                continue
            try:
                t_cm_val = float(t_m) * 100.0
            except ValueError:
                continue

        if not np.isfinite(t_cm_val) or t_cm_val <= 0:
            continue

        length_m += t_cm_val / 100.0

    # Expected hit lamina
    mu_s_trace = M * p
    sigma_mu = math.sqrt((p**2) * (sigma_M**2) + (M**2) * (sigma_p**2))
    sigma_s_binom = math.sqrt(M * p * (1.0 - p))

    # Observed deformed lamina
    N_L_obs = 0.0
    sigma_NL_sq = 0.0

    for idx, layer in enumerate(trace):
        if layer.get("name") != "Deformation layer":
            continue

        t_cm = layer.get("thickness_cm")
        t_cm_val = None
        if t_cm is not None:
            try:
                t_cm_val = float(t_cm)
            except ValueError:
                t_cm_val = None

        if t_cm_val is None:
            t_m = layer.get("thickness")
            if t_m is None:
                continue
            try:
                t_cm_val = float(t_m) * 100.0
            except ValueError:
                continue

        if not np.isfinite(t_cm_val) or t_cm_val <= 0:
            continue

        rho_eff = get_rho_with_neighbors(trace, idx, mld, mls_std)
        N_L_obs += t_cm_val * rho_eff
        sigma_NL_sq += (rho_eff * sigma_t_cm)**2 + (t_cm_val * mls_std)**2

    sigma_N_L_obs = math.sqrt(sigma_NL_sq)

    # Missed lamina (SIGNED)
    N_miss = mu_s_trace - N_L_obs
    sigma_nmiss = math.sqrt(sigma_mu**2 + sigma_N_L_obs**2)

    # Seismite structure count (reference)
    signal = op.outcrop_to_boxcar(trace)
    seismites_segment_lists = [op.compute_segments(signal, k) for k in range(1, 5)]
    seismites_number = sum(len(seg_list) for seg_list in seismites_segment_lists)

    misses[name] = {
        "M_lamina": M,
        "sigma_M": sigma_M,
        "mu_s": mu_s_trace,
        "sigma_s": sigma_mu,
        "sigma_s_binom": sigma_s_binom,
        "N_L_lamina_obs": N_L_obs,
        "sigma_N_L_obs": sigma_N_L_obs,
        "N_miss": N_miss,
        "N_miss_std": sigma_nmiss,
        "seismite_number_obs": seismites_number,
        "length_m": length_m,
    }


# ============================================================
#  6. Build arrays for plotting
# ============================================================

common_names = [name for name in misses.keys() if name in outcrop_dist_km]
common_names = sorted(common_names, key=lambda nm: outcrop_dist_km[nm])

x_dist = np.array([outcrop_dist_km[name] for name in common_names], dtype=float)

mu_s_vals        = np.array([misses[name]["mu_s"]           for name in common_names], dtype=float)
mu_s_std         = np.array([misses[name]["sigma_s"]        for name in common_names], dtype=float)
N_L_obs_arr      = np.array([misses[name]["N_L_lamina_obs"] for name in common_names], dtype=float)
N_L_std_arr      = np.array([misses[name]["sigma_N_L_obs"]  for name in common_names], dtype=float)
N_miss_raw       = mu_s_vals - N_L_obs_arr
N_miss_std       = np.array([misses[name]["N_miss_std"]     for name in common_names], dtype=float)
N_struct_obs_arr = np.array([misses[name]["seismite_number_obs"] for name in common_names], dtype=float)
length_m_arr     = np.array([misses[name]["length_m"]       for name in common_names], dtype=float)

print("\nN_miss (raw, lamina):", N_miss_raw)


# ============================================================
#  7. Global lamina-per-seismite and seismite-equivalent axis
# ============================================================

mask_seis = (N_struct_obs_arr > 0) & (N_L_obs_arr > 0)
lambda_global = (N_L_obs_arr[mask_seis].sum() / N_struct_obs_arr[mask_seis].sum()) if np.any(mask_seis) else 1.0
print(f"\nGlobal lamina-per-seismite λ_global ≈ {lambda_global:.2f} lamina/seismite")

Ns_eq_obs = N_L_obs_arr / lambda_global


# ============================================================
#  8. Missing fraction (lamina units) — clamped at 0 if obs > expected
# ============================================================

missing_ratio = np.full_like(N_miss_raw, np.nan, dtype=float)
valid = mu_s_vals > 0
missing_ratio[valid] = np.maximum(N_miss_raw[valid], 0.0) / mu_s_vals[valid]
missing_pct = 100.0 * missing_ratio

print("Missing fraction (% of expected):", missing_pct)


# ============================================================
#  9. Plots
#     IMPORTANT CHANGE:
#       We only plot red "missed lamina" where N_miss_raw > 0.
# ============================================================

fig, (ax, ax_pct) = plt.subplots(
    2, 1,
    figsize=(10, 8),
    gridspec_kw={"height_ratios": [3, 1], "hspace": 0.10},
)

x_pos = np.arange(len(common_names))

# TOP PANEL
ax.errorbar(
    x_pos, N_L_obs_arr, yerr=N_L_std_arr,
    fmt="^", capsize=4, color="blue",
    label="Observed deformed lamina $N_{L,\\mathrm{obs}}$",
)

ax.errorbar(
    x_pos, mu_s_vals, yerr=mu_s_std,
    fmt="s", capsize=4, color="green",
    label="Expected hit lamina $\\mu_s$",
)

# --------- ONLY PLOT MISSES WHERE mu_s > N_L_obs (i.e., N_miss_raw > 0) ----------
mask_miss = N_miss_raw > 0

ax.errorbar(
    x_pos[mask_miss], N_miss_raw[mask_miss], yerr=N_miss_std[mask_miss],
    fmt="o", capsize=4, color="red",
    label="Estimated missed lamina $N_{\\mathrm{miss}}$",
)
# -------------------------------------------------------------------------------

ax.set_ylabel("Counts (lamina)")
ax.grid(True, axis="y", alpha=0.3)

ax.set_xticks(x_pos)
ax.set_xticklabels([])
ax.tick_params(axis="x", length=0)

ax_top = ax.twiny()
ax_top.set_xlim(ax.get_xlim())
ax_top.set_xticks(x_pos)
outcrop_labels = [name.split("_", 1)[1] for name in common_names]
ax_top.set_xticklabels(outcrop_labels)
ax_top.set_xlabel("Outcrop ID")

ax.set_title("Lamina-based seismite metrics vs distance from mid-lake")

# Right axis: seismite-equivalent
ax2 = ax.twinx()
ymin, ymax = ax.get_ylim()
ax2.set_ylim(ymin / lambda_global, ymax / lambda_global)
ax2.set_ylabel("Seismite-equivalent counts")

ax2.bar(
    x_pos, Ns_eq_obs,
    width=0.6,
    alpha=0.25,
    color="gray",
    edgecolor="none",
    label="Observed deformed lamina (seismite-equivalent)",
)

handles1, labels1 = ax.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax.legend(handles1 + handles2, labels1 + labels2, loc="upper right", fontsize=8)

# BOTTOM PANEL
ax_pct.plot(
    x_pos, missing_pct,
    "-o", color="black",
    label=r"$100 \times \frac{\mu_s - N_{L,\mathrm{obs}}}{\mu_s}$ (clamped at 0)",
)

ax_pct.axhline(0, color="gray", linestyle="--", linewidth=1)
ax_pct.set_ylabel("% missing\n(lamina units)")
ax_pct.grid(True, axis="y", alpha=0.3)

ax_pct.set_xticks(x_pos)
ax_pct.set_xticklabels([f"{d:.1f}" for d in x_dist], rotation=45)
ax_pct.set_xlabel("Distance from reference point (km)")

ax_len = ax_pct.twinx()
ax_len.bar(
    x_pos, length_m_arr,
    width=0.5,
    alpha=0.3,
    color="purple",
    edgecolor="none",
    label="Outcrop thickness (m)",
)
ax_len.set_ylabel("Outcrop thickness (m)")

h1, l1 = ax_pct.get_legend_handles_labels()
h2, l2 = ax_len.get_legend_handles_labels()
ax_pct.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

plt.tight_layout()
if args.no_show:
    plt.close("all")
else:
    plt.show()


# ============================================================
#  10. Regression part (unchanged except it uses missing_pct)
# ============================================================

features = {}

for trace in filtered_traces:
    if not trace:
        continue

    oc_num = trace[0].get("outcrop_number")
    name = f"outcrop_{oc_num}"

    if name not in misses:
        continue

    coord_str = trace[0].get("coordinates")
    try:
        lat, lon = parse_lat_lon(coord_str)
    except Exception:
        lat, lon = (np.nan, np.nan)

    length_m = misses[name]["length_m"]
    M_lamina = misses[name]["M_lamina"]
    N_L_obs = misses[name]["N_L_lamina_obs"]
    N_struct_obs = misses[name]["seismite_number_obs"]

    rho_vals = []
    total_thick_cm = 0.0
    deform_thick_cm = 0.0
    vort_weighted_sum = 0.0

    B_vals = []
    dip_vals = []
    verg_vals = []

    for layer in trace:
        t_cm = layer.get("thickness_cm")
        t_cm_val = None
        if t_cm is not None:
            try:
                t_cm_val = float(t_cm)
            except ValueError:
                t_cm_val = None
        if t_cm_val is None:
            t_m = layer.get("thickness")
            if t_m is not None:
                try:
                    t_cm_val = float(t_m) * 100.0
                except ValueError:
                    t_cm_val = None

        if t_cm_val is None or not np.isfinite(t_cm_val) or t_cm_val <= 0:
            continue

        total_thick_cm += t_cm_val

        rho = layer.get("L_lamina_per_cm")
        try:
            rho_val = float(rho)
        except (TypeError, ValueError):
            rho_val = np.nan
        if np.isfinite(rho_val) and rho_val > 0:
            rho_vals.append(rho_val)

        if layer.get("name") == "Deformation layer":
            deform_thick_cm += t_cm_val
            vort = layer.get("vorticity")
            try:
                vort_val = float(vort)
            except (TypeError, ValueError):
                vort_val = np.nan
            if np.isfinite(vort_val):
                vort_weighted_sum += vort_val * t_cm_val

        B = layer.get("B_over_D")
        try:
            B_val = float(B)
        except (TypeError, ValueError):
            B_val = np.nan
        if np.isfinite(B_val):
            B_vals.append(B_val)

        dip = layer.get("dip_constraining_deg")
        try:
            dip_val = float(dip)
        except (TypeError, ValueError):
            dip_val = np.nan
        if np.isfinite(dip_val):
            dip_vals.append(dip_val)

        verg = layer.get("avg_vergence_deg")
        try:
            verg_val = float(verg)
        except (TypeError, ValueError):
            verg_val = np.nan
        if np.isfinite(verg_val):
            verg_vals.append(verg_val)

    if len(rho_vals) > 0:
        rho_vals_arr = np.array(rho_vals, dtype=float)
        mean_rho = float(np.mean(rho_vals_arr))
        std_rho = float(np.std(rho_vals_arr))
    else:
        mean_rho = float(mld)
        std_rho = float(mls_std)

    if total_thick_cm > 0:
        frac_deform = deform_thick_cm / total_thick_cm
        mean_vort = vort_weighted_sum / deform_thick_cm if deform_thick_cm > 0 else 0.0
    else:
        frac_deform = 0.0
        mean_vort = 0.0

    mean_B_over_D = float(np.mean(B_vals)) if len(B_vals) > 0 else np.nan
    mean_dip = float(np.mean(dip_vals)) if len(dip_vals) > 0 else np.nan
    mean_verg = float(np.mean(verg_vals)) if len(verg_vals) > 0 else np.nan

    features[name] = {
        "lon": lon,
        "lat": lat,
        "length_m": length_m,
        "mean_rho": mean_rho,
        "std_rho": std_rho,
        "frac_deformed_thickness": frac_deform,
        "mean_vorticity": mean_vort,
        "mean_B_over_D": mean_B_over_D,
        "mean_dip_constraining_deg": mean_dip,
        "mean_vergence_deg": mean_verg,
        "M_lamina": M_lamina,
        "N_L_obs": N_L_obs,
        "N_struct_obs": N_struct_obs,
    }

rows = []
row_index = []
for name in common_names:
    if name not in features:
        continue
    rows.append(features[name])
    row_index.append(name.split("_", 1)[1])

df_feat = pd.DataFrame(rows, index=row_index)

predictor_cols = [
    "lon", "lat", "length_m", "mean_rho", "std_rho",
    "frac_deformed_thickness", "mean_vorticity",
    "mean_B_over_D", "mean_dip_constraining_deg", "mean_vergence_deg",
]

X = df_feat[predictor_cols].astype(float)
y = missing_pct[:len(X)]

pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
    ("linreg", LinearRegression()),
])

pipe.fit(X.values, y)

# Imputation can drop predictors that have no measurements in any outcrop.
fitted_names = pipe.named_steps["imputer"].get_feature_names_out(X.columns)
coefs = pipe.named_steps["linreg"].coef_
intercept = pipe.named_steps["linreg"].intercept_
r2 = pipe.score(X.values, y)

print("\nLinear regression on % missing (lamina units)")
print(f"R^2 = {r2:.3f}")
print(f"Intercept = {intercept:.2f}\n")
for name, coef in zip(fitted_names, coefs):
    print(f"{name:28s}: {coef:+.2f}  (percentage-point change per 1σ increase)")

# Print and save the fitted weights for this regression block.
weights_table = pd.DataFrame({
    "predictor": list(fitted_names) + ["intercept"],
    "weight": list(coefs) + [intercept],
})
print("\nRegression weights table:")
print(weights_table.to_string(index=False, float_format=lambda value: f"{value:+.6f}"))
weights_csv_path = os.path.join(
    str(args.output_dir),
    "linear_regression_weights_block_2.csv",
)
weights_table.to_csv(weights_csv_path, index=False)
print(f"Weights saved to: {weights_csv_path}")


y_pred = pipe.predict(X.values)

plt.figure(figsize=(5, 5))
plt.scatter(y, y_pred)
lim = [min(y.min(), y_pred.min()), max(y.max(), y_pred.max())]
plt.plot(lim, lim, "k--", alpha=0.5)
plt.xlabel("Observed % missing")
plt.ylabel("Predicted % missing")
plt.title("Linear regression fit quality")
plt.grid(True, alpha=0.3)
plt.tight_layout()
if args.no_show:
    plt.close("all")
else:
    plt.show()
