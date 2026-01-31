import os
import math
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.signal import resample
from scipy.interpolate import interp1d
from collections import defaultdict
from scipy.stats import sem
from scipy.stats import linregress
from scipy.optimize import curve_fit

def table_to_directory(filepath):
    """
    Converts a table in CSV format into a structured directory format.
    Extracts:
      - thickness (cm → m)
      - vorticity (0–4)
      - lamina density (L (lamina/cm))
      - outcrop number
      - coordinates
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Error: The file '{filepath}' does not exist!")

    # 1) pull outcrop number & coords from first two lines
    meta = pd.read_csv(filepath, nrows=2, dtype=str)
    outcrop_number = meta.get("Outcrop number", pd.Series()).dropna().iloc[0] \
                     if "Outcrop number" in meta.columns else None
    coordinates    = meta.get("Coordinates",    pd.Series()).dropna().iloc[0] \
                     if "Coordinates" in meta.columns else None

    # 2) read the rest: two‐row header at rows 2&3
    df = pd.read_csv(filepath, skiprows=2, header=[0,1], dtype=str)

    # 3) flatten to second‐level names ("Thickness (cm)", "L (lamina/cm)", etc.)
    df.columns = [lvl1.strip() for lvl0, lvl1 in df.columns]

    # 4) coerce the key columns to numeric
    df["Thickness (cm)"] = pd.to_numeric(df["Thickness (cm)"], errors="coerce")
    if "Vorticity (0-4)" in df.columns:
        df["Vorticity (0-4)"] = pd.to_numeric(df["Vorticity (0-4)"], errors="coerce")
    if "L (lamina/cm)" in df.columns:
        df["L (lamina/cm)"] = pd.to_numeric(df["L (lamina/cm)"], errors="coerce")

    outcrop_directory = []

    for _, row in df.iterrows():
        # skip rows without a valid thickness
        if pd.isna(row["Thickness (cm)"]):
            continue
        thickness = row["Thickness (cm)"] * 1e-2  # cm → m

        # vorticity if present
        vorticity = None
        if "Vorticity (0-4)" in row and not pd.isna(row["Vorticity (0-4)"]):
            vorticity = float(row["Vorticity (0-4)"])

        # lamina density if present
        rho_L = None
        if "L (lamina/cm)" in row and not pd.isna(row["L (lamina/cm)"]):
            rho_L = float(row["L (lamina/cm)"])

        # layer descriptor in the second column
        desc = str(row[df.columns[1]]).strip()
        if "Gypsum" in desc:
            name, color, hatch = "Gypsum", "darkgoldenrod", "--"
        elif "Conglomerate" in desc:
            name, color, hatch = "Conglomerate", "lightgray", ".."
        elif desc.startswith("L"):
            name, color, hatch = "Aragonite‐detritus varves", "darkkhaki", "--"
        elif "S." in desc or "SA" in desc:
            name, color, hatch = "Deformation layer", "palegoldenrod", "//"
        else:
            continue

        outcrop_directory.append({
            "section":        None,
            "name":           name,
            "thickness":      thickness,
            "vorticity":      vorticity,
            "lamina_density": rho_L,
            "color":          color,
            "hatch":          hatch,
            "coordinates":    coordinates,
            "outcrop_number": outcrop_number
        })

    return outcrop_directory

def outplot(layers, outcrop_title, fig_dir):
    """
    Plot a 1.8"×10" stratigraphic column with:
      - y‐axis ticks fully visible on the left
      - legend omitted here (we just draw the column)
      - no clipping of ticks or title

    We use a single Axes to draw the column; the legend step is commented out.
    """
    # Compute cumulative thickness
    cum_th = [0]
    for layer in layers:
        cum_th.append(cum_th[-1] + layer["thickness"])

    # Create figure
    fig = plt.figure(figsize=(1.8, 10))
    gs = fig.add_gridspec(
        nrows=1, ncols=2,
        width_ratios=[3, 1],
        left=0.20, right=0.95, top=0.97, bottom=0.03,
        wspace=0.02
    )
    ax_col = fig.add_subplot(gs[0, 0])

    # Draw each layer
    for i, layer in enumerate(layers):
        ax_col.add_patch(
            plt.Rectangle(
                (0, cum_th[i]),
                1,
                layer["thickness"],
                facecolor=layer["color"],
                edgecolor="black",
                hatch=layer["hatch"]
            )
        )

    # Formatting
    ax_col.set_xlim(0, 1)
    ax_col.set_ylim(0, cum_th[-1])
    ax_col.set_xticks([])
    ax_col.set_ylabel("Elevation (m)", fontsize=10)
    ax_col.set_title(outcrop_title, fontsize=12)
    ax_col.yaxis.tick_left()
    ax_col.tick_params(axis="y", labelsize=8)

    # Build legend handles (if you ever want to place them)
    handles = []
    seen = set()
    for layer in layers:
        if layer["name"] not in seen:
            seen.add(layer["name"])
            handles.append(
                Patch(
                    facecolor=layer["color"],
                    edgecolor="black",
                    label=layer["name"],
                    hatch=layer["hatch"]
                )
            )
    # If you want a legend in its own Axes (uncomment below):
    # ax_legend = fig.add_subplot(gs[0, 1])
    # ax_legend.axis("off")
    # ax_legend.legend(handles=handles, title="Layers",
    #                  loc="center", fontsize=6, title_fontsize=7, frameon=False)

    # Save figure
    fig_name = f"outplot_{outcrop_title.replace(' ', '_')}.png"
    fig_path = os.path.join(fig_dir, fig_name)
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"Figure saved at: {fig_path}")

def outcrop_to_boxcar(outcrop, scale=1000):
    """
    Converts a vertical outcrop into a 1D boxcar array.
    """
    boxcar = []
    for layer in outcrop:
        n_steps = int(layer["thickness"] * scale)
        if layer["name"] == "Deformation layer":
            val = layer["vorticity"] if layer["vorticity"] is not None else 1
            boxcar.extend([val] * n_steps)
        else:
            boxcar.extend([0] * n_steps)
    return np.array(boxcar)

def normalized_cross_correlation(x, y):
    """
    Compute the maximum normalized cross-correlation between x, y,
    and return (max_corr, lag) where lag is the shift in samples
    that gives that max correlation.
    """
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)

    # full (unnormalized) cross‐correlation
    corr = np.correlate(x - x.mean(), y - y.mean(), mode="full")

    # normalization factor
    denom = math.sqrt(((x - x.mean())**2).sum() * ((y - y.mean())**2).sum())
    if denom == 0:
        return 0.0, 0

    # normalized correlation array
    corr_norm = corr / denom

    # find the index of the maximum correlation
    max_idx = np.argmax(corr_norm)
    max_corr = corr_norm[max_idx]

    # compute lags: from -(len(y)-1) up to +(len(x)-1)
    lags = np.arange(-len(y) + 1, len(x))

    # the lag corresponding to that max correlation
    best_lag = lags[max_idx]

    return max_corr, best_lag

def convert_boxcar_to_time_aligned(layers, sedimentation_rate=0.00053, scale=1000):
    """
    Converts an outcrop's boxcar array to a time-domain array aligned such that:
    - The largest gypsum layer ends at time zero, if any remain after removing topmost gypsum.
    - Otherwise, the base of the outcrop is aligned to time zero.
    - Output is reversed in time (youngest at t=0).
    """

    # Step 1: Remove topmost gypsum layer if present
    if layers and layers[-1]["name"].lower() == "gypsum":
        layers = layers[:-1]

    # Step 2: Create spatial boxcar
    spatial_boxcar = outcrop_to_boxcar(layers, scale=scale)

    # Step 3: Compute time resolution
    time_resolution = 1 / (scale * sedimentation_rate)
    total_time = len(spatial_boxcar) * time_resolution

    # Step 4: Try to align using largest gypsum
    gypsum_layers = [layer for layer in layers if layer["name"].lower() == "gypsum"]
    if gypsum_layers:
        max_thickness = max(layer["thickness"] for layer in gypsum_layers)
        selected_layer = next(layer for layer in gypsum_layers if layer["thickness"] == max_thickness)
        gypsum_time = min(
            selected_layer["thickness"] / sedimentation_rate,
            sum(layer["thickness"] / sedimentation_rate for layer in layers)
        )
        gypsum_index = int(gypsum_time / time_resolution)
    else:
        gypsum_index = 0  # fallback: no gypsum left

    # Step 5: Shift so that gypsum ends (or base starts) at t=0
    shifted_deformation = np.zeros_like(spatial_boxcar)
    if gypsum_index < len(spatial_boxcar):
        shifted_deformation[:len(spatial_boxcar) - gypsum_index] = spatial_boxcar[gypsum_index:]

    # Step 6: Reverse time and deformation arrays
    reversed_deformation = np.flip(shifted_deformation)
    reversed_time = np.linspace(0, total_time, len(reversed_deformation))

    return {
        "time": reversed_time,
        "deformation": reversed_deformation
    }

def P_miss(a, l, L):
    return 1 - (np.log(a*l +1 ))/(np.log(a*L + 1))

save_dir = r"C:\Users\Parthonaax\Desktop\Lisan\ICDP-5017 figures"
data_dir = r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files"
core_fn  = "ICDP_5017_1__A_59_1-61_4-BGU-CGU - Sheet1.csv"
scale = 0.4477317554

# 1) make sure icdp_path is defined correctly:
icdp_path = os.path.join(data_dir, core_fn)

with open(icdp_path, 'r') as f:
    lines = [next(f) for _ in range(10)]
print("First 10 lines of the file:")
for i, line in enumerate(lines):
    print(f"{i}: {line.strip()}")

# Try reading with skiprows=2, header=[0,1]
df = pd.read_csv(icdp_path, skiprows=2, header=[0,1], dtype=str)
print("\nMultiIndex columns:")
print(df.columns.tolist())

rho_L = [12, 11, 16, 10, 39, 20, 12]
core_layers = table_to_directory(icdp_path)

# pull out only the non‐None densities
rho_Lls = [
    layer["lamina_density"]
    for layer in core_layers
    if layer["name"] == "Aragonite‐detritus varves"
       and layer["lamina_density"] is not None
]

# now they’re all real numbers, so you can cast or average safely
rho_Lls = [float(r) for r in rho_Lls]
mean_rho = np.mean(rho_Lls)
print("Mean lamina density (layers/cm):", mean_rho)

# sum thickness of only those varve‐layers
total_thickness = sum(
    layer["thickness"] * 100
    for layer in core_layers
)
print("Total thickness of varve section (cm):", total_thickness)

n_lamina = mean_rho * total_thickness
print("Estimated number of lamina:", n_lamina)
print("\nEstimated number of missed seismites:\n", n_lamina/10)


missprob = (P_miss(1, 0.07, 1000))**(n_lamina/10)
print(f'\n\n The probability to miss {n_lamina/10} seismites: {missprob}\n\n')
print(f'\n\n The probability to miss {1} seismite in the ICDP5017: {P_miss(1, 0.07, 1000)}\n\n')

avg_miss_prob = 0.62
print(f'\n\n The avg probability to miss {n_lamina/10} seismites: {avg_miss_prob**(n_lamina/10)}\n\n')
print(f'\n\n The avg probability to miss {1} seismite in the ICDP5017: {avg_miss_prob}\n\n')

def avgprob(n):
    return 0.62**n

n = np.linspace(0, 20000, 20000)

# … everything up to your final plotting …

# your estimated number of missed seismites
x0 = total_thickness / 3.5
y_avg = avgprob(x0)
y_emp = P_miss(1, 0.07, 1000) ** x0

# … [all of your preprocessing and table_to_directory(), etc.] …

# after computing x0 = n_lamina/10 …
x0 = total_thickness / 3.5
y1_avg = avgprob(1)  # for the single‐layer case

fig, axes = plt.subplots(2,2,figsize=(10,8), sharex=True, sharey=False)
as_ = [1, 10, 100, 1000]

# … after computing x0, n, avgprob, P_miss, etc. …

fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=False)
alphas = [1, 10, 100, 1000]

# … after computing x0, n, avgprob, P_miss, etc. …

fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=False)
alphas = [1, 10, 100, 1000]

fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
alphas = [1, 10, 100, 1000]

for idx, (ax, α) in enumerate(zip(axes.flatten(), alphas)):
    emp_curve = P_miss(α, 0.07, 1000) ** n
    y0_emp = emp_curve[np.searchsorted(n, x0)]
    y0_avg = avgprob(x0)

    ax.plot(n, avgprob(n), label=r'Avg model $(0.62)^n$', color='green')
    ax.plot(n, emp_curve, label=r'Empirical $(P_{\mathrm{miss}})^n$', color='blue')
    ax.axvline(x0, color='gray', linestyle='--', lw=1, label = 'n. of layers in ICDP-5017')

    # choose offsets by panel:
    # top row: place text above; bottom row: below
    # left col: place text to the right; right col: to the left
    row, col = divmod(idx, 2)
    # for the big-n annotation:
    if row == 0:
        vert_align = 'bottom'
        dy = +0.1
    else:
        vert_align = 'top'
        dy = -0.1
    if col == 0:
        dx = +200
        ha = 'left'
    else:
        dx = -200
        ha = 'right'

    # Avg‐model arrow
    ax.annotate(
        f'miss {x0:.0f} → P={y0_avg:.2e}',
        xy=(x0, y0_avg),
        xytext=(x0 - 50, y0_avg +0.2),
        arrowprops=dict(arrowstyle='->', color='green'),
        color='green',
        ha=ha,
        va=vert_align,
        fontsize=8
    )
    # Empirical arrow
    ax.annotate(
        f'miss {x0:.0f} → P={y0_emp:.2e}',
        xy=(x0, y0_emp),
        xytext=(x0 -50, y0_emp + 0.1),
        arrowprops=dict(arrowstyle='->', color='blue'),
        color='blue',
        ha=ha,
        va=vert_align,
        fontsize=8
    )

    # single‐layer arrows at n=1 (always top‐left-ish)
    ax.annotate(
        f'miss 1 → {avgprob(1):.3f}',
        xy=(1, avgprob(1)),
        xytext=(1 + 30, avgprob(1) - 0.05),
        arrowprops=dict(arrowstyle='->', color='green'),
        color='green',
        ha='left', va='top',
        fontsize=8
    )
    ax.annotate(
        f'miss 1 → {P_miss(α,0.07,1000):.3f}',
        xy=(1, P_miss(α,0.07,1000)),
        xytext=(1 + 30, P_miss(α,0.07,1000) - 0.15),
        arrowprops=dict(arrowstyle='->', color='blue'),
        color='blue',
        ha='left', va='top',
        fontsize=8
    )

    ax.set_title(fr'$\alpha={α}$')
    ax.set_xlabel('Number of missed layers')
    ax.set_ylabel('Probability')
    ax.set_xscale('log')
    ax.legend(fontsize=7, loc = 'upper right')

plt.tight_layout()
plt.show()




