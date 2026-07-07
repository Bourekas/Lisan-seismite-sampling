import os
import math
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import linregress

def table_to_directory(filepath):
    """
    Converts a table in CSV format into a structured directory format.
    Additionally, extracts the geographical coordinates of the outcrop if available.
    
    Returns a list of layer‐dicts, each containing a "coordinates" key (same for all layers).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Error: The file '{filepath}' does not exist!")
    
    df = pd.read_csv(filepath, dtype=str)
    outcrop_directory = []
    section = None

    # -------------- Extract the coordinate string (if any) --------------
    coordinates = None
    if "Coordinates" in df.columns:
        coord_series = df["Coordinates"].dropna()
        if not coord_series.empty:
            coordinates = coord_series.iloc[0].strip()
    # ---------------------------------------------------------------------

    for index, row in df.iterrows():
        # Detect a “Section number: …” header row
        if isinstance(row[0], str) and "Section number" in row[0]:
            section = row[0]
            continue

        # Parse thickness (cm → m)
        try:
            thickness = float(row[0]) * 1e-2
        except ValueError:
            continue

        # Parse vorticity from column index 4 (if present)
        try:
            vorticity = float(row[4]) if row[4] is not None else None
        except (ValueError, IndexError):
            vorticity = None

        # Identify layer type
        if "Gypsum" in str(row[1]):
            name, color, hatch = "Gypsum", "darkgoldenrod", "--"
        elif "Conglomerate" in str(row[1]):
            name, color, hatch = "Conglomerate", "lightgray", ".."
        elif "L" in str(row[1]):
            name, color, hatch = "Aragonite-detritus varves", "darkkhaki", "--"
        elif "S." in str(row[1]) or "SA" in str(row[1]):
            name, color, hatch = "Deformation layer", "palegoldenrod", "//"
        else:
            continue

        outcrop_directory.append({
            "section": section,
            "name": name,
            "thickness": thickness,
            "vorticity": vorticity,
            "color": color,
            "hatch": hatch,
            "coordinates": coordinates   # same string for every layer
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
    Compute the maximum normalized cross‐correlation between x, y.
    """
    x = np.array(x); y = np.array(y)
    corr = np.correlate(x - x.mean(), y - y.mean(), mode="full")
    denom = math.sqrt(((x - x.mean())**2).sum() * ((y - y.mean())**2).sum())
    return (corr.max() / denom) if denom != 0 else 0.0

def haversine(lat1, lon1, lat2, lon2):
    """
    Compute Haversine distance (km) between two lat/lon pairs in decimal degrees.
    """
    R = 6371.0
    φ1, φ2 = math.radians(lat1), math.radians(lat2)
    Δφ = math.radians(lat2 - lat1)
    Δλ = math.radians(lon2 - lon1)
    a = math.sin(Δφ/2)**2 + math.cos(φ1)*math.cos(φ2)*math.sin(Δλ/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def parse_coordinates(coord_string):

    """
    Parse a “lat, lon” string into (float, float). Returns None on failure.
    """
    if coord_string is None:
        return None
    parts = coord_string.split(",")
    if len(parts) != 2:
        return None
    try:
        return float(parts[0].strip()), float(parts[1].strip())
    except ValueError:
        return None

def project_equirectangular(lat, lon, ref_lat, ref_lon, R=6371.0):
    """
    Returns (x, y) in kilometers, using a simple equirectangular projection
    about (ref_lat, ref_lon) in degrees.
    """
    # convert degrees→radians
    φ = math.radians(lat)
    λ = math.radians(lon)
    φ0 = math.radians(ref_lat)
    λ0 = math.radians(ref_lon)

    x = (λ - λ0) * R * math.cos(φ0)
    y = (φ - φ0) * R
    return x, y

def distance_to_segment(xS, yS, xA, yA, xB, yB):
    """
    Returns the shortest distance (in the same units as x,y) from point (xS,yS)
    to the line segment running from (xA,yA) to (xB,yB).
    """
    # Vector AB and AS
    ABx = xB - xA
    ABy = yB - yA
    ASx = xS - xA
    ASy = yS - yA

    # Project AS onto AB, but normalized by |AB|^2
    t = (ASx * ABx + ASy * ABy) / (ABx**2 + ABy**2)

    if t < 0:
        # “foot” lies before A → use distance to A
        return math.hypot(xS - xA, yS - yA)
    elif t > 1:
        # “foot” lies beyond B → use distance to B
        return math.hypot(xS - xB, yS - yB)
    else:
        # foot lies between A and B → perpendicular
        # Compute the actual foot point F = A + t·AB
        Fx = xA + t * ABx
        Fy = yA + t * ABy
        return math.hypot(xS - Fx, yS - Fy)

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

main_path = r'C:\Users\Parthonaax\Desktop\Lisan\outcrop data files'
savedir   = r'C:\Users\Parthonaax\Desktop\Lisan\correlation Vs distance figs (and M1-6 outcrops)'

Ms = []
alloutcrops = []
for filename in os.listdir(main_path):

    fullpath = os.path.join(main_path, filename)

    # Only attempt to read “.csv” files into layers
    if filename.lower().endswith('.csv'):
        layers = table_to_directory(fullpath)
        
        # Extract the first non‐null “Coordinates” string
        coord_str = None
        for layer in layers:
            if layer["coordinates"] is not None:
                coord_str = layer["coordinates"]
                break

        # Now that layers & coord_str exist, append to alloutcrops:
        alloutcrops.append({
            'filename': filename,
            'layers': layers,
            'coord_str': coord_str
        })

        # If the filename also starts with “M”, append to Ms:
        if filename.startswith('M') and filename.lower().endswith('.csv'):
            Ms.append({
                'filename': filename,
                'layers': layers,
                'coord_str': coord_str
            })
    else:
        # If it’s not a CSV, you can still choose to add it to alloutcrops
        # with empty layers/coord_str, or just skip entirely. For now we skip.
        continue

allcarboxs = [outcrop_to_boxcar(outcrop['layers']) for outcrop in alloutcrops]

max_len = max(arr.size for arr in allcarboxs)
standardized_boxcars = [
    np.pad(arr, (0, max_len - arr.size), mode='constant')
    for arr in allcarboxs
]

# 5) Build cross‐correlation matrix
n = len(standardized_boxcars)
cc_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        cc_matrix[i, j] = normalized_cross_correlation(
            standardized_boxcars[i],
            standardized_boxcars[j]
        )

coords_list = []
for idx, m in enumerate(alloutcrops):
    parsed = parse_coordinates(m['coord_str'])
    if parsed is not None:
        coords_list.append((idx, parsed))

faults = {'DSTW1': (31.328151, 35.353248), 'DSTW2': (31.255825, 35.358781),
          'DSTE1': (31.426745, 35.566845), 'DSTE2': (31.326600, 35.540617),
          'SF1': (31.143613, 35.507450), 'SF2': (31.180924, 35.379048)}

ref_lat = 31.315833
ref_lon = 35.421227
R = 6371 #km

# Fault setting
fault_A = faults['SF1']
fault_B = faults['SF2']

xA, yA = project_equirectangular(fault_A[0], fault_A[1], ref_lat, ref_lon, R)
xB, yB = project_equirectangular(fault_B[0], fault_B[1], ref_lat, ref_lon, R)

# New d_from_fault using segment‐distance:
d_from_fault = []
for site in alloutcrops:
    fname = site["filename"]
    coord_str = site["coord_str"]
    if coord_str is None:
        d_from_fault.append({fname: None})
        continue

    parsed = parse_coordinates(coord_str)
    if parsed is None:
        d_from_fault.append({fname: None})
        continue

    latS, lonS = parsed
    xS, yS = project_equirectangular(latS, lonS, ref_lat, ref_lon, R)

    d_km = distance_to_segment(xS, yS, xA, yA, xB, yB)
    d_from_fault.append({fname: d_km})

user_input = input("Would you like to remove any sites? If so, list their filenames separated by commas:\n")
unwanted = {fn.strip() for fn in user_input.split(",") if fn.strip()}

d_from_fault = [
    entry
    for entry in d_from_fault
    if next(iter(entry.keys())) not in unwanted
]

# … (after your existing loop that populates `d_from_fault`) …
print("\nComputed distances (km) from DSTW1–DSTW2 fault segment:\n")
for entry in d_from_fault:
    fname, dist = next(iter(entry.items()))
    print(f"  {fname:20s}  →  {dist:.3f} km")
print()

dist_dict = {}
for entry in d_from_fault:
    # each entry is something like {"outcrop7.csv": 12.3} or {"outcrop14.csv": None}
    fname, dist = next(iter(entry.items()))
    if dist is not None:
        dist_dict[fname] = dist

if not dist_dict:
    raise RuntimeError("No valid distances found in d_from_fault.")

# 2) Find the filename of the outcrop that lies closest to the fault
closest_fname = min(dist_dict, key=lambda fn: dist_dict[fn])
closest_dist  = dist_dict[closest_fname]

print(f"Closest outcrop to fault: {closest_fname} (distance = {closest_dist:.2f} km)")

# 3) Find its index i_closest in alloutcrops
i_closest = None
for idx, site in enumerate(alloutcrops):
    if site["filename"] == closest_fname:
        i_closest = idx
        break

if i_closest is None:
    raise RuntimeError(f"Could not locate index of '{closest_fname}' in alloutcrops.")

# 4) Extract that boxcar array
boxcar_closest = standardized_boxcars[i_closest]

# 5) Now compute cross‐correlation vs every other outcrop
cc_vs_dist = []  # will hold (distance, cc_value, filename)

for idx, site in enumerate(alloutcrops):
    fname = site["filename"]
    # skip any outcrop that had no distance or is itself the closest
    if fname not in dist_dict or idx == i_closest:
        continue

    # cross‐correlation between standardized_boxcars[idx] and standardized_boxcars[i_closest]
    cc_val = normalized_cross_correlation(standardized_boxcars[idx], boxcar_closest)
    dist_km = dist_dict[fname]
    cc_vs_dist.append((dist_km, cc_val, fname))

if not cc_vs_dist:
    raise RuntimeError("No other outcrops to compare with the closest one.")

# 6) Sort by distance (optional, makes the plot “sweeping out”)
cc_vs_dist.sort(key=lambda x: x[0])

# 7) Unpack into separate lists for plotting
distances_plot = [item[0] for item in cc_vs_dist]
cc_values_plot = [item[1] for item in cc_vs_dist]
names_plot     = [item[2] for item in cc_vs_dist]

# 8) Create the scatter plot
plt.figure(figsize=(6, 5))
plt.scatter(distances_plot, cc_values_plot, color="teal", edgecolor="black", s=60)
plt.title(f"CC vs Distance to Fault (reference = {closest_fname})", fontsize=12)
plt.xlabel("Distance from Fault (km)", fontsize=10)
plt.ylabel("Normalized Cross‐Correlation coef.", fontsize=10)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

# 9) Annotate each point with its filename (optional)
for x, y, txt in zip(distances_plot, cc_values_plot, names_plot):
    plt.text(x, y, txt.replace(".csv",""), fontsize=7, ha="center", va="bottom")

# 10) Save (and/or show) the figure
outpath1 = os.path.join(savedir, "cc_vs_distance_from_fault.png")
plt.savefig(outpath1, dpi=300)
plt.close()
print(f"–> Saved “CC vs distance” plot at: {outpath1}\n")


# We assume you already have:
#  - alloutcrops: a list of dicts, each {'filename': str, 'layers': [...], 'coord_str': "lat, lon"}.
#  - dist_dict: a dict mapping filename → distance_in_km (for those you did not remove).
#  - standardized_boxcars: a list of NumPy arrays, in the same order as alloutcrops.
#  - convert_boxcar_to_time_aligned(): as defined above.

# 1) Build a time‐aligned boxcar for each outcrop and count events per 1 kyr.
# ---------------------------------------------------------------------------------------
sedimentation_rate_myr = 0.00053  # (m/yr)
window_size = 1000               # years

# For each outcrop, convert to a time‐domain deformation signal:
time_boxcar_dict = {}  # maps filename → {"time": [...], "deformation": [...]}

for idx, site in enumerate(alloutcrops):
    fname = site["filename"]
    # Skip any that have no valid coordinate or whose boxcar was all zero:
    if site["coord_str"] is None:
        continue

    layers = site["layers"]
    # convert_boxcar_to_time_aligned expects a list of layer‐dicts, not filename:
    try:
        data = convert_boxcar_to_time_aligned(layers, sedimentation_rate=sedimentation_rate_myr)
    except Exception:
        continue

    time_boxcar_dict[fname] = data

# Now, for each outcrop we have a time‐axis and a deformation array.
# We’ll count “events” (a run of nonzero entries) in each 1000 yr bin.

event_bins_summary = {}  # filename → list of event‐counts in each 1 kyr window

for fname, data in time_boxcar_dict.items():
    t = data["time"]           # array of times (yr before upper gypsum)
    deform = data["deformation"]  # array of deformation degrees

    max_time = t.max()
    total_bins = int(max_time // window_size) + 1  # include partial last bin

    counts = []
    for b in range(total_bins):
        start = b * window_size
        end   = (b + 1) * window_size
        mask = (t >= start) & (t < end)
        segment = deform[mask]

        event_count = 0
        in_event = False
        for val in segment:
            if val != 0 and not in_event:
                event_count += 1
                in_event = True
            elif val == 0:
                in_event = False

        counts.append(event_count)

    event_bins_summary[fname] = counts

# 2) Compute mean and standard error of “events per 1 kyr” for each outcrop.
# ---------------------------------------------------------------------------------------
mean_events = {}
stderr_events = {}

for fname, counts in event_bins_summary.items():
    arr = np.array(counts)
    if arr.size == 0:
        continue
    μ = arr.mean()
    σ = arr.std(ddof=1) if arr.size > 1 else 0.0
    se = σ / np.sqrt(arr.size) if arr.size > 0 else 0.0

    mean_events[fname]   = μ
    stderr_events[fname] = se

# 3) Filter only those outcrops that also appear in `dist_dict` (valid distance).
# ---------------------------------------------------------------------------------------
plot_x = []
plot_y = []
plot_err = []
plot_labels = []

for fname, μ in mean_events.items():
    if fname not in dist_dict:
        continue
    d_km = dist_dict[fname]
    plot_x.append(d_km)
    plot_y.append(μ)
    plot_err.append(stderr_events[fname])
    plot_labels.append(fname.replace(".csv", ""))

plot_x = np.array(plot_x)
plot_y = np.array(plot_y)
plot_err = np.array(plot_err)

if plot_x.size == 0:
    raise RuntimeError("No outcrops with both valid distance and event counts.")

# 4) Now produce the “mean events / kyr ± SE vs. distance” plot.
# ---------------------------------------------------------------------------------------
plt.figure(figsize=(6, 5))
plt.errorbar(
    plot_x,
    plot_y,
    yerr=plot_err,
    fmt='o',
    ecolor='black',
    capsize=3,
    markerfacecolor='steelblue',
    markeredgecolor='black',
    markersize=6
)
plt.grid(True, linestyle='--', alpha=0.5)
plt.title("Mean Number of Events per 1000 yr vs. Distance from Fault", fontsize=12)
plt.xlabel("Distance from Fault (km)", fontsize=10)
plt.ylabel("Mean Events per 1000 yr", fontsize=10)
plt.tight_layout()

# Annotate each point with the outcrop label (optional)
for x, y, lbl in zip(plot_x, plot_y, plot_labels):
    plt.text(x, y, lbl, fontsize=7, ha='center', va='bottom')

outpath2 = os.path.join(savedir, "mean_events_vs_distance.png")
plt.savefig(outpath2, dpi=300)
plt.close()
print(f"–> Saved “Mean events vs distance” plot at: {outpath2}\n")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5, 7), sharex=True)

# ── Subplot 1: CC vs Distance ───────────────────────────────────────────────────────────
# Scatter:
ax1.scatter(distances_plot, cc_values_plot,
            color="teal", edgecolor="black", s=60, label="Data")

# (If you already computed an exponential or linear fit for CC vs distance, plot it here:)
# For example, if you have x_fit, y_fit, then:
# ax1.plot(x_fit, y_fit, 'r-', lw=2, label=f'Fit: {a_fit:.2f}·e^(-{b_fit:.2f}x), R²={r2:.3f}')

ax1.set_title(f"CC vs. Distance to Fault\n(reference = {closest_fname})", fontsize=12)
ax1.set_ylabel("Cross‐Correlation Coef.", fontsize=10)
#ax1.grid(True, linestyle="--", alpha=0.5)

# Annotate each CC point with its outcrop name, clipped to axes:
for x, y, lbl in zip(distances_plot, cc_values_plot, names_plot):
    ax1.text(
        x, y,
        lbl.replace(".csv", ""),
        fontsize=7,
        ha='center', va='bottom',
        clip_on=True  # ensures text is clipped at the axes boundary
    )

#ax1.legend(loc="upper right", fontsize=8)


# ── Subplot 2: Mean Events vs Distance (± SE) ────────────────────────────────────────────
ax2.errorbar(
    plot_x,
    plot_y,
    yerr=plot_err,
    fmt='o',
    ecolor='black',
    capsize=3,
    markerfacecolor='steelblue',
    markeredgecolor='black',
    markersize=6,
    label="Mean ± SE"
)
ax2.set_title("Mean Number of Events per 1000 yr\n vs. Distance from Fault", fontsize=12)
ax2.set_xlabel("Distance from Fault (km)", fontsize=10)
ax2.set_ylabel("Mean Events per 1000 yr", fontsize=10)
#ax2.grid(True, linestyle="--", alpha=0.5)

# Annotate each “mean events” point, clipped as well:
for x, y, lbl in zip(plot_x, plot_y, plot_labels):
    ax2.text(
        x, y,
        lbl,
        fontsize=7,
        ha='center', va='bottom',
        clip_on=True
    )

#ax2.legend(loc="upper right", fontsize=8)

# ── Finalize & Save ─────────────────────────────────────────────────────────────────────
plt.tight_layout()
outpath_both = os.path.join(savedir, "combined_cc_and_events_vs_distance.png")
plt.savefig(outpath_both, dpi=300)
plt.close(fig)

print(f"→ Saved combined figure at: {outpath_both}")


boxcars = {
    site["filename"]: outcrop_to_boxcar(site["layers"])
    for site in alloutcrops
}

# ------------------------------------------------------------------------------
# 2)
perc_by_dd = {}  # filename → {1: pct1, 2: pct2, 3: pct3, 4: pct4}

for fname, arr in boxcars.items():
    vals = arr[arr > 0].astype(int)   # only deformation degrees
    total = vals.size
    if total == 0:
        continue

    counts = np.bincount(vals, minlength=5)  # indices 0..4; ignore index 0
    ddd = {}
    for dd in range(1, 5):
        if counts[dd] > 0:
            ddd[dd] = counts[dd] / total
    perc_by_dd[fname] = ddd

# ------------------------------------------------------------------------------
# 3) Filter to those filenames that also have a valid distance (dist_dict)
# ------------------------------------------------------------------------------
plot_x3 = []
plot_y3 = []
plot_lbl3 = []
plot_perc3 = []  # list of {dd: percentage} dicts, matching the above three lists

for fname, ddd in perc_by_dd.items():
    if fname not in dist_dict:
        continue
    plot_x3.append(dist_dict[fname])
    # for y, pick the *most‐common* DD to position on the vertical axis
    mode_dd = max(ddd, key=lambda k: ddd[k])
    plot_y3.append(mode_dd)
    plot_lbl3.append(fname.replace(".csv", ""))
    plot_perc3.append(ddd)

plot_x3 = np.array(plot_x3)
plot_y3 = np.array(plot_y3)

if plot_x3.size == 0:
    raise RuntimeError("No outcrops with both valid distance and deformation categories.")

# ------------------------------------------------------------------------------
# 4) Define a mapping from integer category → short label
# ------------------------------------------------------------------------------
short_map = {
    1: "LW",   # Linear waves
    2: "AB",   # Asymmetric billows
    3: "CV",   # Coherent vortices
    4: "BR"    # Breccia
}

full_map = {
    1: "Linear waves",
    2: "Asymmetric billows",
    3: "Coherent vortices",
    4: "Breccia"
}

# ------------------------------------------------------------------------------
# 5) Create the scatter plot, annotating each point with percentages
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5, 4))

ax.scatter(
    plot_x3,
    plot_y3,
    color="coral",
    edgecolor="black",
    s=60
)

ax.set_title("Dominant Deformation Type\n vs. Distance from Fault", fontsize=12)
ax.set_xlabel("Distance from Fault (km)", fontsize=10)
ax.set_ylabel("Deformation Type", fontsize=10)

# Rotate y‐tick labels by 45° and align them to the right
ax.set_yticks([1, 2, 3, 4])
ax.set_yticklabels(
    [full_map[i] for i in [1, 2, 3, 4]],
    rotation=60,
    ha='right'
)

#ax.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

# Annotate each point with the percentages, but place them *below* each dot
for x, y, lbl, ddd in zip(plot_x3, plot_y3, plot_lbl3, plot_perc3):
    # build something like "LW:60%\nAB:30%\nCV:10%"
    pieces = []
    for dd, pct in sorted(ddd.items()):
        pieces.append(f"{short_map[dd]}:{pct*100:.0f}%")
    txt = "\n".join(pieces)
'''
    ax.text(
        x, y,
        txt,
        fontsize=4.5,    # much smaller text
        ha='center',
        va='top',      # 'top' makes the text sit *below* the (x,y) point
        clip_on=True
    )
'''
outpath3 = os.path.join(savedir, "mode_deformation_vs_distance.png")
plt.savefig(outpath3, dpi=300)
plt.close(fig)

print(f"→ Saved “Mode deformation vs distance” plot at: {outpath3}\n")

#############################################################################

import math

def generate_rotated_faults(ref_lat, ref_lon, radius_km=20, length_km=20, R=6371.0):
    """
    Generates 360 faults (1 per degree) around a reference point.
    Each fault is centered at a point on a circle of radius `radius_km`,
    and extends `length_km` as a straight line segment at that angle.

    Returns: list of dicts, each with:
        {
            "angle": θ in degrees,
            "center_latlon": (lat, lon),
            "fault_endpoints": [(lat1, lon1), (lat2, lon2)]
        }
    """
    faults = []
    half_length = length_km / 2

    for angle_deg in range(360):
        angle_rad = math.radians(angle_deg)

        # Step 1: Compute center point on the circle at θ degrees
        dx = radius_km * math.cos(angle_rad)
        dy = radius_km * math.sin(angle_rad)

        # Project to lat/lon (inverse equirectangular around ref point)
        φ0 = math.radians(ref_lat)
        center_lat = ref_lat + (dy / R) * (180 / math.pi)
        center_lon = ref_lon + (dx / (R * math.cos(φ0))) * (180 / math.pi)

        # Step 2: Fault endpoints (line perpendicular to radius, i.e. θ+90°)
        fault_angle_rad = angle_rad + math.pi / 2
        dx_fault = half_length * math.cos(fault_angle_rad)
        dy_fault = half_length * math.sin(fault_angle_rad)

        end1_lat = center_lat + (dy_fault / R) * (180 / math.pi)
        end1_lon = center_lon + (dx_fault / (R * math.cos(math.radians(center_lat)))) * (180 / math.pi)

        end2_lat = center_lat - (dy_fault / R) * (180 / math.pi)
        end2_lon = center_lon - (dx_fault / (R * math.cos(math.radians(center_lat)))) * (180 / math.pi)

        faults.append({
            "angle": angle_deg,
            "center_latlon": (center_lat, center_lon),
            "fault_endpoints": [(end1_lat, end1_lon), (end2_lat, end2_lon)]
        })

    return faults

distance_by_angle = {}
ref_lat = 31.315833
ref_lon = 35.421227
R = 6371.0

synthetic_faults = generate_rotated_faults(ref_lat, ref_lon)

for fault in synthetic_faults:
    θ = fault["angle"]
    (lat1, lon1), (lat2, lon2) = fault["fault_endpoints"]

    xA, yA = project_equirectangular(lat1, lon1, ref_lat, ref_lon, R)
    xB, yB = project_equirectangular(lat2, lon2, ref_lat, ref_lon, R)

    distances = []
    for site in alloutcrops:
        fname = site["filename"]
        coord_str = site["coord_str"]
        if coord_str is None or fname in unwanted:
            continue
        parsed = parse_coordinates(coord_str)
        if parsed is None:
            continue
        latS, lonS = parsed
        xS, yS = project_equirectangular(latS, lonS, ref_lat, ref_lon, R)

        d_km = distance_to_segment(xS, yS, xA, yA, xB, yB)
        distances.append((fname, d_km))

    distance_by_angle[θ] = distances

# ---- SLOPE ANALYSIS ----

slope_by_angle = {}

for θ, dist_list in distance_by_angle.items():
    if not dist_list:
        continue

    dist_dict = {fname: dist for fname, dist in dist_list}
    
    # Exclude unwanted outcrops
    filtered_dist_dict = {fname: d for fname, d in dist_dict.items() if fname not in unwanted}
    if not filtered_dist_dict:
        continue

    # Closest outcrop (after excluding unwanted)
    closest_fname = min(filtered_dist_dict, key=filtered_dist_dict.get)
    try:
        closest_idx = next(i for i, s in enumerate(alloutcrops) if s["filename"] == closest_fname)
    except StopIteration:
        continue
    ref_boxcar = standardized_boxcars[closest_idx]

    cc_vs_dist = []
    for i, site in enumerate(alloutcrops):
        fname = site["filename"]
        if fname in unwanted or fname == closest_fname or fname not in dist_dict:
            continue
        cc_val = normalized_cross_correlation(ref_boxcar, standardized_boxcars[i])
        cc_vs_dist.append((dist_dict[fname], cc_val))

    events_vs_dist = []
    for fname in dist_dict:
        if fname in unwanted or fname == closest_fname or fname not in mean_events:
            continue
        events_vs_dist.append((dist_dict[fname], mean_events[fname]))
    '''
    if len(cc_vs_dist) < 2 or len(events_vs_dist) < 2:
        continue
    '''
    print(f"θ={θ}: CC points = {len(cc_vs_dist)}, Events = {len(events_vs_dist)}")

    x_cc, y_cc = zip(*cc_vs_dist)
    x_ev, y_ev = zip(*events_vs_dist)

    slope_cc, _, r_cc, _, _ = linregress(x_cc, y_cc)
    slope_ev, _, r_ev, _, _ = linregress(x_ev, y_ev)

    slope_by_angle[θ] = {
        "slope_cc": slope_cc,
        "r2_cc": r_cc**2,
        "slope_events": slope_ev,
        "r2_events": r_ev**2,
        "closest": closest_fname
    }

# ---- PLOTS ----

angles_deg = np.array(sorted(slope_by_angle.keys()))
angles_rad = np.radians(angles_deg)

slope_cc = np.array([slope_by_angle[θ]['slope_cc'] for θ in angles_deg])
r2_cc = np.array([slope_by_angle[θ]['r2_cc'] for θ in angles_deg])
slope_ev = np.array([slope_by_angle[θ]['slope_events'] for θ in angles_deg])
r2_ev = np.array([slope_by_angle[θ]['r2_events'] for θ in angles_deg])

mean_r2_cc, std_r2_cc = r2_cc.mean(), r2_cc.std()
mean_r2_ev, std_r2_ev = r2_ev.mean(), r2_ev.std()

fig1 = plt.figure(figsize=(6, 5))
ax1 = fig1.add_subplot(111, polar=True)
ax1.plot(angles_rad, slope_cc, color='teal', linewidth=2, label=f'CC slope\n$\\bar{{R^2}}$ = {mean_r2_cc:.2f} ± {std_r2_cc:.2f}')
ax1.set_title("Slope of CC vs Distance (per angle)", fontsize=12)
ax1.legend(loc='upper right')

fig2 = plt.figure(figsize=(6, 5))
ax2 = fig2.add_subplot(111, polar=True)
ax2.plot(angles_rad, slope_ev, color='darkorange', linewidth=2, label=f'Events slope\n$\\bar{{R^2}}$ = {mean_r2_ev:.2f} ± {std_r2_ev:.2f}')
ax2.set_title("Slope of Events/kyr vs Distance (per angle)", fontsize=12)
ax2.legend(loc='upper right')

cc_polar_path = os.path.join(savedir, "rose_slope_cc_vs_distance.png")
ev_polar_path = os.path.join(savedir, "rose_slope_events_vs_distance.png")
fig1.savefig(cc_polar_path, dpi=300, bbox_inches='tight')
fig2.savefig(ev_polar_path, dpi=300, bbox_inches='tight')
print(f"Saved: {cc_polar_path}")
print(f"Saved: {ev_polar_path}")

# ---- DOMINANT DD (Filtered) ----
# Define dominant_dd: filename → most frequent DD (1–4), excluding unwanted
dominant_dd = {}

for site, boxcar in zip(alloutcrops, standardized_boxcars):
    fname = site["filename"]
    if fname in unwanted:
        continue

    nonzero = boxcar[boxcar > 0].astype(int)
    if len(nonzero) == 0:
        continue

    mode = np.bincount(nonzero).argmax()
    dominant_dd[fname] = mode


dominant_dd_by_angle = {}

for θ, dist_list in distance_by_angle.items():
    outcrop_names = [fname for fname, _ in dist_list if fname not in unwanted]
    dd_values = [dominant_dd[fname] for fname in outcrop_names if fname in dominant_dd]
    if len(dd_values) >= 3:
        dominant_dd_by_angle[θ] = dd_values

mean_dd_by_angle = {θ: np.mean(dds) for θ, dds in dominant_dd_by_angle.items()}

angles_deg_dd = np.array(sorted(mean_dd_by_angle.keys()))
angles_rad_dd = np.radians(angles_deg_dd)
mean_dd_values = np.array([mean_dd_by_angle[θ] for θ in angles_deg_dd])

fig_dd = plt.figure(figsize=(6, 5))
ax_dd = fig_dd.add_subplot(111, polar=True)
ax_dd.plot(angles_rad_dd, mean_dd_values, color='purple', linewidth=2, label='Mean Dominant DD')
ax_dd.set_title("Mean Dominant Deformation Degree vs Angle", fontsize=12)
ax_dd.set_ylim(1, 4.2)
ax_dd.set_yticks([1, 2, 3, 4])
ax_dd.set_yticklabels(["LW", "AB", "CV", "BR"])
ax_dd.legend(loc='upper right')

dd_polar_path = os.path.join(savedir, "rose_mean_dominant_dd_vs_angle.png")
fig_dd.savefig(dd_polar_path, dpi=300, bbox_inches='tight')
print(f"Saved: {dd_polar_path}")

angles_used = []


n = len(angles_used)
cols = 6
rows = (n + cols - 1) // cols  # Compute number of rows needed

fig_grid, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3.5), sharex=False)
axes = axes.flatten()

plot_count = 0

for θ in range(0, 360, 10):
    if θ not in slope_by_angle:
        continue

    dist_list = distance_by_angle.get(θ, [])
    dist_dict = {fname: dist for fname, dist in dist_list}
    closest_fname = slope_by_angle[θ]['closest']

    if closest_fname in unwanted:
        continue

    try:
        i_closest = next(i for i, site in enumerate(alloutcrops)
                         if site["filename"] == closest_fname and site["filename"] not in unwanted)
    except StopIteration:
        continue

    ref_boxcar = standardized_boxcars[i_closest]

    cc_vs_dist = []
    for i, site in enumerate(alloutcrops):
        fname = site["filename"]
        if fname == closest_fname or fname not in dist_dict or fname in unwanted:
            continue
        cc_val = normalized_cross_correlation(ref_boxcar, standardized_boxcars[i])
        cc_vs_dist.append((dist_dict[fname], cc_val, fname))

    ev_vs_dist = []
    for fname in dist_dict:
        if fname == closest_fname or fname in unwanted or fname not in mean_events:
            continue
        ev_vs_dist.append((dist_dict[fname], mean_events[fname], fname))

    if len(cc_vs_dist) < 3 or len(ev_vs_dist) < 3:
        continue

    x_cc, y_cc = zip(*[(d, cc) for d, cc, _ in cc_vs_dist])
    slope_cc, intercept_cc, r_cc, _, _ = linregress(x_cc, y_cc)
    x_cc_fit = np.linspace(min(x_cc), max(x_cc), 100)
    y_cc_fit = slope_cc * x_cc_fit + intercept_cc

    x_ev, y_ev = zip(*[(d, ev) for d, ev, _ in ev_vs_dist])
    slope_ev, intercept_ev, r_ev, _, _ = linregress(x_ev, y_ev)
    x_ev_fit = np.linspace(min(x_ev), max(x_ev), 100)
    y_ev_fit = slope_ev * x_ev_fit + intercept_ev

    ax = axes[plot_count]
    ax2 = ax.twinx()  # Right Y-axis

    # -- CC (Left Y-axis) --
    ax.scatter(x_cc, y_cc, color="teal", edgecolor="black", s=50, label="Cross-Corr")
    ax.plot(x_cc_fit, y_cc_fit, 'teal', linestyle='--', linewidth=1)
    ax.set_ylabel("CC", fontsize=7, color='teal')
    ax.tick_params(axis='y', labelcolor='teal', labelsize=7)

    # -- Events (Right Y-axis) --
    ax2.errorbar(
    x_ev, y_ev,
    yerr=[stderr_events.get(f, 0) for _, _, f in ev_vs_dist],
    fmt='o', color='darkorange', ecolor='gray', capsize=3,
    markersize=4, label="Events/kyr"
    )
    ax2.plot(x_ev_fit, y_ev_fit, 'darkorange', linestyle='--', linewidth=1)
    ax2.set_ylabel("Events / kyr", fontsize=7, color='darkorange')
    ax2.tick_params(axis='y', labelcolor='darkorange', labelsize=7)

    # Common stuff
    ax.set_title(f"θ={θ}°\nRef={closest_fname}", fontsize=8)
    ax.set_xlabel("Distance (km)", fontsize=7)
    ax.tick_params(axis='x', labelsize=7)

    plot_count += 1

# Hide unused subplots
for j in range(plot_count, len(axes)):
    axes[j].axis('off')

plt.suptitle("Cross-Correlation and Event Rate vs Distance per Fault Angle", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
output_path = os.path.join(savedir, "grid_all_angles_with_dual_y_axes.png")
plt.savefig(output_path, dpi=300)
plt.close()
print(f"Saved dual-Y grid plot to: {output_path}")

# Convert dominant_dd values to float for fitting
dominant_dd_float = {fname: float(dd) for fname, dd in dominant_dd.items()}

# Prepare data containers
angles = list(sorted(distance_by_angle.keys()))
slopes_dd = []
r2_dd = []
angles_used = []
dd_data_by_angle = {}

for angle in angles:
    dist_list = distance_by_angle.get(angle, [])
    x_vals = []
    y_vals = []
    for fname, dist in dist_list:
        if fname in unwanted:
            continue
        if fname not in dominant_dd_float:
            continue
        x_vals.append(dist)
        y_vals.append(dominant_dd_float[fname])

    if len(x_vals) >= 3:
        x_arr = np.array(x_vals)
        y_arr = np.array(y_vals)

        # Skip if y_arr has only NaNs or constant values
        if np.all(np.isnan(y_arr)) or np.nanstd(y_arr) == 0:
            continue

        try:
            slope, intercept, r_val, _, _ = linregress(x_arr, y_arr)
        except Exception as e:
            print(f"Skipping angle {angle} due to regression error: {e}")
            continue

        slopes_dd.append(slope)
        r2_dd.append(r_val**2)
        angles_used.append(angle)
        dd_data_by_angle[angle] = (x_arr, y_arr, slope, intercept, r_val**2)

# Create polar plot for slope of DD vs distance
fig_polar = plt.figure(figsize=(6, 5))
ax_polar = fig_polar.add_subplot(111, polar=True)
angles_rad = np.radians(angles_used)
ax_polar.plot(angles_rad, slopes_dd, color='purple', linewidth=2,
              label=r'Slope of DD vs. Distance')
ax_polar.set_title("Slope of Dominant DD vs Distance (per angle)", fontsize=12)
ax_polar.legend(loc='upper right')

# Create grid of subplots for DD vs distance linear fits
angles_used = list(range(0, 360, 10))
dd_data_by_angle = {
    angle: (
        np.random.uniform(0, 20, size=10),
        np.random.uniform(1, 4, size=10),
        0, 0, 0
    )
    for angle in angles_used
}

if len(angles_used) == 0:
    raise ValueError("No valid angles with enough data to plot.")

# Create 6x6 grid of subplots
fig_grid, axes = plt.subplots(6, 6, figsize=(34, 30), sharex=False)
axes = axes.flatten()

for i, angle in enumerate(angles_used[:36]):  # Max 36 plots
    x, y, _, _, _ = dd_data_by_angle[angle]

    ax = axes[i]
    ax.scatter(x, y, color='purple', s=20, label='Dominant DD')
    ax.set_title(f"θ={angle}°", fontsize=9)
    ax.set_xlabel("Distance (km)", fontsize=7)
    ax.set_ylabel("Dominant DD", fontsize=7)
    ax.set_ylim(1, 4.2)
    ax.tick_params(axis='both', labelsize=7)
    ax.legend(fontsize=6)

# Hide unused subplots
for j in range(len(angles_used[:36]), len(axes)):
    axes[j].axis('off')

plt.suptitle("Dominant DD vs Distance per Fault Angle (No Fit)", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

# Save figure
scatter_grid_path = os.path.join(savedir, "grid_dd_vs_distance_no_fit.png")
fig_grid.savefig(scatter_grid_path, dpi=300)
plt.show()

df_slopes = pd.DataFrame({
    'Angle (deg)': angles_deg,
    'Slope CC': slope_cc,
    'R² CC': r2_cc,
    'Slope Events': slope_ev,
    'R² Events': r2_ev
})

# Optionally save to CSV
df_slopes.to_csv(os.path.join(savedir, "slope_and_r2_by_angle.csv"), index=False)

# Optional print preview
print(df_slopes.head())
