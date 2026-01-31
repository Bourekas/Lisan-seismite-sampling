import os
import math
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from collections import defaultdict
from scipy.optimize import curve_fit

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

# ── Main Workflow ──

main_path = r'C:\Users\Parthonaax\Desktop\Lisan\outcrop data files'
savedir   = r'C:\Users\Parthonaax\Desktop\Lisan\correlation Vs distance figs (and M1-6 outcrops)'

# 1) Read all “M*.csv” files into Ms = [ {filename, layers, coord_str}, … ]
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

if len(Ms) == 0:
    raise RuntimeError(f"No files starting with 'M' found in {main_path}.")

'''
# 2) For each outcrop, draw & save the column PNG
for m in Ms:
    outplot(m['layers'], m['filename'], savedir)
'''
# 3) Convert each outcrop to a boxcar array
boxcars = [ outcrop_to_boxcar(m['layers']) for m in Ms ]
allcarboxs = [outcrop_to_boxcar(outcrop['layers']) for outcrop in alloutcrops]

# 4) Pad all boxcars to equal length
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

# 6) Plot & save the CC matrix heatmap
fig_name = "cross_correlation_boxcar_matrix_forMaxCCC(best_lag).png"
fig_path = os.path.join(savedir, fig_name)

plt.figure(figsize=(8, 6))
contour = plt.contourf(np.arange(n), np.arange(n), cc_matrix, cmap="viridis", levels=100)
plt.colorbar(contour, label="Cross-Correlation Coefficient")
plt.title("Cross-Correlation of Boxcar Signals", fontsize=12)
plt.xlabel("Outcrop Index")
plt.ylabel("Outcrop Index")
plt.xticks(ticks=np.arange(n), labels=[f"O{i+1}" for i in range(n)], rotation=45)
plt.yticks(ticks=np.arange(n), labels=[f"O{i+1}" for i in range(n)])

cc_count = 0
for i in range(n):
    for j in range(i + 1, n):
        if abs(cc_matrix[i, j]) >= 0.5:
            cc_count += 1
        # … (annotation if you still need it) …

total_pairs = n * (n - 1) / 2
n_over_threshold = (cc_count / total_pairs) * 100
print(f"\n% of unique pairs where |CC| ≥ 0.5: {n_over_threshold:.1f}%\n")


plt.tight_layout()
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Cross-correlation figure saved at: {fig_path}")

# 7) Parse each outcrop’s coordinates into (lat, lon) if possible
coords_list = []
for idx, m in enumerate(alloutcrops):
    parsed = parse_coordinates(m['coord_str'])
    if parsed is not None:
        coords_list.append((idx, parsed))

if len(coords_list) < 2:
    raise RuntimeError("Not enough outcrops with valid coordinates to plot CC vs distance.")

# 8) Build distance‐vs‐CC pairs
distances = []
cc_values = []
for (i, (lat1, lon1)) in coords_list:
    for (j, (lat2, lon2)) in coords_list:
        if j <= i:
            continue
        dist_km = haversine(lat1, lon1, lat2, lon2)
        cc_val = cc_matrix[i, j]
        # Only keep positive CC (you can remove the >0 filter if you wish)
        if not np.isnan(cc_val) and cc_val > 0:
            distances.append(dist_km)
            cc_values.append(cc_val)

# 9) Scatter‐plot CC vs distance
scatter_path = os.path.join(savedir, "distance_vs_ccc_boxcar_realcoords.png")
plt.figure(figsize=(5, 5))
plt.scatter(distances, cc_values, color='teal', edgecolor='black', s=60)
plt.title("Boxcar Cross-Correlation vs Distance Between Outcrops", fontsize=12)
plt.xlabel("Distance (km)")
plt.ylabel("Cross-Correlation Coefficient")
plt.tight_layout()
plt.savefig(scatter_path, dpi=300)
plt.close()
print(f"Distance vs CC scatter saved at: {scatter_path}")

# 10) bluid a plor of sorted distance Vs cc
# 1) Build the dictionary (as you already have):
disVscc = {}
for (i, (lat1, lon1)) in coords_list:
    for (j, (lat2, lon2)) in coords_list:
        if j <= i:
            continue
        dist_km = haversine(lat1, lon1, lat2, lon2)
        cc_val = cc_matrix[i, j]
        # Keep only positive CC (or remove that check if you want ≤0 too)
        if not np.isnan(cc_val) and cc_val > 0:
            disVscc[f"{dist_km}"] = cc_val

# 2) Convert to a list of (distance, cc) tuples, parsing the keys back to float:
pairs = [(float(d), disVscc[d]) for d in disVscc]

# 3) Sort by distance (the first element of each tuple):
pairs_sorted = sorted(pairs, key=lambda x: x[0])

# 4) Split into two lists (x = distances, y = cc values):
distances_sorted = [pt[0] for pt in pairs_sorted]
cc_sorted        = [pt[1] for pt in pairs_sorted]

# 5) Now plot “distance vs cc” with distances in ascending order:
plt.figure(figsize=(5, 5))
plt.plot(distances_sorted, cc_sorted, marker='o', linestyle='-',
         color='teal', markersize=6)
plt.title("Sorted Distance vs. Cross-Correlation", fontsize=12)
plt.xlabel("Distance (km)")
plt.ylabel("Cross-Correlation Coefficient")
plt.tight_layout()
plt.grid(True)

# 6) Save (or show) the figure:
out_path = os.path.join(savedir, "sorted_distance_vs_cc.png")
plt.savefig(out_path, dpi=300)
plt.show()
print(f"Sorted plot saved at: {out_path}")


# ======================= Recurrence plots ============================

alldirs = []
for filename in os.listdir(main_path):
    # Skip exactly that one CSV
    if filename == "copy of outcrop 14 full - Sheet1.csv":
        continue

    fullpath = os.path.join(main_path, filename)
    dir_data = table_to_directory(fullpath)   # this returns a list of layer‐dicts
    alldirs.append(dir_data)

# Now `alldirs` is a list of lists-of-layer‐dicts,
# e.g. [ [ {layer1}, {layer2}, … ], [ … ], … ],
# with copy of outcrop 14 excluded.

sedimentation_rate_myr = 0.00053
time_boxcar_dict = {}

for i, layer_list in enumerate(alldirs):
    outcrop_name = f"Outcrop{i+1}"
    try:
        # Pass `layer_list` directly, since that’s already the list of layer‐dicts:
        time_boxcar_dict[outcrop_name] = convert_boxcar_to_time_aligned(
            layer_list,
            sedimentation_rate=sedimentation_rate_myr
        )
    except Exception as e:
        print(f"Skipping {outcrop_name} due to error: {e}")

# Now `time_boxcar_dict[outcrop_name]` = {"time": [...], "deformation": [...]}

window_size = 1000  # years
event_bins_summary = {}  # will hold lists of event counts per 1 kyr for each outcrop

for outcrop_name, data in time_boxcar_dict.items():
    time = data["time"]
    deformation = data["deformation"]

    max_time = np.max(time)
    total_bins = int(max_time // window_size) + 1  # +1 so we include the last partial bin

    event_counts = []
    for b in range(total_bins):
        start = b * window_size
        end = (b + 1) * window_size
        mask = (time >= start) & (time < end)
        segment = deformation[mask]

        event_count = 0
        in_event = False
        for val in segment:
            if val != 0 and not in_event:
                event_count += 1
                in_event = True
            elif val == 0:
                in_event = False

        event_counts.append(event_count)

    event_bins_summary[outcrop_name] = event_counts

# Determine maximum number of bins across all outcrops
max_bins = max(len(counts) for counts in event_bins_summary.values())

# Build a dict: bin_index → list of event counts (across outcrops) for that bin
bins_across_outcrops = defaultdict(list)
for counts in event_bins_summary.values():
    for b_idx, c in enumerate(counts):
        bins_across_outcrops[b_idx].append(c)

print("\nMean / STD / SE of Deformation Events per 1 000‐Year Window (across outcrops):\n")
for b_idx in range(max_bins):
    bin_counts = bins_across_outcrops[b_idx]
    if len(bin_counts) < 2:
        continue  # skip if only one or zero outcrops contributed to this bin

    bin_mean = np.mean(bin_counts)
    bin_std  = np.std(bin_counts, ddof=1)
    bin_se   = bin_std / np.sqrt(len(bin_counts))

    print(f"{b_idx*1000}-{(b_idx+1)*1000} yrs: "
          f"Mean = {bin_mean:.2f}, STD = {bin_std:.2f}, SE = {bin_se:.2f}, N = {len(bin_counts)}")

all_recurrence_times = []

for name, data in time_boxcar_dict.items():
    time = np.array(data["time"])
    deformation = np.array(data["deformation"])
    
    event_indices = np.where((deformation > 0) & (np.roll(deformation, 1) == 0))[0] #Give me all indices where the value is > 0 AND the value just before was 0

    if len(event_indices) < 2:
        continue

    event_times = time[event_indices]
    recurrence_times = [event_times[i + 1] - event_times[i] for i in range(len(event_times) - 1)]
    all_recurrence_times.extend(recurrence_times)

print(f'\n number of return times: {len(all_recurrence_times)} \n')
# Convert to ka (thousands of years)
recurrence_ka = np.array(all_recurrence_times) / 1000  

# Define fit functions
def exponential(x, a, b):
    return a * np.exp(-b * x)

def polynomial(x, a, b, c):
    return a * x**2 + b * x + c

# Bin the data and normalize
bins = np.linspace(0, max(recurrence_ka), 100)
counts, edges = np.histogram(recurrence_ka, bins=bins, density=False)
probabilities = counts / sum(counts)
centers = (edges[:-1] + edges[1:]) / 2

# Fit exponential and polynomial
popt_exp, _ = curve_fit(exponential, centers, probabilities, p0=(1, 1e-3), maxfev=10000)
exp_pred = exponential(centers, *popt_exp)
ss_res_exp = np.sum((probabilities - exp_pred) ** 2)
ss_tot_exp = np.sum((probabilities - np.mean(probabilities)) ** 2)
r2_exp = 1 - ss_res_exp / ss_tot_exp

popt_poly, _ = curve_fit(polynomial, centers, probabilities)
poly_pred = polynomial(centers, *popt_poly)
ss_res_poly = np.sum((probabilities - poly_pred) ** 2)
ss_tot_poly = np.sum((probabilities - np.mean(probabilities)) ** 2)
r2_poly = 1 - ss_res_poly / ss_tot_poly

# Prepare x for smooth plotting
x_fit = np.linspace(min(centers), max(centers), 500)

# Plot
plt.figure(figsize=(6, 5))
plt.bar(centers, probabilities, width=centers[1]-centers[0],
        color='lightgreen', edgecolor='black', label="Histogram")

# Exponential fit
exp_label = f"Exp: {popt_exp[0]:.2f}·e^(-{popt_exp[1]:.2f}·x)\nR² = {r2_exp:.3f}"
plt.plot(x_fit, exponential(x_fit, *popt_exp), 'r-', label=exp_label)

# Polynomial fit
poly_label = f"Poly: {popt_poly[0]:.2e}x² + {popt_poly[1]:.2e}x + {popt_poly[2]:.2e}\nR² = {r2_poly:.3f}"
plt.plot(x_fit, polynomial(x_fit, *popt_poly), 'b--', label=poly_label)

# Formatting
plt.xlabel("Return time (ka)")
plt.ylabel("Probability Density")
plt.title("Recurrence Time Distribution")
plt.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(savedir, "recurrence_time_distribution_with_fits.png"), dpi=300)
plt.close()

# Store recurrence times by deformation level
recurrence_by_level = defaultdict(list)

for name, data in time_boxcar_dict.items():
    time = np.array(data["time"])
    deformation = np.array(data["deformation"])

    for level in range(1, 5):
        event_indices = np.where((deformation == level) & (np.roll(deformation, 1) != level))[0]

        if len(event_indices) < 2:
            continue

        event_times = time[event_indices]
        recurrence_times = [event_times[i + 1] - event_times[i] for i in range(len(event_times) - 1)]
        recurrence_by_level[level].extend(recurrence_times)

# Define fits
def exp_fit(x, a, b):
    return a * np.exp(-b * x)

def poly_fit(x, a, b, c):
    return a * x**2 + b * x + c

# Plot
fig, axs = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
axs = axs.flatten()

for idx, level in enumerate(range(1, 5)):
    rec_times = recurrence_by_level[level]
    rec_ka = np.array(rec_times) / 1000

    if len(rec_ka) == 0:
        axs[idx].set_title(f"Level {level} (no data)")
        axs[idx].axis('off')
        continue

    bins = np.linspace(0, max(rec_ka), 30)
    counts, edges = np.histogram(rec_ka, bins=bins, density=False)
    probabilities = counts / sum(counts)
    centers = (edges[:-1] + edges[1:]) / 2

    axs[idx].bar(centers, probabilities, width=centers[1] - centers[0],
                 color='lightseagreen', edgecolor='black')

    # Mean and STD
    mean_val = np.mean(rec_ka)
    std_val = np.std(rec_ka)
    axs[idx].axvline(mean_val, color='red', linestyle='--', label=f'Mean = {mean_val:.2f} ka')
    axs[idx].fill_betweenx(
        y=np.linspace(0, max(probabilities), 100),
        x1=mean_val - std_val,
        x2=mean_val + std_val,
        color='gray',
        alpha=0.3,
        label='±1 STD'
    )

    # Fit and annotate
    try:
        # Exponential Fit
        popt_exp, _ = curve_fit(exp_fit, centers, probabilities, maxfev=10000)
        exp_pred = exp_fit(centers, *popt_exp)
        ss_res_exp = np.sum((probabilities - exp_pred) ** 2)
        ss_tot_exp = np.sum((probabilities - np.mean(probabilities)) ** 2)
        r2_exp = 1 - (ss_res_exp / ss_tot_exp)
        exp_label = f"Exp: {popt_exp[0]:.2f}·e^(-{popt_exp[1]:.2f}·x)\nR² = {r2_exp:.3f}"
        axs[idx].plot(centers, exp_pred, color='purple', label=exp_label)

        # Polynomial Fit
        popt_poly, _ = curve_fit(poly_fit, centers, probabilities)
        poly_pred = poly_fit(centers, *popt_poly)
        ss_res_poly = np.sum((probabilities - poly_pred) ** 2)
        ss_tot_poly = np.sum((probabilities - np.mean(probabilities)) ** 2)
        r2_poly = 1 - (ss_res_poly / ss_tot_poly)
        poly_label = f"Poly: {popt_poly[0]:.2e}x² + {popt_poly[1]:.2e}x + {popt_poly[2]:.2e}\nR² = {r2_poly:.3f}"
        axs[idx].plot(centers, poly_pred, color='blue', linestyle='--', label=poly_label)

    except Exception as e:
        axs[idx].text(0.5, 0.9, "Fit error", transform=axs[idx].transAxes, ha='center', color='gray')

    axs[idx].set_title(f"Level {level} (n={len(rec_times)})")
    axs[idx].set_xlabel("Return time (ka)")
    axs[idx].set_ylabel("Probability Density")
    axs[idx].legend(fontsize=7)

plt.suptitle("Recurrence Time Distributions by Deformation Degree", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.96])

fig_path = os.path.join(savedir, "recurrence_time_by_deformation_level_with_fits.png")
plt.savefig(fig_path, dpi=300)
plt.close()

mean_events_per_outcrop = {name: np.mean(events) for name, events in event_bins_summary.items()}
overall_mean = np.mean(list(mean_events_per_outcrop.values()))
overall_median = np.median(list(mean_events_per_outcrop.values()))

# Plot
plt.figure(figsize=(6, 6))
plt.bar(
    mean_events_per_outcrop.keys(),
    mean_events_per_outcrop.values(),
    color='steelblue',
    edgecolor='black'
)
all_means = np.array(list(mean_events_per_outcrop.values()))
overall_std = np.std(all_means, ddof=1) # the STD on the mean events per 1kyr for all outcrops
# Add mean and median lines
plt.axhline(y=overall_mean, color='red', linestyle='--', label=f'Mean = {overall_mean:.2f}, σ = {overall_std:.2f}')

plt.xticks(rotation=45, ha='right')
plt.ylabel('Mean Events per 1000 Years')
plt.title('Mean Number of Events per 1000-Year Bin per Outcrop')
plt.legend()
plt.tight_layout()
plt.show()


# … (everything up to the point where event_bins_summary is computed) …

# 1) Build mean_events_per_outcrop from event_bins_summary (as before)
mean_events_per_outcrop = {
    name: np.mean(events)
    for name, events in event_bins_summary.items()
}

# 2) Define a list of “Outcrop” names in the exact same order as alloutcrops:
all_outcrop_names = [f"Outcrop{i+1}" for i in range(len(alloutcrops))]

# 3) Extract (lat, lon) or None for each outcrop in alloutcrops:
outcrop_coords = []
for i, outcrop_dict in enumerate(alloutcrops):
    coord_str = outcrop_dict.get("coord_str", None)
    if coord_str:
        try:
            lat, lon = map(float, coord_str.split(","))
            outcrop_coords.append((lat, lon))
        except ValueError:
            print(f"Warning: Outcrop {i+1} has invalid coord format: {coord_str!r}")
            outcrop_coords.append(None)
    else:
        outcrop_coords.append(None)

# 4) Identify which indices have valid coordinates AND whose name is in mean_events_per_outcrop:
valid_indices = [
    i
    for i, coord in enumerate(outcrop_coords)
    if (coord is not None) and (all_outcrop_names[i] in mean_events_per_outcrop)
]

# 5) Build filtered_coords to match valid_indices
filtered_coords = [outcrop_coords[i] for i in valid_indices]

# 6) Now compute pairwise “mean event ratio” vs distance:
ratios = []
distances = []
for m in range(len(valid_indices)):
    i = valid_indices[m]
    name_i = all_outcrop_names[i]
    mean_i = mean_events_per_outcrop[name_i]

    for n in range(m + 1, len(valid_indices)):
        j = valid_indices[n]
        name_j = all_outcrop_names[j]
        mean_j = mean_events_per_outcrop[name_j]

        # Avoid division by zero
        if mean_j == 0:
            continue

        ratio = mean_i / mean_j

        lat1, lon1 = filtered_coords[m]
        lat2, lon2 = filtered_coords[n]
        distance_km = haversine(lat1, lon1, lat2, lon2)

        ratios.append(ratio)
        distances.append(distance_km)

# 7) Plot “Mean Event Count Ratio vs Distance”
plt.figure(figsize=(8, 6))
plt.scatter(distances, ratios, color='navy', edgecolor='white', s=70, alpha=0.8)
plt.axhline(1, color='red', linestyle='--', label='Ratio = 1 (Equal events)')

plt.xlabel('Distance between Outcrops (km)', fontsize=12)
plt.ylabel('Mean Event Count Ratio (Outcrop_i / Outcrop_j)', fontsize=12)
plt.title('Mean Event Count Ratio vs. Distance Between Outcrops', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()

