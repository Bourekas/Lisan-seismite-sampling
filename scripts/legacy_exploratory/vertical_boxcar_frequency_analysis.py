import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.signal import spectrogram
from scipy.signal import butter, filtfilt
from scipy.signal import correlate
from scipy.signal import convolve
from decimal import Decimal, ROUND_HALF_UP
from scipy.optimize import curve_fit
from collections import Counter
from collections import defaultdict
from matplotlib.colors import TwoSlopeNorm
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
import seaborn as sns
import pandas as pd
import math
import os

#========================================================FUNCTIONS=====================================================================================

def table_to_directory(filepath):
    """
    Converts a table in CSV format into a structured directory format.
    Additionally, extracts the geographical coordinates of the outcrop if available.
    
    Parameters:
    - filepath (str): Path to the CSV file containing the table.
    
    Returns:
    - list: A list of dictionaries (one per layer) in the specified directory format.
      Each dictionary will include an extra key "coordinates" (if available).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Error: The file '{filepath}' does not exist!")
    
    # Read CSV data as strings (so we don't inadvertently lose information)
    df = pd.read_csv(filepath, dtype=str)
    
    outcrop_directory = []
    section = None

    # Attempt to extract the coordinates from the CSV header or first row.
    coordinates = None
    if "Coordinates" in df.columns:
        # Assume the first non-null entry in the "Coordinates" column is the outcrop location.
        coord_series = df["Coordinates"].dropna()
        if not coord_series.empty:
            coordinates = coord_series.iloc[0].strip()
    
    # Process each row as before
    for index, row in df.iterrows():
        # Check for a section header (e.g., "Section number: ...")
        if isinstance(row[0], str) and "Section number" in row[0]:
            section = row[0]
            continue

        try:
            thickness = float(row[0]) * 10**(-2)  # Convert thickness to meters
        except ValueError:
            continue  # Skip rows that don't have a valid thickness value

        # Extract vorticity (Index 4)
        try:
            vorticity = float(row[4]) if row[4] is not None else None  # Convert to float if exists
        except (ValueError, IndexError):
            vorticity = None  # If conversion fails, set to None
        
        # Identify layer type
        if "Gypsum" in str(row[1]):
            name = "Gypsum"
            color = "darkgoldenrod"
            hatch = "--"
        elif "Conglomerate" in str(row[1]):
            name = "Conglomerate"
            color = "lightgray"
            hatch = ".."
        elif "L" in str(row[1]):
            name = "Aragonite-detritus varves"
            color = "darkkhaki"
            hatch = "--"
        elif "S." in str(row[1]) or "SA" in str(row[1]):  # Combined check for S. and SA
            name = "Deformation layer"
            color = "palegoldenrod"
            hatch = "//"
        else:
            continue  # Skip unknown layer types

        # Append dictionary with extracted values.
        # The "coordinates" key will be None if no coordinate info was found.
        outcrop_directory.append({
            "section": section,
            "name": name,
            "thickness": thickness,  # Float (in meters)
            "vorticity": vorticity,  # Float (or None if missing)
            "color": color,
            "hatch": hatch,
            "coordinates": coordinates
        })
    
    return outcrop_directory

def outplot(layers, outcrop_title, fig_dir):
    """
    Function to plot and save an outcrop given a list of stratigraphic layers.
    """
    # Calculate cumulative thickness
    cumulative_thickness = [0]
    for layer in layers:
        cumulative_thickness.append(cumulative_thickness[-1] + layer["thickness"])

    # Create the figure with a slightly wider aspect ratio
    fig, ax = plt.subplots(figsize=(3, 10))  # Increased width to prevent collapsing

    # Plot each layer
    for i, layer in enumerate(layers):
        ax.add_patch(
            plt.Rectangle(
                (0, cumulative_thickness[i]),  # Lower left corner
                1,  # Width
                layer["thickness"],  # Height
                facecolor=layer["color"],
                edgecolor="black",
                hatch=layer["hatch"]
            )
        )

    # Format the plot
    ax.set_xlim(0, 1)
    ax.set_ylim(0, cumulative_thickness[-1])
    ax.set_xticks([])
    ax.set_ylabel("Elevation (m)", fontsize=12)
    ax.set_title(f"{outcrop_title}", fontsize=14)

    ax.yaxis.set_label_position("left")
    ax.yaxis.tick_left()

    # Create custom legend handles
    handles = []
    added_names = set()
    for layer in layers:
        if layer["name"] not in added_names:
            added_names.add(layer["name"])
            handles.append(Patch(facecolor=layer["color"], edgecolor="black", label=layer["name"], hatch=layer["hatch"]))

    # Adjust legend size to avoid layout issues
    ax.legend(handles=handles, title="Layers", loc='upper left', bbox_to_anchor=(1.2, 1), fontsize=8)

    # Construct and save the figure
    fig_name = f"outplot_{outcrop_title.replace(' ', '_')}.png"
    fig_path = os.path.join(fig_dir, fig_name)

    # Ensure the figure directory exists
    os.makedirs(fig_dir, exist_ok=True)

    # Use set_constrained_layout(True) instead of set_layout_engine("tight")
    fig.set_constrained_layout(True)

    # Save figure
    plt.savefig(fig_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close()

    print(f"Figure saved at: {fig_path}")

def outcrop_to_boxcar(outcrop, scale=1000):
    """
    Converts a vertical outcrop into a boxcar array based on physical layer thickness (in meters).
    
    Parameters:
    - outcrop (list): List of dictionaries, one per layer (from table_to_directory()).
    - scale (int): Number of steps per meter (e.g., 1000 for mm resolution).
    
    Returns:
    - list: Boxcar array of deformation degrees along physical outcrop length.
    """
    boxcar = []

    for layer in outcrop:
        # Convert from cm to m (your data is in cm!)
        thickness_m = layer["thickness"]  # already converted to meters in table_to_directory()

        length_units = int(thickness_m * scale)

        if layer["name"] == "Deformation layer":
            value = layer["vorticity"] if layer["vorticity"] is not None else 1 #if no votricity was recorded then the defult is 1
            boxcar.extend([value] * length_units)
        else:
            boxcar.extend([0] * length_units)

    return boxcar

def plot_outcrop_with_boxcar(outcrop, outcrop_name, fig_dir, scale=1000):
    """
    Plots a side-by-side figure: stratigraphic column + boxcar function.

    Parameters:
    - outcrop: List of layer dictionaries.
    - outcrop_name: String for labeling/saving.
    - fig_dir: Path to save the figure.
    - scale: Number of steps per meter.
    """
    # Create boxcar array
    boxcar = outcrop_to_boxcar(outcrop, scale)

    # Compute elevation array (in meters)
    elevation = np.linspace(0, len(boxcar) / scale, len(boxcar))

    # Plot
    fig, axs = plt.subplots(1, 2, figsize=(3, 8), gridspec_kw={'width_ratios': [1, 2]})
    
    # ---- Plot 1: Stratigraphic column (reuse outplot logic) ----
    cumulative_thickness = [0]
    for layer in outcrop:
        cumulative_thickness.append(cumulative_thickness[-1] + layer["thickness"])
    
    for i, layer in enumerate(outcrop):
        axs[0].add_patch(
            plt.Rectangle(
                (0, cumulative_thickness[i]),
                1,
                layer["thickness"],
                facecolor=layer["color"],
                edgecolor="black",
                hatch=layer["hatch"]
            )
        )
    axs[0].set_xlim(0, 1)
    axs[0].set_ylim(0, cumulative_thickness[-1])
    axs[0].set_xticks([])
    axs[0].set_ylabel("Elevation (m)")

    # ---- Plot 2: Boxcar function ----
    axs[1].plot(boxcar, elevation, color='darkred', linewidth=1)
    axs[1].set_xlabel("Deformation Degree")

    # Determine shared Y-limits (based on elevation in meters)
    total_height = cumulative_thickness[-1]
    axs[0].set_ylim(0, total_height)
    axs[1].set_ylim(0, total_height)

    axs[1].set_yticks([])

    # Save the figure
    os.makedirs(fig_dir, exist_ok=True)
    fig_name = f"outcrop_with_boxcar_{outcrop_name.replace(' ', '_')}.png"
    fig_path = os.path.join(fig_dir, fig_name)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Figure saved at: {fig_path}")

def autocorrelation(x):
    """
    Compute the normalized autocorrelation function for signal x.
    Returns the autocorrelation for non-negative lags.
    """
    x = np.array(x)
    x = x - np.mean(x)
    result = np.correlate(x, x, mode='full')
    # Normalize so that the autocorrelation at lag 0 is 1.
    result = result[result.size // 2:] / result[result.size // 2]
    return result

def normalized_cross_correlation(x, y):
    """
    Compute the maximum normalized cross-correlation across all possible lags.
    """
    x = np.array(x)
    y = np.array(y)
    
    corr = np.correlate(x - np.mean(x), y - np.mean(y), mode='full')
    norm_factor = np.sqrt(np.sum((x - np.mean(x))**2) * np.sum((y - np.mean(y))**2))
    corr_normalized = corr / norm_factor if norm_factor != 0 else np.zeros_like(corr)
    max_corr = np.max(corr_normalized)
    return max_corr  # Returns the max cross-correlation value

def remove_top_gypsum_layer(layers):
    """
    Removes the topmost gypsum layer from an outcrop (if it's gypsum).

    Parameters:
    - layers (list): List of dictionaries representing an outcrop.

    Returns:
    - list: Modified list of layers with top gypsum removed.
    """
    if not layers:
        return layers

    # Check if the topmost layer is gypsum
    top_layer = layers[-1]
    if top_layer["name"].lower() == "gypsum":
        return layers[:-1]
    return layers

def find_largest_gypsum_layer(layers, sedimentation_rate = 0.00053):
    """
    Finds the largest gypsum layer in an outcrop and returns its deposition time.

    Parameters:
    layers (list of dicts): Each dictionary contains {"name": layer_type, "thickness": thickness}.
    sedimentation_rate (float): Sedimentation rate in meters per year.

    Returns:
    float: Deposition time of the largest gypsum layer.
    """

    # Filter gypsum layers
    gypsum_layers = [layer for layer in layers if layer["name"].lower() == "gypsum"]

    if not gypsum_layers:
        raise ValueError("No gypsum layers found in the outcrop.")

    # Find the maximum thickness
    max_thickness = max(layer["thickness"] for layer in gypsum_layers)

    # Find all gypsum layers with the maximum thickness
    largest_gypsum_layers = [layer for layer in gypsum_layers if layer["thickness"] == max_thickness]

    if len(largest_gypsum_layers) > 1:
        print("Error: Multiple gypsum layers have the same maximum thickness.")
        for i, layer in enumerate(largest_gypsum_layers):
            print(f"{i + 1}: {layer}")
        choice = int(input("Choose a layer by entering the corresponding number: ")) - 1

        if choice < 0 or choice >= len(largest_gypsum_layers):
            raise ValueError("Invalid selection. Please restart and choose a valid layer.")

        largest_gypsum_layer = largest_gypsum_layers[choice]
    else:
        largest_gypsum_layer = largest_gypsum_layers[0]

    # Compute deposition time
    deposition_time = largest_gypsum_layer["thickness"] / sedimentation_rate

    # **Clamp deposition_time to avoid floating-point issues**
    total_time = sum(layer["thickness"] / sedimentation_rate for layer in layers)
    deposition_time = min(deposition_time, total_time) 

    return deposition_time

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

#=============================================================================================================================================

#=============================================================PLOTS================================================================================

outcrop16 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\outcrop16 - Sheet1.csv")
outcrop15 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\outcrop15 - Sheet1.csv")
outcrop14 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\copy of outcrop 14 full - Sheet1.csv")
outcrop13 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\copy of outcrop 13 full - Sheet1.csv")
outcrop12 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\copy of outcrop 12 full - Sheet1.csv")
outcrop11 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\copy fo outcrop 11 full - Sheet1.csv")
outcrop10 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\copy of outcrop 10 full - Sheet1.csv")
outcrop9 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\copy of outcrop9 full  - Sheet1.csv")
outcrop8 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\copy of full outcrop 8 - Sheet1.csv")
outcrop7 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\copy of outcrop 7 full - Sheet1.csv")
outcrop6 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\copy of outcrop 6 full - Sheet1.csv")
outcrop5 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\Copy of outcrop 5 full - Sheet1.csv")
outcrop4 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\outcrop 4 - Sheet1.csv")
outcrop3 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\outcrop3 - Sheet1.csv")
outcrop2 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\outcrop2 - Sheet1.csv")
outcrop1 = table_to_directory(r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\outcrop1 - Sheet1.csv")

all_outcrops = [outcrop1,outcrop2,outcrop3,outcrop4,outcrop5,outcrop6,outcrop7,outcrop8,outcrop9,outcrop10,outcrop11,outcrop12,outcrop13,outcrop14,outcrop15,outcrop16]  

#Defining the directory in which all figures will be saved
fig_dir = os.path.join(r"C:\Users\Parthonaax\Desktop\Lisan\vertical box figures")

for outcrop in [outcrop1, outcrop2, outcrop3]:
    for layer in outcrop:
        if layer["name"] == "Deformation layer":
            layer["hatch"] = "//"  # Replace with texture of //

for i, outcrop in enumerate(all_outcrops):
    name = f"Outcrop{i+1}"
    plot_outcrop_with_boxcar(outcrop, name, fig_dir, scale=1000)

# Generate boxcar arrays
boxcar_arrays = []
for i, outcrop in enumerate(all_outcrops):
    arr = outcrop_to_boxcar(outcrop, scale=1000)
    if len(arr) > 0 and np.max(arr) > 0:
        boxcar_arrays.append(arr)
    else:
        print(f"Warning: Outcrop {i+1} is empty or zero.")

# Pad arrays to same length
max_len = max(len(arr) for arr in boxcar_arrays)
standardized_boxcars = [np.pad(arr, (0, max_len - len(arr)), mode='constant') for arr in boxcar_arrays]

# Compute cross-correlation matrix
num_outcrops = len(standardized_boxcars)
cc_matrix = np.zeros((num_outcrops, num_outcrops))
for i in range(num_outcrops):
    for j in range(num_outcrops):
        cc_matrix[i, j] = normalized_cross_correlation(standardized_boxcars[i], standardized_boxcars[j])

# Plot the matrix
fig_name = "cross_correlation_boxcar_matrix_forMaxCCC(best_lag).png"
fig_path = os.path.join(fig_dir, fig_name)

plt.figure(figsize=(8, 6))
contour = plt.contourf(np.arange(num_outcrops), np.arange(num_outcrops), cc_matrix, cmap="viridis", levels=100)
plt.colorbar(contour, label="Cross-Correlation Coefficient")
plt.title("Cross-Correlation of Boxcar Deformation Signals")
plt.xlabel("Outcrop Index")
plt.ylabel("Outcrop Index")
plt.xticks(ticks=np.arange(num_outcrops), labels=[f"O{i+1}" for i in range(num_outcrops)], rotation=45)
plt.yticks(ticks=np.arange(num_outcrops), labels=[f"O{i+1}" for i in range(num_outcrops)])

# Annotate
for i in range(num_outcrops):
    for j in range(num_outcrops):
        if i != j and abs(cc_matrix[i, j]) > 0.01:
            plt.text(j, i, f"{cc_matrix[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white", fontweight="bold")

plt.tight_layout()
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Cross-correlation figure saved at: {fig_path}")

for i, boxcar in enumerate(standardized_boxcars):
    fft_vals = np.fft.fft(boxcar)
    freqs = np.fft.fftfreq(len(boxcar), d=1)
    power = np.abs(fft_vals) ** 2
    autocorr = autocorrelation(boxcar)
    lags = np.arange(len(autocorr))

    fig, axs = plt.subplots(2, 1, figsize=(10, 8))

    # FFT Power Spectrum
    axs[0].plot(freqs[:len(freqs)//2], power[:len(power)//2], color='darkblue')
    axs[0].set_title(f"FFT Power Spectrum - Outcrop {i+1}")
    axs[0].set_xlabel("Frequency")
    axs[0].set_ylabel("Power")
    axs[0].grid(True)

    # Autocorrelation
    axs[1].plot(lags, autocorr, color='darkgreen')
    axs[1].set_title(f"Autocorrelation - Outcrop {i+1}")
    axs[1].set_xlabel("Lag")
    axs[1].set_ylabel("Autocorrelation")
    axs[1].grid(True)

    plt.tight_layout()
    fig_path = os.path.join(fig_dir, f"fft_autocorr_outcrop_{i+1}.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()  # Prevent inline display during batch saving


outcrop_coords = []
for outcrop in all_outcrops:
    # Coordinates are stored in the "coordinates" field of each layer, usually the first one
    coord_str = outcrop[0].get("coordinates", None)
    if coord_str:
        try:
            lat, lon = map(float, coord_str.split(","))
            outcrop_coords.append((lat, lon))
        except ValueError:
            print(f"Invalid coordinate format: {coord_str}")
            outcrop_coords.append(None)
    else:
        outcrop_coords.append(None)

# Ensure we have a full set of coordinates
valid_indices = [i for i, coord in enumerate(outcrop_coords) if coord is not None]
filtered_coords = [outcrop_coords[i] for i in valid_indices]
filtered_cc_matrix = cc_matrix[np.ix_(valid_indices, valid_indices)]

# Save cc_matrix for future use (for consistency with other scripts)
np.save(os.path.join(fig_dir, "cc_matrix_boxcar.npy"), cc_matrix)

# Haversine formula for distance between two lat/lon points
def haversine(lat1, lon1, lat2, lon2):
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2)**2 + math.cos(math.radians(lat1)) *
         math.cos(math.radians(lat2)) * math.sin(dlon / 2)**2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return 6371.0 * c  # Earth radius in km

# Compute distances and corresponding CC values
distances = []
cc_values = []

for i in range(len(filtered_coords)):
    for j in range(i + 1, len(filtered_coords)):
        lat1, lon1 = filtered_coords[i]
        lat2, lon2 = filtered_coords[j]
        dist_km = haversine(lat1, lon1, lat2, lon2)
        cc_val = filtered_cc_matrix[i, j]
        if not np.isnan(cc_val) and cc_val > 0:
            distances.append(dist_km)
            cc_values.append(cc_val)

# Plot cross-correlation vs distance
fig_path = os.path.join(fig_dir, "distance_vs_ccc_boxcar_realcoords.png")
plt.figure(figsize=(8, 5))
plt.scatter(distances, cc_values, color='teal', edgecolor='black', s=60)
plt.title("Boxcar Cross-Correlation vs Distance Between Outcrops", fontsize=12)
plt.xlabel("Distance (km)")
plt.ylabel("Cross-Correlation Coefficient")
plt.grid(True)
plt.tight_layout()
plt.savefig(fig_path, dpi=300)
plt.close()

print(f"Cross-correlation vs distance figure saved at: {fig_path}")

#Time analysis of outcrops
sedimentation_rate_myr = 0.00053

time_boxcar_dict = {}

for i, outcrop in enumerate(all_outcrops):
    outcrop_name = f"Outcrop{i+1}"
    if outcrop_name == 'Outcrop14':
        continue
    try:
        time_boxcar_dict[outcrop_name] = convert_boxcar_to_time_aligned(
            outcrop,
            sedimentation_rate=0.00053
        )
    except ValueError as e:
        print(f"Skipping {outcrop_name}: {e}")

event_summary = {}  # Stores event counts per outcrop

for outcrop_name, data in time_boxcar_dict.items():
    time = data["time"]
    deformation = data["deformation"]

    # Save plot
    plt.figure(figsize=(10, 3))
    plt.plot(time, deformation, color="darkred", lw=1)
    plt.xlabel("Time (yr before upper gypsum)")
    plt.ylabel("Deformation Degree")
    plt.title(f"{outcrop_name}: Time-Aligned Deformation")
    plt.grid(True)
    plt.tight_layout()
    
    # Save to file
    fig_path = os.path.join(fig_dir, f"{outcrop_name}_time_deformation_plot.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()

# ================================ reccurance plots =================================================

window_size = 1000  # years
event_bins_summary = {}  # Dict of {outcrop: [events per 1kyr bin]}

for outcrop_name, data in time_boxcar_dict.items():
    
    if outcrop_name == 'outcrop14':
        continue

    time = data["time"]
    deformation = data["deformation"]

    max_time = np.max(time)
    total_bins = int(max_time // window_size)

    event_counts = []

    for i in range(total_bins):
        start = i * window_size
        end = (i + 1) * window_size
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

# Print result
# Determine maximum number of bins across all outcrops
max_bins = max(len(counts) for counts in event_bins_summary.values())

# Dictionary of lists, one list per bin index
bins_across_outcrops = defaultdict(list)

# Populate the dict
for counts in event_bins_summary.values():
    for i in range(len(counts)):
        bins_across_outcrops[i].append(counts[i])

# Now compute stats per bin
print("\nMean/STD/SE of Deformation Events per 1000-Year Window (across outcrops):\n")
for i in range(max_bins):
    bin_counts = bins_across_outcrops[i]
    if len(bin_counts) < 2:
        continue  # skip bins with not enough data to compute std

    bin_mean = np.mean(bin_counts)
    bin_std = np.std(bin_counts, ddof=1)
    bin_se = bin_std / np.sqrt(len(bin_counts))

    print(f"{i*1000}-{(i+1)*1000} yrs: Mean = {bin_mean:.2f}, STD = {bin_std:.2f}, SE = {bin_se:.2f}, N = {len(bin_counts)}")

#plotting acculumative number of events per time
plt.figure(figsize=(10, 6))
for name, data in event_bins_summary.items():
    cumulative = np.cumsum(data)
    times = np.arange(1, len(cumulative) + 1) * 1000
    plt.plot(times, cumulative, label=name)

plt.xlabel("Time (years)")
plt.ylabel("Cumulative Number of Earthquakes")
plt.title("Cumulative Earthquake Events vs Time in")
plt.legend(fontsize=8, loc="upper left")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "cumulative_events_all_outcrops.png"), dpi=300)
plt.close()

# --- Collect recurrence times ---
# Reuse the recurrence time extraction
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
plt.savefig(os.path.join(fig_dir, "recurrence_time_distribution_with_fits.png"), dpi=300)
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

fig_path = os.path.join(fig_dir, "recurrence_time_by_deformation_level_with_fits.png")
plt.savefig(fig_path, dpi=300)
plt.close()




events = []
dis = []
outcrop_names = list(event_bins_summary.keys())
outcrop_event_counts = list(event_bins_summary.values())

for i in range(len(outcrop_event_counts)):
    for j in range(i + 1, len(outcrop_event_counts)):  # only unique pairs
        events_i_bins = outcrop_event_counts[i]
        events_j_bins = outcrop_event_counts[j]

        # Find minimum number of bins available for fair comparison
        min_bins = min(len(events_i_bins), len(events_j_bins))

        for bin_idx in range(min_bins):
            event_i = events_i_bins[bin_idx]
            event_j = events_j_bins[bin_idx]

            if event_j == 0:
                continue  # avoid division by zero

            ratio = event_i / event_j

            lat1, lon1 = filtered_coords[i]
            lat2, lon2 = filtered_coords[j]
            dist_km = haversine(lat1, lon1, lat2, lon2)

            events.append(ratio)
            dis.append(dist_km)


plt.figure(figsize=(7, 5))
plt.scatter(dis, events, color='darkcyan', edgecolor='black')
plt.xlabel('Distance between Outcrops (km)')
plt.ylabel('Event Ratio per 1kyr Window')
plt.title('Event Ratio vs Distance (per 1000 year bin)')
plt.tight_layout()
plt.show()

# Initialize matrix
num_outcrops = len(outcrop_event_counts)
ratio_matrix = np.full((num_outcrops, num_outcrops), np.nan)  # Start with NaNs

for i in range(num_outcrops):
    for j in range(num_outcrops):
        if i == j:
            continue  # Skip self-comparison

        events_i_bins = outcrop_event_counts[i]
        events_j_bins = outcrop_event_counts[j]

        min_bins = min(len(events_i_bins), len(events_j_bins))

        ratios = []
        for bin_idx in range(min_bins):
            event_i = events_i_bins[bin_idx]
            event_j = events_j_bins[bin_idx]

            if event_j == 0:
                continue  # skip division by zero

            ratio = event_i / event_j
            ratios.append(ratio)

        if len(ratios) > 0:
            mean_ratio = np.mean(ratios)
            ratio_matrix[i, j] = mean_ratio

# Create custom faded colormap (strong at center)
colors = ["#d3d3d3", "#4169e1", "#d3d3d3"]  # lightgray → royalblue → lightgray
custom_cmap = LinearSegmentedColormap.from_list("custom_center_strong", colors)

# Center at 1
vmin = np.nanmin(ratio_matrix)
vmax = np.nanmax(ratio_matrix)
norm = TwoSlopeNorm(vmin=vmin, vcenter=1, vmax=vmax)

plt.figure(figsize=(10, 8))
sns.heatmap(
    ratio_matrix,
    annot=True,
    fmt=".2f",
    cmap=custom_cmap,
    mask=np.isnan(ratio_matrix),
    norm=norm,
    xticklabels=[f"O{i+1}" for i in range(num_outcrops)],
    yticklabels=[f"O{i+1}" for i in range(num_outcrops)]
)

plt.title('Event Ratio Heatmap (1 = Strong, Extremes = Faded)', fontsize=14)
plt.xlabel('Outcrop')
plt.ylabel('Outcrop')
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()


# Compute mean and median number of events per outcrop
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

# Add mean and median lines
plt.axhline(y=overall_mean, color='red', linestyle='--', label=f'Mean = {overall_mean:.2f}')
plt.axhline(y=overall_median, color='purple', linestyle='-.', label=f'Median = {overall_median:.2f}')

plt.xticks(rotation=45, ha='right')
plt.ylabel('Mean Events per 1000 Years')
plt.title('Mean Number of Events per 1000-Year Bin per Outcrop')
plt.legend()
plt.tight_layout()
plt.show()


# Calculate mean events per outcrop
mean_events_per_outcrop = {name: np.mean(events) for name, events in event_bins_summary.items()}

# Calculate pairwise ratios and distances
ratios = []
distances = []

for i in range(len(filtered_coords)):
    for j in range(i + 1, len(filtered_coords)):
        outcrop_i = outcrop_names[i]
        outcrop_j = outcrop_names[j]

        mean_i = mean_events_per_outcrop[outcrop_i]
        mean_j = mean_events_per_outcrop[outcrop_j]

        # Avoid division by zero
        if mean_j == 0:
            continue

        ratio = mean_i / mean_j

        lat1, lon1 = filtered_coords[i]
        lat2, lon2 = filtered_coords[j]
        distance_km = haversine(lat1, lon1, lat2, lon2)

        ratios.append(ratio)
        distances.append(distance_km)

# Plotting
plt.figure(figsize=(8, 6))
plt.scatter(distances, ratios, color='navy', edgecolor='white', s=70, alpha=0.8)
plt.axhline(1, color='red', linestyle='--', label='Ratio = 1 (Equal events)')

plt.xlabel('Distance between Outcrops (km)', fontsize=12)
plt.ylabel('Mean Event Count Ratio (Outcrop i / Outcrop j)', fontsize=12)
plt.title('Mean Event Count Ratio vs. Distance Between Outcrops', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()


reference_index = 3  # Outcrop 4 (index starts from 0)
reference_name = outcrop_names[reference_index]
reference_mean = mean_events_per_outcrop[reference_name]
reference_coords = filtered_coords[reference_index]

ratios = []
distances = []
labels = []

for i, (name, mean_val) in enumerate(mean_events_per_outcrop.items()):
    if name == reference_name:
        continue  # Skip self-comparison

    if mean_val == 0:
        continue  # Avoid division by zero

    ratio = reference_mean / mean_val
    lat1, lon1 = reference_coords
    lat2, lon2 = filtered_coords[i]
    distance_km = haversine(lat1, lon1, lat2, lon2)

    ratios.append(ratio)
    distances.append(distance_km)
    labels.append(name)

# Plotting
plt.figure(figsize=(8, 6))
plt.scatter(distances, ratios, color='teal', edgecolor='black', s=80)

# Annotate outcrop names
for d, r, label in zip(distances, ratios, labels):
    plt.text(d, r, label, fontsize=8, ha='center', va='bottom')

plt.axhline(1, color='red', linestyle='--', label='Equal event rate (Ref/Other = 1)')
plt.xlabel('Distance from Outcrop 4 (km)', fontsize=12)
plt.ylabel('Mean Event Ratio (Outcrop 4 / Other)', fontsize=12)
plt.title('Event Ratio Relative to Outcrop 4 vs. Distance', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()


# ─── Set up directories ─────────────────────────────────────────────────────
fig_dir_2 = r"C:\Users\Parthonaax\Desktop\Lisan\vertical presantage of deformation"
vertical_fig_dir = os.path.join(fig_dir_2, "vertical_relative_deformation_plots")
os.makedirs(vertical_fig_dir, exist_ok=True)

# ─── Helper: compute relative frequency of each deformation degree (0–4) ──────
def relative_dd_distribution(arr):
    """
    Given a 1D array of deformation‐degree values (integers 0–4),
    returns a dict {dd: proportion} for dd=0..4.
    """
    total = len(arr)
    counts = Counter(arr)
    # Ensure we return a proportion for all dd = 0..4 (even if zero)
    return {dd: counts.get(dd, 0) / total for dd in range(5)}

# ─── 1) Per‐outcrop: bar plot of relative DD distribution ────────────────────
for i, outcrop in enumerate(all_outcrops):
    boxcar = outcrop_to_boxcar(outcrop, scale=1000)
    if len(boxcar) == 0:
        print(f"Warning: Outcrop {i+1} boxcar is empty; skipping.")
        continue

    rel_parts = relative_dd_distribution(boxcar)
    values = [rel_parts.get(dd, 0) for dd in range(5)]

    plt.figure(figsize=(6, 4))
    plt.bar(
        ['0', '1', '2', '3', '4'],
        values,
        color='slategray',
        edgecolor='black'
    )
    plt.ylim(0, 1)
    plt.ylabel("Relative Proportion")
    plt.xlabel("Deformation Degree")
    plt.title(f"Outcrop {i+1}: Deformation Degree Distribution")
    plt.tight_layout()

    fig_path = os.path.join(vertical_fig_dir, f"outcrop_{i+1}_relative_dd.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved: {fig_path}")

# ─── 2) Combine all outcrops into a single scatter‐style DataFrame ───────────
all_dd_data = []
for i, outcrop in enumerate(all_outcrops):
    boxcar = outcrop_to_boxcar(outcrop, scale=1000)
    total = len(boxcar)
    if total == 0:
        continue

    counts = Counter(boxcar)
    for dd in range(5):
        proportion = counts.get(dd, 0) / total
        all_dd_data.append({
            "Outcrop": f"Outcrop {i+1}",
            "DD": dd,
            "Value": proportion
        })

df_vert = pd.DataFrame(all_dd_data)

# Map numeric DD → descriptive label (if desired on x‐axis)
vorticity_labels = {
    0: "No deformation",
    1: "Linear waves",
    2: "Asymmetric billows",
    3: "Coherent vortices",
    4: "Breccia"
}

plt.figure(figsize=(6, 5))
sns.stripplot(
    data=df_vert,
    x="DD",
    y="Value",
    jitter=True,
    size=5,
    alpha=0.7
)
plt.xticks(
    ticks=list(vorticity_labels.keys()),
    labels=list(vorticity_labels.values()),
    rotation=15
)
plt.ylabel("Relative Proportion")
plt.xlabel("Deformation Degree")
plt.title("Deformation Degree Distribution Across All Outcrops")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()

final_path = os.path.join(fig_dir_2, "vertical_all_outcrops_relative_dd_scatter.png")
plt.savefig(final_path, dpi=300)
plt.close()
print(f"Saved combined scatter: {final_path}")
