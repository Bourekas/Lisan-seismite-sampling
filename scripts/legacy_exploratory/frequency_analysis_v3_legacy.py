import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.signal import spectrogram
from scipy.signal import butter, filtfilt
from scipy.signal import correlate
from scipy.signal import convolve
from decimal import Decimal, ROUND_HALF_UP
from scipy.optimize import curve_fit
import pandas as pd
import math
import os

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

def outcrop2boxfunc(layers, sed_rate=0.01):
    """
    Function to generate a time series plot of deformation layer thickness.

    Parameters:
    layers (list): List of dictionaries containing layer details:
        - name: Name of the layer.
        - thickness: Thickness of the layer.
        - color: Color of the layer.
        - hatch: Hatch pattern for the layer.
    sed_rate (float): Sedimentation rate (default = 0.01 m/unit time).
    """
    # Initialize cumulative time and amplitudes
    cumulative_time = [0]  # Start cumulative time at 0
    amplitudes = []         # Amplitudes for layers

    # Loop through layers in REVERSE to simulate geological time progression
    for layer in reversed(layers):
        thickness = layer["thickness"]
        time_duration = thickness / sed_rate  # Time for this layer

        # Subtract time for backwards progression
        t_start = cumulative_time[-1]
        t_end = t_start - time_duration
        cumulative_time.append(t_end)

        # Assign amplitude based on layer type
        if layer["name"] == "Deformation layer":
            amplitudes.append(thickness)  # Deformation layers have thickness as amplitude
        else:
            amplitudes.append(0)  # Non-deformation layers have zero amplitude

    # Reverse cumulative_time and amplitudes to align with forward plotting order
    cumulative_time.reverse()
    amplitudes.reverse()

    # Adjust cumulative_time to be positive
    time_shift = abs(min(cumulative_time))  # Shift by the smallest (most negative) time value
    positive_cumulative_time = [t + time_shift for t in cumulative_time]

    # Plot the time series
    plt.figure(figsize=(8, 6))
    plt.step(positive_cumulative_time[:-1], amplitudes, where='post', color='darkred', label='Deformation Events')
    plt.title("Time Series of Deformation Layers (Thickness)")
    plt.xlabel("Time (years before upper gypsum sedimentation)")
    plt.ylabel("Amplitude (Layer Thickness)")
    plt.grid()
    plt.legend()
    plt.gca().invert_xaxis()  # Reverse the x-axis direction
    plt.tight_layout()
    plt.show()

def outcrop2delta(layers, sed_rate=0.01):
    """
    Function to generate a delta function representation of deformation layer thickness.

    Parameters:
    layers (list): List of dictionaries containing layer details:
        - name: Name of the layer.
        - thickness: Thickness of the layer.
    sed_rate (float): Sedimentation rate (default = 0.01 m/unit time).
    """
    # Initialize cumulative time and delta function times
    cumulative_time = [0]  # Start cumulative time at 0
    delta_times = []        # Times for delta functions
    amplitudes = []         # Amplitudes for deformation layers only

    # Loop through layers FORWARD (normal time progression)
    for layer in layers:  # No reversing here
        thickness = layer["thickness"]
        time_duration = thickness / sed_rate  # Time duration for this layer

        # Calculate end time (layer stopped depositing)
        t_start = cumulative_time[-1]
        t_end = t_start + time_duration  # Final time when deposition stops

        # Only record deformation layers
        if layer["name"] == "Deformation layer":
            delta_times.append(t_end)  # Use the end time of the layer
            amplitudes.append(thickness)  # Thickness as amplitude

        cumulative_time.append(t_end)  # Update cumulative time

    # Reverse time so it represents "time before the upper gypsum layer"
    total_duration = cumulative_time[-1]  # Total accumulated time
    reversed_delta_times = [total_duration - t for t in delta_times]

    # Plot delta functions
    plt.figure(figsize=(8, 6))
    plt.stem(reversed_delta_times, amplitudes, linefmt='darkred', markerfmt='o', basefmt=" ", label='Deformation events in time')
    plt.title("Delta Function Representation of Deformation Layers (Reversed Time)")
    plt.xlabel("Time (years before upper gypsum sedimentation)")
    plt.ylabel("Amplitude (Layer Thickness)")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()

def find_largest_gypsum_layer(layers, sedimentation_rate):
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

def fulldelta(layers, sed_rate, resolution=100):
    """
    Generate a delta function array for deformation layers, correctly aligned in time.

    Parameters:
    layers (list): List of stratigraphic layers.
    sed_rate (float): Sedimentation rate.
    resolution (int): Number of time steps per unit time.

    Returns:
    numpy.array: Corrected delta function array.
    """
    gypsum_time = find_largest_gypsum_layer(layers, sed_rate)
    total_time = sum(layer["thickness"] / sed_rate for layer in layers)

    #**Clamp `gypsum_index` to avoid errors**
    gypsum_index = min(int(gypsum_time * resolution), int(total_time * resolution) - 1)

    #**Ensure delta_array is slightly larger to preserve last event**
    delta_array = np.zeros(int(total_time * resolution) + 1)

    cumulative_time = 0
    for layer in layers:
        thickness = layer["thickness"]
        layer_time = thickness / sed_rate
        #**Shift deformation event slightly to prevent collision with gypsum start**
        t_end = cumulative_time + layer_time + 1e-8  

        index = min(int(t_end * resolution), len(delta_array) - 1)
        if layer["name"] == "Deformation layer":
            delta_array[index] = thickness  

        cumulative_time = t_end

    #**Shift while ensuring last event remains**
    new_delta_array = np.zeros_like(delta_array)
    for i in range(len(delta_array) - gypsum_index):
        new_delta_array[i + gypsum_index] = delta_array[i]

    #**Preserve the last value if lost during shifting**
    if delta_array[-1] != 0:  
        new_delta_array[-1] = delta_array[-1]  

    return np.flip(new_delta_array)  

def deltavort(layers, sed_rate, resolution=100):
    """
    Generate a delta function array for vorticity of deformation layers, correctly aligned in time.

    Parameters:
    layers (list): List of stratigraphic layers.
    sed_rate (float): Sedimentation rate.
    resolution (int): Number of time steps per unit time.

    Returns:
    numpy.array: Corrected vorticity delta function.
    """
    gypsum_time = find_largest_gypsum_layer(layers, sed_rate)
    total_time = sum(layer['thickness'] / sed_rate for layer in layers)

    #**Clamp `gypsum_index` to avoid errors**
    gypsum_index = min(int(gypsum_time * resolution), int(total_time * resolution) - 1)

    #**Ensure delta_array is slightly larger to preserve last event**
    delta_array = np.zeros(int(total_time * resolution) + 1)

    cumulative_time = 0
    for layer in layers:
        thickness = layer['thickness']
        vorticity = layer.get('vorticity', 0)  
        layer_time = thickness / sed_rate
        #**Shift deformation event slightly to prevent collision with gypsum start**
        t_end = cumulative_time + layer_time + 1e-8  

        index = min(int(t_end * resolution), len(delta_array) - 1)
        if layer['name'] == "Deformation layer":
            delta_array[index] = vorticity  

        cumulative_time = t_end

    #**Shift while ensuring last event remains**
    new_delta_array = np.zeros_like(delta_array)
    for i in range(len(delta_array) - gypsum_index):
        new_delta_array[i + gypsum_index] = delta_array[i]

    #**Preserve the last value if lost during shifting**
    if delta_array[-1] != 0:  
        new_delta_array[-1] = delta_array[-1]  

    return np.flip(new_delta_array)  

def power_spec_plot(delta, sample_step, fig_dir, outcrop_name):
    """
    Plot the power spectrum of a time series signal (delta array)
    and save it with a properly formatted filename.
    """
    # Ensure the directory exists
    os.makedirs(fig_dir, exist_ok=True)

    # **Sanitize filename (replace spaces, special characters)**
    safe_outcrop_name = outcrop_name.replace(" ", "_")

    # Construct the filename safely
    fig_name = f"power_spec_plot_{safe_outcrop_name}.png"
    fig_path = os.path.join(fig_dir, fig_name)

    # Calculate the sampling frequency and Nyquist frequency
    sampling_freq = 1 / sample_step
    nyquist_freq = sampling_freq / 2

    # Perform the Fourier transform
    ft = np.fft.fft(delta)

    # Compute the power spectrum (magnitude of the Fourier transform)
    power_spectrum = np.abs(ft) ** 2

    # Compute the frequency axis
    freqs = np.fft.fftfreq(len(delta), sample_step)

    # Only consider positive frequencies
    positive_freqs = freqs[:len(freqs) // 2]
    positive_power = power_spectrum[:len(power_spectrum) // 2]

    # Find the dominant frequency
    dominant_freq = positive_freqs[np.argmax(positive_power)]

    # Check Nyquist criterion
    if sampling_freq < 2 * dominant_freq:
        print(f"Error: Sampling frequency ({sampling_freq:.2f} Hz) is not sufficient to avoid aliasing. "
              f"Dominant frequency is {dominant_freq:.5f} Hz. "
              f"Required sampling frequency is at least {2 * dominant_freq:.2f} Hz.")
    else:
        print(f"Sampling frequency ({sampling_freq:.2f} Hz) satisfies the Nyquist criterion. "
              f"Dominant frequency is {dominant_freq:.5f} Hz.")

    # Plot the power spectrum
    plt.figure(figsize=(12, 6))
    plt.plot(positive_freqs, positive_power, color='blue')
    plt.title("Power Spectrum of Time Series Signal")
    plt.axvline(x=dominant_freq, color='red', linestyle='--', label=f"Dominant Frequency: {dominant_freq:.8f}")
    plt.xlabel("Frequency (Hz or equivalent units)")
    plt.ylabel("Power")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    # **Save figure with sanitized name**
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figure saved at: {fig_path}")

def plot_fulldelta(outcrop, outcrop_name, fig_dir, sed_rate=0.01, resolution=100):
    """
    Plots the delta function representation of deformation layers using fulldelta, 
    adjusted to the bottom of the upper gypsum layer.

    Parameters:
    outcrop (list): List of stratigraphic layers.
    outcrop_name (str): Name of the outcrop.
    fig_dir (str): Path to save the figure.
    sed_rate (float): Sedimentation rate.
    resolution (int): Number of time steps per unit time.
    """
    os.makedirs(fig_dir, exist_ok=True)

    delta_array = fulldelta(outcrop, sed_rate, resolution)

    # Compute new time array relative to the gypsum bottom
    total_time = sum(layer["thickness"] / sed_rate for layer in outcrop) #- find_largest_gypsum_layer(outcrop, sed_rate)
    time_array = np.linspace(0, total_time, len(delta_array))

    fig_name = f"plot_fulldelta_{outcrop_name.replace(' ', '_')}.png"
    fig_path = os.path.join(fig_dir, fig_name)

    plt.figure(figsize=(10, 6))
    plt.plot(time_array, delta_array, color='darkred', label="Deformation Events", linewidth=1.5)
    plt.title(f"Delta Function Representation in {outcrop_name}", fontsize=14)
    plt.xlabel("Time (years before bottom of upper gypsum)", fontsize=12)
    plt.ylabel("Amplitude (Thickness [m])", fontsize=12)
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figure saved at: {fig_path}")

def plot_deltavort(outcrop, outcrop_name, fig_dir, sed_rate=0.01, resolution=100):
    """
    Plots and saves the delta function representation of deformation layers using deltavort,
    now referenced to the bottom of the upper gypsum layer.
    """
    os.makedirs(fig_dir, exist_ok=True)

    # Generate delta function array
    delta_array = deltavort(outcrop, sed_rate, resolution)

    # Compute total time based on sedimentation rate
    total_time = sum(layer['thickness'] / sed_rate for layer in outcrop) #- find_largest_gypsum_layer(outcrop, sed_rate)
    time_array = np.linspace(0, total_time, len(delta_array))

    # Construct the filename
    safe_outcrop_name = outcrop_name.replace(" ", "_")
    fig_name = f"plot_deltavort_{safe_outcrop_name}.png"
    fig_path = os.path.join(fig_dir, fig_name)

    # Plot the deformation delta function
    plt.figure(figsize=(10, 6))
    plt.plot(time_array, delta_array, color='darkred', label="Deformation Events", linewidth=1.5)
    plt.title(f"Delta function representation of deformation events in {outcrop_name}", fontsize=14)
    plt.xlabel("Time (years before bottom of upper gypsum)", fontsize=12)
    plt.ylabel("Deformation degree (1-4)", fontsize=12)
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figure saved at: {fig_path}")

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
fig_dir = os.path.join(r"C:\Users\Parthonaax\Desktop\Lisan\figures of frq analysis")

for outcrop in [outcrop1, outcrop2, outcrop3]:
    for layer in outcrop:
        if layer["name"] == "Deformation layer":
            layer["hatch"] = "//"  # Replace with texture of //

#PLOTTING FIGURES OF OVERALL DATA

# Computing the cross correlation between outcrops
fig_name = "cross_correlation_all_outcrops.png"
fig_path = os.path.join(fig_dir, fig_name)
num_outcrops = len(all_outcrops)

# Compute all delta arrays and find the maximum length
delta_arrays = [fulldelta(outcrop, 0.00053, 10) for outcrop in all_outcrops]
max_length = max(len(arr) for arr in delta_arrays)

# Standardize array lengths by padding with zeros
standardized_arrays = [np.pad(arr, (0, max_length - len(arr)), mode='constant') for arr in delta_arrays]
cc_matrix = np.zeros((num_outcrops, num_outcrops))

for i in range(num_outcrops):
    for j in range(num_outcrops):
        cc_matrix[i, j] = np.corrcoef(standardized_arrays[i], standardized_arrays[j])[0, 1]  

# Plot the cross-correlation matrix
plt.figure(figsize=(8, 6))
contour = plt.contourf(np.arange(num_outcrops), np.arange(num_outcrops), cc_matrix, cmap="viridis", levels=100)
plt.colorbar(contour, label="Cross-Correlation Coefficient")

# Add contour lines for better visibility
#plt.contour(np.arange(num_outcrops), np.arange(num_outcrops), cc_matrix, colors="black", linewidths=0.5)

plt.xlabel("Outcrop Index")
plt.ylabel("Outcrop Index")
plt.title("Cross-Correlation Between Outcrops")

# Improve tick labels
plt.xticks(ticks=np.arange(num_outcrops), labels=[f"O{i+1}" for i in range(num_outcrops)], rotation=45)
plt.yticks(ticks=np.arange(num_outcrops), labels=[f"O{i+1}" for i in range(num_outcrops)])

# Annotate high correlation values (excluding diagonal)
for i in range(num_outcrops):
    for j in range(num_outcrops):
        if i != j and cc_matrix[i, j] > 0.01:  # Only annotate high correlations (adjust threshold if needed)
            plt.text(j, i, f"{cc_matrix[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white", fontweight="bold")

# Save and close
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Figure saved at: {fig_path}")


#Plotting cc as a function of distance between outcrops 
outcrop_coords = [outcrop[0]['coordinates'] for outcrop in all_outcrops]

distances = []
cc_values = []

n = len(all_outcrops)
for i in range(n):
    for j in range(i + 1, n):
        # Parse coordinates
        lat1, lon1 = map(float, outcrop_coords[i].split(','))
        lat2, lon2 = map(float, outcrop_coords[j].split(','))

        # Compute Haversine distance
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = (math.sin(dlat / 2)**2 
             + math.cos(math.radians(lat1)) 
             * math.cos(math.radians(lat2)) 
             * math.sin(dlon / 2)**2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        distance_km = (6371.0 * c)

        if cc_matrix[i,j] > 0: 
            distances.append(distance_km)
            cc_values.append(cc_matrix[i,j])

# Plot cross-correlation coefficient vs. distance
fig_name = "distance_Vs_ccc_thickness.png"
fig_path = os.path.join(fig_dir, fig_name)
plt.scatter(distances, cc_values, color='blue', s=50)
plt.xlabel("Distance between outcrops (km)")
plt.ylabel("Cross-correlation coefficient of thickness deltas")
plt.title("Cross-correlation vs. Distance Between Outcrops")
plt.grid(True)
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Figure saved at: {fig_path}")

# Compute the cross correlation between vorticity in outcrops
fig_name = "cross_correlation_all_outcrops_vorticity.png"
fig_path = os.path.join(fig_dir, fig_name)
num_outcrops = len(all_outcrops)

# Compute all delta arrays
delta_arrays = [deltavort(outcrop, 0.00053, 10) for outcrop in all_outcrops]

# Debugging: Print Outcrop 5 Stats
for i, outcrop in enumerate(all_outcrops):
    print(f"Outcrop {i+1}: Min={np.min(delta_arrays[i])}, Max={np.max(delta_arrays[i])}, Sum={np.sum(delta_arrays[i])}, Length={len(delta_arrays[i])}")

# Fix 1: Replace zero arrays with small noise
for i in range(num_outcrops):
    if np.all(delta_arrays[i] == 0):
        delta_arrays[i] += np.random.uniform(1e-6, 1e-5, size=len(delta_arrays[i]))  # Add small noise

# Fix 2: Ensure Proper Padding
max_length = max(len(arr) for arr in delta_arrays)
standardized_arrays = [
    np.pad(arr, (0, max_length - len(arr)), mode='constant', constant_values=1e-6) for arr in delta_arrays
]

# Compute correlation matrix
cc_matrix = np.zeros((num_outcrops, num_outcrops))
for i in range(num_outcrops):
    for j in range(num_outcrops):
        corr_value = np.corrcoef(standardized_arrays[i], standardized_arrays[j])[0, 1]
        cc_matrix[i, j] = 0.0 if np.isnan(corr_value) else corr_value  #Fix 3: Remove NaNs

# Plot the cross-correlation matrix
plt.figure(figsize=(8, 6))
contour = plt.contourf(np.arange(num_outcrops), np.arange(num_outcrops), cc_matrix, cmap="viridis", levels=100)
plt.colorbar(contour, label="Cross-Correlation Coefficient")

# Improve axis labels
plt.xlabel("Outcrop Index")
plt.ylabel("Outcrop Index")
plt.title("Cross-Correlation Between Outcrops (correlating deformation intensity)")

# Improve tick labels
plt.xticks(ticks=np.arange(num_outcrops), labels=[f"O{i+1}" for i in range(num_outcrops)], rotation=45)
plt.yticks(ticks=np.arange(num_outcrops), labels=[f"O{i+1}" for i in range(num_outcrops)])

# Annotate high correlation values (excluding diagonal)
for i in range(num_outcrops):
    for j in range(num_outcrops):
        if i != j and abs(cc_matrix[i, j]) > 0.01:  # Exclude diagonal and filter low values
            text_color = "white" if cc_matrix[i, j] > 0.01 else "black"
            plt.text(j, i, f"{cc_matrix[i, j]:.2f}", ha="center", va="center", fontsize=8, color=text_color, fontweight="bold")

# Save and close
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Figure saved at: {fig_path}")


distances = []
cc_values = []
n = len(all_outcrops)
for i in range(n):
    for j in range(i + 1, n):
        # Parse coordinates
        lat1, lon1 = map(float, outcrop_coords[i].split(','))
        lat2, lon2 = map(float, outcrop_coords[j].split(','))

        # Compute Haversine distance
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = (math.sin(dlat / 2)**2 
             + math.cos(math.radians(lat1)) 
             * math.cos(math.radians(lat2)) 
             * math.sin(dlon / 2)**2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        distance_km = (6371.0 * c)

        if cc_matrix[i,j] > 0: 
            distances.append(distance_km)
            cc_values.append(cc_matrix[i,j])
# Plot cross-correlation coefficient vs. distance
fig_name = "distance_Vs_ccc.png"
fig_path = os.path.join(fig_dir, fig_name)
plt.scatter(distances, cc_values, color='blue', s=50)
plt.xlabel("Distance between outcrops (km)")
plt.ylabel("Cross-correlation coefficient of deformation deltas")
plt.title("Cross-correlation vs. Distance Between Outcrops")
plt.grid(True)
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Figure saved at: {fig_path}")


# Plotting deformation level Vs thickness
# Define vorticity categories
vorticity_labels = {
    1: "Linear waves",
    2: "Asymmetric billows",
    3: "Coherent vortices",
    4: "Breccia"
}
vorticity_values = []
thickness_values = []
category_labels = []
# Extract vorticity and thickness data from all outcrops
for outcrop in all_outcrops:
    for layer in outcrop:
        if layer["name"] == "Deformation layer" and layer["vorticity"] is not None:
            vorticity_values.append(layer["vorticity"])
            thickness_values.append(layer["thickness"])
            category_labels.append(vorticity_labels.get(layer["vorticity"], "Unknown"))
# Convert vorticity categories into numerical values for plotting
category_mapping = {label: i + 1 for i, label in enumerate(vorticity_labels.values())}
x_positions = [category_mapping[label] for label in category_labels]
fig_name = "vorticity_vs_thickness2.png"
fig_path = os.path.join(fig_dir, fig_name)

x_positions_jittered = [x + np.random.uniform(-0.15, 0.15) for x in x_positions]

plt.figure(figsize=(6, 5))
plt.scatter(x_positions_jittered, thickness_values, color='blue', alpha=0.7,
            edgecolors='black', label=f"n = {len(thickness_values)}")
plt.xticks(ticks=range(1, len(vorticity_labels) + 1), labels=vorticity_labels.values(), rotation=15)
plt.ylabel("Thickness [m]")
plt.title("Relationship between Thickness and Deformation level of Seismites")
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Figure saved at: {fig_path}")

# Plotting "all outcrops" plots
sed_rate = 0.00053
resolution = 10

# Ensure the directory exists
os.makedirs(fig_dir, exist_ok=True)

# ---- Thickness Delta Function ----
combined_delta = None

# Loop through all outcrops, skipping Outcrop 14
for outcrop in all_outcrops:
    if any(layer.get('outcrop number', 0) == 14 for layer in outcrop):
        continue  # Skip Outcrop 14

    delta = fulldelta(outcrop, sed_rate, resolution)

    if combined_delta is None:
        combined_delta = delta
    else:
        if len(delta) > len(combined_delta):
            combined_delta = np.pad(combined_delta, (0, len(delta) - len(combined_delta)), mode='constant')
        elif len(delta) < len(combined_delta):
            delta = np.pad(delta, (0, len(combined_delta) - len(delta)), mode='constant')

        combined_delta = np.maximum(combined_delta, delta)

# Process Outcrop 14 separately
fliped_14 = fulldelta(outcrop14, sed_rate, resolution) #Usage of this function will now "delete" the upper gypsum layer in time
final_combined = np.concatenate((fliped_14, combined_delta))

# Compute time array
total_time_positive = len(combined_delta) / resolution
total_time_negative = len(fliped_14) / resolution
time_array = np.linspace(-total_time_negative, total_time_positive, len(final_combined))

# Save Thickness Delta Function Plot
fig_name = "thickness_delta_all_outcrops.png"
fig_path = os.path.join(fig_dir, fig_name)
plt.figure(figsize=(10, 6))
plt.plot(time_array, final_combined, color='red', label="All Outcrops Combined")
plt.axvline(0, color='black', linestyle='dashed', linewidth=2, label='Upper Gypsum Sedimentation')
plt.xlabel("Time (years before upper gypsum sedimentation)")
plt.ylabel("Layer Thickness [m]")
plt.title("Final Combined Delta Function")
plt.legend()
plt.grid()
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Figure saved at: {fig_path}")

power_spec_plot(final_combined, 10, fig_dir, 'All outcrops thickness spectrum')

# ---- Vorticity Delta Function ----
combined_vorticity = None

# Loop through all outcrops, skipping Outcrop 14
for outcrop in all_outcrops:
    if any(layer.get('outcrop number', 0) == 14 for layer in outcrop):
        continue  # Skip Outcrop 14

    vorticity_delta = deltavort(outcrop, sed_rate, resolution)#Usage of this function will now "delete" the upper gypsum layer in time

    if combined_vorticity is None:
        combined_vorticity = vorticity_delta
    else:
        if len(vorticity_delta) > len(combined_vorticity):
            combined_vorticity = np.pad(combined_vorticity, (0, len(vorticity_delta) - len(combined_vorticity)), mode='constant')
        elif len(vorticity_delta) < len(combined_vorticity):
            vorticity_delta = np.pad(vorticity_delta, (0, len(combined_vorticity) - len(vorticity_delta)), mode='constant')

        combined_vorticity = np.maximum(combined_vorticity, vorticity_delta)

# Process Outcrop 14 separately for vorticity
fliped_14_vorticity = deltavort(outcrop14, sed_rate, resolution)
final_combined_vorticity = np.concatenate((fliped_14_vorticity, combined_vorticity))

# Compute time array
time_array_vorticity = np.linspace(-total_time_negative, total_time_positive, len(final_combined_vorticity))

# Save Vorticity Delta Function Plot
fig_name = "deformationlevel_delta_all_outcrops.png"
fig_path = os.path.join(fig_dir, fig_name)
plt.figure(figsize=(10, 6))
plt.plot(time_array_vorticity, final_combined_vorticity, color='blue', label="All Outcrops Vorticity Combined")
plt.axvline(0, color='black', linestyle='dashed', linewidth=2, label=('Upper Gypsum Sedimentation'))
plt.xlabel("Time (years before upper gypsum sedimentation)")
plt.ylabel("Deformation Degree (1-4)")
plt.title("Final Combined Vorticity Function")
plt.legend()
plt.grid()
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Figure saved at: {fig_path}")

power_spec_plot(final_combined_vorticity, 10, fig_dir, 'All outcrops deformation level spectrum')


def calculate_recurrence_times(delta_array, time_array, amplitudes):
    recurrence_data = []  # Store (time difference, amplitude) tuples

    for amp in amplitudes:
        indices = np.where(delta_array == amp)[0]  # Get indices where amplitude occurs
        for i in range(len(indices) - 1):
            t_k = abs(time_array[indices[i + 1]] - time_array[indices[i]])  # Recurrence time
            recurrence_data.append((t_k, amp))  # Store recurrence time and amplitude
    
    return recurrence_data

# Amplitudes to consider
amplitudes = [1, 2, 3, 4]

def plot_recurrence_times(all_outcrops, sed_rate=0.00053, resolution=10, fig_dir=None):
    """
    Plots recurrence times of vorticity levels for all outcrops.

    Parameters:
    - all_outcrops (list): List of outcrops to analyze.
    - sed_rate (float): Sedimentation rate.
    - resolution (int): Time resolution for the delta function.
    - fig_dir (str): Directory where the figure will be saved.
    """

    reaccurance_data = []
    
    for outcrop in all_outcrops:
        delta_vort_array = deltavort(outcrop, sed_rate, resolution)
        time_array = np.linspace(0, sum(layer['thickness'] / sed_rate for layer in outcrop), len(delta_vort_array))
        reaccurance = calculate_recurrence_times(delta_vort_array, time_array, amplitudes)
        reaccurance_data.extend(reaccurance)
    
    if reaccurance_data:
        recurrence_times, recurrence_amplitudes = zip(*reaccurance_data)

        # Ensure the directory exists
        if fig_dir is not None:
            os.makedirs(fig_dir, exist_ok=True)

        # Construct the file path safely
        fig_name = "recurrence_times_vs_deformation_degree.png"
        fig_path = os.path.join(fig_dir, fig_name) if fig_dir else fig_name

        # Create the plot
        plt.figure(figsize=(10, 6))
        plt.scatter(recurrence_amplitudes, recurrence_times, alpha=0.7, label=f"n = {len(recurrence_amplitudes)}")
        plt.ylabel("Recurrence Time (years)")
        plt.xlabel("Deformation degree (1-4)")
        plt.title("Recurrence Times vs Deformation degree")
        plt.grid(True)
        plt.legend()

        # Save the figure if a directory is provided
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Figure saved at: {fig_path}")

plot_recurrence_times(all_outcrops, sed_rate=0.00053, resolution=10, fig_dir=fig_dir)

# Outcrop 14 analysis
# Problematic when trying to relate to the reference layer!
outplot(outcrop14, 'Outcrop14', fig_dir)
delta_array14 = fulldelta(outcrop14, sed_rate=0.00053, resolution=10)
delta_vort14 = deltavort(outcrop14, sed_rate=0.00053, resolution=10)

# Compute total time based on sedimentation rate
sed_rate = 0.00053
total_time = sum(layer['thickness'] / sed_rate for layer in outcrop14)  

# Compute gypsum time properly
gypsum_time = find_largest_gypsum_layer(outcrop14, sed_rate)
gypsum_index = min(int(gypsum_time * resolution), len(delta_array14) - 1)

# **Ensure Outcrop 14 Shifts in the Correct Direction**
new_delta_array14 = np.zeros_like(delta_array14)
for i in range(len(delta_array14) - gypsum_index):
    new_delta_array14[i + gypsum_index] = delta_array14[i]  # Reverse shift

# Now flip the adjusted signal (flip *after* shifting)
new_delta_array14 = np.flip(new_delta_array14)
delta_vort14 = np.flip(delta_vort14)

# Create a time array matching the shifted delta array
time_array = np.linspace(0, total_time, len(new_delta_array14))

# Plot delta function representation
fig_name = "delta_function_outcrop14.png"
fig_path = os.path.join(fig_dir, fig_name)
plt.figure(figsize=(10, 6))
plt.plot(time_array, new_delta_array14, color='darkred', label="Deformation Events", linewidth=1.5)
plt.title(f"Delta function representation of deformation events in outcrop14", fontsize=14)
plt.xlabel("Time (years after upper gypsum sedimentation)", fontsize=12)
plt.ylabel("Amplitude (Thickness [m])", fontsize=12)
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Figure saved at: {fig_path}")

fig_name = "delta_vorticity_outcrop14.png"
fig_path = os.path.join(fig_dir, fig_name)
plt.figure(figsize=(10, 6))
plt.plot(time_array, delta_vort14, color='darkred', label="Deformation Events", linewidth=1.5)
plt.title(f"Delta function representation of deformation events in outcrop14", fontsize=14)
plt.xlabel("Time (years after upper gypsum sedimentation)", fontsize=12)
plt.ylabel("Deformation degree (1-4)", fontsize=12)
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Figure saved at: {fig_path}")

sample_step = 10#Sampling step (inverse of sampling frequency)
power_spec_plot(delta_array14, sample_step, fig_dir, 'outcrop 14')

fig_dir = r"C:\Users\Parthonaax\Desktop\Lisan\figures of frq analysis"

def plot_vorticity_distribution(all_outcrops, fig_dir, fit_function="polynomial"):
    """
    1. Aggregates the total number of occurrences of each vorticity category (1-4) 
       from all outcrops.
    2. Plots a bar chart of log10(N) vs. vorticity.
    3. Fits a user-selected function (polynomial or exponential) to the *raw* N data
       and overlays the resulting curve in log10 space.
    4. Sets custom x-axis tick labels based on the vorticity mapping.

    Parameters:
    - all_outcrops (list): List of outcrops, each outcrop is a list of layer dicts.
    - fig_dir (str): Directory to save the figure.
    - fit_function (str): "polynomial" or "exponential". Defaults to "polynomial".
    """

    # Define vorticity labels mapping
    vorticity_labels = {
        1: "Linear waves",
        2: "Asymmetric billows",
        3: "Coherent vortices",
        4: "Breccia"
    }
    
    # 1) Count occurrences for each vorticity (1, 2, 3, 4)
    vorticity_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    for outcrop in all_outcrops:
        for layer in outcrop:
            vort = layer.get("vorticity")
            if vort in vorticity_counts:
                vorticity_counts[vort] += 1

    # Convert to arrays for plotting
    x_vort = np.array([1, 2, 3, 4])
    y_counts = np.array([vorticity_counts[v] for v in x_vort])
    
    # Replace zero counts to avoid log10(0)
    y_counts[y_counts == 0] = 1e-6

    # Precompute log10(N) for the bar chart
    log_counts = np.log10(y_counts)

    # 2) Create the bar plot using the log10 values
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(x_vort, log_counts, color="skyblue", edgecolor="black", alpha=0.8, width=0.6)
    ax.set_xlabel("Deformation Degree", fontsize=12)
    ax.set_ylabel("log10(Number of Occurrences)", fontsize=12)
    ax.set_title("Vorticity Occurrences (log₁₀ scale) Across All Outcrops", fontsize=14)
    
    # Set x-axis ticks to use the descriptive labels instead of numbers
    tick_labels = [vorticity_labels[v] for v in x_vort]
    ax.set_xticks(x_vort)
    ax.set_xticklabels(tick_labels, rotation=15, fontsize=10)
    
    # 3) Fit a function in the *raw* domain, then plot it in log space
    if fit_function.lower() == "exponential":
        # Raw model: N = A * exp(B*x)
        def exp_model(x, A, B):
            return A * np.exp(B * x)
        
        # Initial guess can help curve_fit converge
        initial_guess = (1.0, 0.5)
        params, _ = curve_fit(exp_model, x_vort, y_counts, p0=initial_guess)
        A, B = params
        
        # Evaluate the fit in the raw domain
        fit_raw = exp_model(x_vort, A, B)  # N_fitted
        # Convert to log10 for plotting
        fit_log = np.log10(fit_raw)
        
        fit_label = f"Exp Fit: N = {A:.2f} e^({B:.2f}x)"
        ax.plot(x_vort, fit_log, color="red", marker="o", linestyle="--", label=fit_label)

    else:
        # Default: polynomial fit in the raw domain: N = a x^2 + b x + c
        degree = 2
        poly_params = np.polyfit(x_vort, y_counts, deg=degree)
        # Evaluate polynomial in the raw domain
        fit_raw = np.polyval(poly_params, x_vort)
        # Convert to log10
        fit_log = np.log10(fit_raw)

        # Build a label like: "Poly Fit: N = ax^2 + bx + c"
        # Round to 2 decimals for clarity
        a, b, c = poly_params
        fit_label = f"Poly Fit: N = {a:.2f}x² + {b:.2f}x + {c:.2f}"
        ax.plot(x_vort, fit_log, color="red", marker="o", linestyle="--", label=fit_label)
    
    ax.legend(fontsize=10)
    
    # 4) Save the figure
    os.makedirs(fig_dir, exist_ok=True)
    fig_name = "vorticity_counts_fit.png"
    fig_path = os.path.join(fig_dir, fig_name)
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Figure saved at: {fig_path}")

plot_vorticity_distribution(all_outcrops, fig_dir, fit_function="polynomial")

for outcrop in all_outcrops:
    outcrop_name = f"Outcrop{all_outcrops.index(outcrop) + 1}"
    if outcrop_name == 'Outcrop14' :
        pass

    outplot(outcrop, outcrop_name, fig_dir)
    plot_fulldelta(outcrop, outcrop_name, fig_dir, sed_rate=0.00053, resolution=10)
    plot_deltavort(outcrop, outcrop_name, fig_dir, sed_rate=0.00053, resolution=10)

    delta_array = fulldelta(outcrop, sed_rate=0.00053, resolution=10)
    power_spec_plot(delta_array, 10, fig_dir, outcrop_name)