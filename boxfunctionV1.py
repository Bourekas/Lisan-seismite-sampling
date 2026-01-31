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
from pathlib import Path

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

def outcrop2boxfunc(layers, resolution=0.001):
    """
    Create a 1D array representation of an outcrop at a specified resolution.

    Each element in the output array represents 1 mm (default resolution).
    For deformation layers (where layer["name"] is "Deformation layer"), the array
    is filled with the deformation degree (an integer 1–4). Non-deformation layers are 0.

    Parameters:
    -----------
    layers : list
        List of dictionaries containing layer details:
            - name (str): Name of the layer (e.g., "Deformation layer").
            - thickness (float): Thickness of the layer in meters.
            - degree (int, optional): Deformation degree (1–4) for deformation layers.
              (This key is required for deformation layers.)
            - Other keys (e.g., color, hatch) can also be provided.
    resolution : float, optional
        The resolution in meters for each element of the output array.
        Default is 0.001 m (1 mm resolution).

    Returns:
    --------
    np.ndarray
        A 1D NumPy array where each element corresponds to 1 mm.
        For deformation layers, each mm is given the layer's deformation degree;
        for non-deformation layers, the value is 0.

    Example:
    --------
    If a deformation layer with degree 3 has a thickness of 0.01 m, then 0.01/0.001 = 10 mm,
    and that segment of the array will be: [3, 3, 3, 3, 3, 3, 3, 3, 3, 3].
    """
    box_array = []
    
    # Loop over layers in reverse to build the outcrop from the bottom upward.
    for layer in layers:
        thickness_m = layer.get("thickness", 0)
        # Convert thickness from meters to number of mm (each element represents 1 mm)
        n_elements = int(round(thickness_m / resolution))
        
        # If the layer is a deformation layer, fill with its degree (assumed to be under "degree")
        if layer.get("name", "").lower() == "deformation layer":
            degree = layer.get("vorticity", 0)  # Make sure 'degree' is provided for deformation layers
            layer_values = [degree] * n_elements
        else:
            layer_values = [0] * n_elements
        
        box_array.extend(layer_values)
    
    return np.array(box_array)

all_paths = r'C:\Users\Parthonaax\Desktop\Lisan\outcrop data files'
fig_path = r"C:\Users\Parthonaax\Desktop\Lisan\box figures"

boxs = []

for file in os.listdir(all_paths):
    file_path = os.path.join(all_paths, file)
    file_name = Path(file_path).name
    data = table_to_directory(file_path)
    box = outcrop2boxfunc(data)
    boxs.append(box)
    plt.figure()
    plt.plot(box)
    plt.xlabel('Elevation (mm)')
    plt.ylabel('Marco-wetzler Degree (1-4)')
    plt.title(f'{file_name}')
    save_path = os.path.join(fig_path, f"boxplot_{file_name.replace('.csv','')}.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

#creating cross correlation map
num_outcrops = len(boxs)
cc_matrix = np.zeros((num_outcrops, num_outcrops))

max_length = max(len(arr) for arr in boxs)
standardized_arrays = [np.pad(arr, (0, max_length - len(arr)), mode='constant') for arr in boxs]

for i in range(num_outcrops):
    for j in range(num_outcrops):
        cc_matrix[i, j] = np.corrcoef(standardized_arrays[i], standardized_arrays[j])[0, 1]


filenames = [Path(f).stem for f in os.listdir(all_paths)]

# Create figure with large size to accommodate labels
plt.figure(figsize=(12, 10))

# Plot the correlation matrix
im = plt.imshow(cc_matrix, cmap='coolwarm', vmin=-1, vmax=1)

# Add colorbar
cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
cbar.set_label('Correlation Coefficient', rotation=270, labelpad=15)

# Set ticks and labels
tick_positions = np.arange(len(filenames))
plt.xticks(tick_positions, filenames, rotation=90, fontsize=8)
plt.yticks(tick_positions, filenames, fontsize=8)

# Add title and adjust layout
plt.title('Cross-Correlation Matrix of Outcrops')
plt.xlabel('Outcrops')
plt.ylabel('Outcrops')

# Make more space for labels
plt.tight_layout()

# Show the plot (interactive window)
plt.show()

sedimentation_rate = 0.013  # mm/year
time_box = {}

for file, spatial_box in zip(os.listdir(all_paths), boxs):
    file_name = Path(file).stem

    # Generate corresponding time array
    total_time = len(spatial_box) / sedimentation_rate
    time_axis = np.arange(0, total_time, 1/sedimentation_rate)

    # Ensure the length matches exactly
    if len(time_axis) > len(spatial_box):
        time_axis = time_axis[:len(spatial_box)]
    elif len(time_axis) < len(spatial_box):
        time_axis = np.pad(time_axis, (0, len(spatial_box)-len(time_axis)), 'edge')

    # Store data in the dictionary with filename as key
    time_box[file_name] = {
        'time': time_axis,
        'deformation': spatial_box
    }
example_file = list(time_box.keys())[0]

plt.figure(figsize=(10, 5))
plt.plot(time_box[example_file]['time'], time_box[example_file]['deformation'])
plt.xlabel('Time (years)')
plt.ylabel('Marco-Wetzler Degree (1-4)')
plt.title(f'Temporal Representation: {example_file}')
plt.grid(True)
plt.show()

