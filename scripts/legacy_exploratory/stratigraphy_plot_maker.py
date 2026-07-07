import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.signal import spectrogram

# Define stratigraphic data
layers_with_khi = [
    #section 1
    {"name": "Aragonite-detritus varves", "thickness": 0.51, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.028, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.107, "color": "darkkhaki", "hatch": "--"},
    {"name": "Aragonite-detritus varves", "thickness": 0.365, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.49, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.01, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.03, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.39, "color": "darkkhaki", "hatch": "--"},
    #section 2 
    {"name": "Aragonite-detritus varves", "thickness": 0.33, "color": "darkkhaki", "hatch": "--"},
    {"name": "Aragonite-detritus varves", "thickness": 0.06, "color": "darkkhaki", "hatch": "--"},
    {"name": "Aragonite-detritus varves", "thickness": 0.14, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.025, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.35, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.18, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.01, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.12, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.10, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.115, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.175, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.06, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.13, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.09, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.02, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.125, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.01, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.12, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.19, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.021, "color": "palegoldenrod", "hatch": ""},
    #section 3
    {"name": "Aragonite-detritus varves", "thickness": 0.13, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.0275, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.10, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.12, "color": "palegoldenrod", "hatch": ""},
    {"name": "Gypsum and Aragonite mix", "thickness": 0.93, "color": "darkgoldenrod", "hatch": "--"},
]

# Calculate cumulative thickness
cumulative_thickness_khi = [0]
for layer in layers_with_khi:
    cumulative_thickness_khi.append(cumulative_thickness_khi[-1] + layer["thickness"])

# Create the figure and axis
fig, ax = plt.subplots(figsize=(4, 10))

# Plot each layer
for i, layer in enumerate(layers_with_khi):
    # Draw base rectangle
    ax.add_patch(
        plt.Rectangle(
            (0, cumulative_thickness_khi[i]),  # Lower left corner
            1,  # Width
            layer["thickness"],  # Height
            facecolor=layer["color"],
            edgecolor="black",
            hatch=layer["hatch"]  # Apply the hatch pattern here
        )
    )

    # Add simple sine wave texture for the "Deformation layer" layers
    if layer["name"] == "Deformation layer":
        y_min = cumulative_thickness_khi[i]
        y_max = cumulative_thickness_khi[i + 1]
        x = np.linspace(0, 1, 500)

        # Adjust the frequency based on the thickness of the layer
        frequency = 10 * layer["thickness"]  # Higher frequency for thicker layers, lower for smaller ones

        for y_offset in np.linspace(y_min, y_max, 10):  # Repeat texture in the layer
            y = y_offset + 0.002 * np.sin(frequency * np.pi * x)  # Simple sine wave with adjustable amplitude and frequency
            ax.plot(x, y, color="white", lw=0.8)

# Format the plot
ax.set_xlim(0, 1)
ax.set_ylim(0, cumulative_thickness_khi[-1])
ax.set_xticks([])
ax.set_ylabel("Elevation (m)", fontsize=12)
ax.set_title("Outcrop number one", fontsize=14)
ax.yaxis.set_label_position("left")
ax.yaxis.tick_left()

# Create custom legend handles (one per unique layer type)
handles = []
added_names = set()  # To ensure each layer name appears only once

for layer in layers_with_khi:
    if layer["name"] not in added_names:  # Only add unique layer names
        added_names.add(layer["name"])

        if layer["name"] == "Deformation layer":
            # For the "Deformation layer" layer, add a simple sine wave texture in the legend
            x = np.linspace(0, 1, 500)
            y = 0.5 + 0.002 * np.sin(5 * np.pi * x)  # Simple sine wave with small amplitude
            ax.plot(x, y, color="gray", lw=1, alpha=0.0)  # Just plot for texture purpose
            handles.append(Patch(facecolor=layer["color"], edgecolor="black", label=layer["name"], hatch=''))
        else:
            # For other layers, use the hatch pattern
            handles.append(Patch(facecolor=layer["color"], edgecolor="black", label=layer["name"], hatch=layer["hatch"]))

# Display the legend outside the plot
ax.legend(handles=handles, title="Layers", loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=10)

# Display the plot
plt.tight_layout()
plt.show()
#%%
# outcrop number 2 

# Define stratigraphic data
layers_with_khi = [
    #section 1
    {"name": "Aragonite-detritus varves", "thickness": 0.75, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.085, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.135, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.32, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.39, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.035, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.225, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.216, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.265, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.1, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.14, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.21, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.17, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.075, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.41, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.12, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.34, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.04, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.29, "color": "darkkhaki", "hatch": "--"},
{"name": "Gypsum and Aragonite mix", "thickness": 0.66, "color": "darkgoldenrod", "hatch": "--"},

]

# Calculate cumulative thickness
cumulative_thickness_khi = [0]
for layer in layers_with_khi:
    cumulative_thickness_khi.append(cumulative_thickness_khi[-1] + layer["thickness"])

# Create the figure and axis
fig, ax = plt.subplots(figsize=(4, 10))

# Plot each layer
for i, layer in enumerate(layers_with_khi):
    # Draw base rectangle
    ax.add_patch(
        plt.Rectangle(
            (0, cumulative_thickness_khi[i]),  # Lower left corner
            1,  # Width
            layer["thickness"],  # Height
            facecolor=layer["color"],
            edgecolor="black",
            hatch=layer["hatch"]  # Apply the hatch pattern here
        )
    )

    # Add simple sine wave texture for the "Deformation layer" layers
    if layer["name"] == "Deformation layer":
        y_min = cumulative_thickness_khi[i]
        y_max = cumulative_thickness_khi[i + 1]
        x = np.linspace(0, 1, 500)

        # Adjust the frequency based on the thickness of the layer
        frequency = 10 * layer["thickness"]  # Higher frequency for thicker layers, lower for smaller ones

        for y_offset in np.linspace(y_min, y_max, 10):  # Repeat texture in the layer
            y = y_offset + 0.002 * np.sin(frequency * np.pi * x)  # Simple sine wave with adjustable amplitude and frequency
            ax.plot(x, y, color="white", lw=0.8)

# Format the plot
ax.set_xlim(0, 1)
ax.set_ylim(0, cumulative_thickness_khi[-1])
ax.set_xticks([])
ax.set_ylabel("Elevation (m)", fontsize=12)
ax.set_title("Outcrop number two", fontsize=14)
ax.yaxis.set_label_position("left")
ax.yaxis.tick_left()

# Create custom legend handles (one per unique layer type)
handles = []
added_names = set()  # To ensure each layer name appears only once

for layer in layers_with_khi:
    if layer["name"] not in added_names:  # Only add unique layer names
        added_names.add(layer["name"])

        if layer["name"] == "Deformation layer":
            # For the "Deformation layer" layer, add a simple sine wave texture in the legend
            x = np.linspace(0, 1, 500)
            y = 0.5 + 0.002 * np.sin(5 * np.pi * x)  # Simple sine wave with small amplitude
            ax.plot(x, y, color="gray", lw=1, alpha=0.0)  # Just plot for texture purpose
            handles.append(Patch(facecolor=layer["color"], edgecolor="black", label=layer["name"], hatch=''))
        else:
            # For other layers, use the hatch pattern
            handles.append(Patch(facecolor=layer["color"], edgecolor="black", label=layer["name"], hatch=layer["hatch"]))

# Display the legend outside the plot
ax.legend(handles=handles, title="Layers", loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=10)

# Display the plot
plt.tight_layout()
plt.show()

#%%
# outcrop number 3

# Define stratigraphic data
layers_with_khi = [
    #section 1
    {"name": "Gypsum and Aragonite mix", "thickness": 0.10, "color": "darkgoldenrod", "hatch": "--"},

    {"name": "Aragonite-detritus varves", "thickness": 0.34, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.03, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.30, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.03, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.085, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.04, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.155, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.135, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.01, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.20, "color": "palegoldenrod", "hatch": ""},
    {"name": "Gypsum and Aragonite mix", "thickness": 0.04, "color": "darkgoldenrod", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.095, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.1, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.2, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.025, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.03, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.48, "color": "darkkhaki", "hatch": "--"},
    #section2 
    {"name": "Deformation layer", "thickness": 0.165, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.09, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.04, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.22, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.11, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.05, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.15, "color": "palegoldenrod", "hatch": ""},
    #section 3
    {"name": "Aragonite-detritus varves", "thickness": 0.06, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.125, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.03, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.05, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.09, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.02, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.105, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.11, "color": "palegoldenrod", "hatch": ""},
    {"name": "Gypsum and Aragonite mix", "thickness": 1.05, "color": "darkgoldenrod", "hatch": "--"},



]

# Calculate cumulative thickness
cumulative_thickness_khi = [0]
for layer in layers_with_khi:
    cumulative_thickness_khi.append(cumulative_thickness_khi[-1] + layer["thickness"])

# Create the figure and axis
fig, ax = plt.subplots(figsize=(4, 10))

# Plot each layer
for i, layer in enumerate(layers_with_khi):
    # Draw base rectangle
    ax.add_patch(
        plt.Rectangle(
            (0, cumulative_thickness_khi[i]),  # Lower left corner
            1,  # Width
            layer["thickness"],  # Height
            facecolor=layer["color"],
            edgecolor="black",
            hatch=layer["hatch"]  # Apply the hatch pattern here
        )
    )

    # Add simple sine wave texture for the "Deformation layer" layers
    if layer["name"] == "Deformation layer":
        y_min = cumulative_thickness_khi[i]
        y_max = cumulative_thickness_khi[i + 1]
        x = np.linspace(0, 1, 500)

        # Adjust the frequency based on the thickness of the layer
        frequency = 10 * layer["thickness"]  # Higher frequency for thicker layers, lower for smaller ones

        for y_offset in np.linspace(y_min, y_max, 10):  # Repeat texture in the layer
            y = y_offset + 0.002 * np.sin(frequency * np.pi * x)  # Simple sine wave with adjustable amplitude and frequency
            ax.plot(x, y, color="white", lw=0.8)

# Format the plot
ax.set_xlim(0, 1)
ax.set_ylim(0, cumulative_thickness_khi[-1])
ax.set_xticks([])
ax.set_ylabel("Elevation (m)", fontsize=12)
ax.set_title("Outcrop number three", fontsize=14)
ax.yaxis.set_label_position("left")
ax.yaxis.tick_left()

# Create custom legend handles (one per unique layer type)
handles = []
added_names = set()  # To ensure each layer name appears only once

for layer in layers_with_khi:
    if layer["name"] not in added_names:  # Only add unique layer names
        added_names.add(layer["name"])

        if layer["name"] == "Deformation layer":
            # For the "Deformation layer" layer, add a simple sine wave texture in the legend
            x = np.linspace(0, 1, 500)
            y = 0.5 + 0.002 * np.sin(5 * np.pi * x)  # Simple sine wave with small amplitude
            ax.plot(x, y, color="gray", lw=1, alpha=0.0)  # Just plot for texture purpose
            handles.append(Patch(facecolor=layer["color"], edgecolor="black", label=layer["name"], hatch=''))
        else:
            # For other layers, use the hatch pattern
            handles.append(Patch(facecolor=layer["color"], edgecolor="black", label=layer["name"], hatch=layer["hatch"]))

# Display the legend outside the plot
ax.legend(handles=handles, title="Layers", loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=10)

# Display the plot
plt.tight_layout()
plt.show()

#%%
# outcrop number 4

# Define stratigraphic data
layers_with_khi = [
    #section 1

    {"name": "Aragonite-detritus varves", "thickness": 0.32, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.02, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.13, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.14, "color": "palegoldenrod", "hatch": ""},
    {"name": "Gypsum and Aragonite mix", "thickness": 0.63, "color": "darkgoldenrod", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.35, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.265, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.03, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.415, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.225, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.085, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.01, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.03, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.045, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.49, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.115, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.53, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.135, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.01, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.035, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.135, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.245, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.11, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.015, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.275, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.135, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.22, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.20, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.26, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.35, "color": "palegoldenrod", "hatch": ""},
    {"name": "Aragonite-detritus varves", "thickness": 0.055, "color": "darkkhaki", "hatch": "--"},
    {"name": "Deformation layer", "thickness": 0.15, "color": "palegoldenrod", "hatch": ""},
    {"name": "Gypsum and Aragonite mix", "thickness": 1.10, "color": "darkgoldenrod", "hatch": "--"},

]

# Calculate cumulative thickness
cumulative_thickness_khi = [0]
for layer in layers_with_khi:
    cumulative_thickness_khi.append(cumulative_thickness_khi[-1] + layer["thickness"])

# Create the figure and axis
fig, ax = plt.subplots(figsize=(4, 10))

# Plot each layer
for i, layer in enumerate(layers_with_khi):
    # Draw base rectangle
    ax.add_patch(
        plt.Rectangle(
            (0, cumulative_thickness_khi[i]),  # Lower left corner
            1,  # Width
            layer["thickness"],  # Height
            facecolor=layer["color"],
            edgecolor="black",
            hatch=layer["hatch"]  # Apply the hatch pattern here
        )
    )

    # Add simple sine wave texture for the "Deformation layer" layers
    if layer["name"] == "Deformation layer":
        y_min = cumulative_thickness_khi[i]
        y_max = cumulative_thickness_khi[i + 1]
        x = np.linspace(0, 1, 500)

        # Adjust the frequency based on the thickness of the layer
        frequency = 10 * layer["thickness"]  # Higher frequency for thicker layers, lower for smaller ones

        for y_offset in np.linspace(y_min, y_max, 10):  # Repeat texture in the layer
            y = y_offset + 0.002 * np.sin(frequency * np.pi * x)  # Simple sine wave with adjustable amplitude and frequency
            ax.plot(x, y, color="white", lw=0.8)

# Format the plot
ax.set_xlim(0, 1)
ax.set_ylim(0, cumulative_thickness_khi[-1])
ax.set_xticks([])
ax.set_ylabel("Elevation (m)", fontsize=12)
ax.set_title("Outcrop number four", fontsize=14)
ax.yaxis.set_label_position("left")
ax.yaxis.tick_left()

# Create custom legend handles (one per unique layer type)
handles = []
added_names = set()  # To ensure each layer name appears only once

for layer in layers_with_khi:
    if layer["name"] not in added_names:  # Only add unique layer names
        added_names.add(layer["name"])

        if layer["name"] == "Deformation layer":
            # For the "Deformation layer" layer, add a simple sine wave texture in the legend
            x = np.linspace(0, 1, 500)
            y = 0.5 + 0.002 * np.sin(5 * np.pi * x)  # Simple sine wave with small amplitude
            ax.plot(x, y, color="gray", lw=1, alpha=0.0)  # Just plot for texture purpose
            handles.append(Patch(facecolor=layer["color"], edgecolor="black", label=layer["name"], hatch=''))
        else:
            # For other layers, use the hatch pattern
            handles.append(Patch(facecolor=layer["color"], edgecolor="black", label=layer["name"], hatch=layer["hatch"]))

# Display the legend outside the plot
ax.legend(handles=handles, title="Layers", loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=10)

# Display the plot
plt.tight_layout()
plt.show()

# Initialize cumulative time and amplitudes
cumulative_time = [0]  # Start cumulative time at 0
amplitudes = []         # Amplitudes for layers

# Define sedimentation rate
sed_rate = 0.01  # m/unit time

# Loop through layers in REVERSE to simulate geological time progression
for layer in reversed(layers_with_khi):
    thickness = layer["thickness"]
    time_duration = thickness / sed_rate  # Time for this layer

    # Subtract time for backwards progression
    t_start = cumulative_time[-1]
    t_end = t_start + time_duration
    cumulative_time.append(t_end)

    # Assign amplitude based on layer type
    if layer["name"] == "Deformation layer":
        amplitudes.append(thickness)  # Deformation layers have thickness as amplitude
    else:
        amplitudes.append(0)  # Non-deformation layers have zero amplitude

# Reverse cumulative_time to align with forwards plotting order
cumulative_time.reverse()
amplitudes.reverse()

# Plot the time series
plt.figure(figsize=(8, 6))
plt.step(cumulative_time[:-1], amplitudes, where='post', color='darkred', label='Deformation Events')
plt.title("Time Series of Deformation Layers (Thickness)")
plt.xlabel("Time (years from upper gypsum sedimentation)")
plt.ylabel("Amplitude (Layer Thickness)")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()

# Initialize cumulative time and delta function times
cumulative_time = [0]  # Start cumulative time at 0
delta_times = []        # Times for delta functions
amplitudes = []         # Amplitudes for deformation layers only

# Loop through layers FORWARD (normal time progression)
for layer in layers_with_khi:  # No reversing here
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
plt.stem(reversed_delta_times, amplitudes, linefmt='darkred', markerfmt='o', basefmt=" ", label='Delta Functions')
plt.title("Delta Function Representation of Deformation Layers (Reversed Time)")
plt.xlabel("Time (years before upper gypsum sedimentation)")
plt.ylabel("Amplitude (Layer Thickness)")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()

#SPECTRAL ANALYSIS
from scipy.signal import spectrogram
import numpy as np
import matplotlib.pyplot as plt

# Ensure cumulative_time and midpoint_times are already defined
# Ensure amplitudes are for deformation layers only

# Prepare the time series signal (sum of all deltas in time)
total_time = abs(cumulative_time[-1])  # Total duration of the signal
sampling_rate = 1000  # Number of samples per unit time
signal_length = int(total_time * sampling_rate)  # Total samples in the signal

# Generate time array and initialize the signal
time_array = np.linspace(0, total_time, signal_length)  # Time starts at 0 and moves positively
time_series_signal = np.zeros_like(time_array)

# Populate the signal with delta functions at reversed times
for t_end, amp in zip(reversed_delta_times, amplitudes):
    if amp > 0:  # Only include non-zero deltas
        if 0 <= t_end <= total_time:  # Ensure t_end is in range
            index = np.abs(time_array - t_end).argmin()  # Find closest time index
            time_series_signal[index] += amp  # Add amplitude to the signal

# Compute the spectrogram
from scipy.signal import spectrogram
frequencies, times, Sxx = spectrogram(time_series_signal, fs=sampling_rate, nperseg=256, noverlap=128)

# Plot the spectrogram
plt.figure(figsize=(12, 6))
plt.pcolormesh(times, frequencies, 10 * np.log10(Sxx + 1e-10), shading='gouraud')  # Add 1e-10 to avoid log(0)
plt.colorbar(label='Power/Frequency (dB/Hz)')
plt.title("Spectrogram of Time Series Signal")
plt.xlabel("Time (years before upper gypsum sedimentation)")
plt.ylabel("Frequency (Hz)")
plt.ylim(0, 50)  # Limit frequency range for clarity
plt.grid()
plt.tight_layout()
plt.show()

# Compute the power spectrum
power_spectrum = np.abs(np.fft.fft(time_series_signal))**2
freqs = np.fft.fftfreq(len(time_series_signal), d=1/sampling_rate)

# Plot the power spectrum
plt.figure(figsize=(12, 6))
plt.plot(freqs[:len(freqs)//2], power_spectrum[:len(power_spectrum)//2])
plt.title("Power Spectrum of Time Series Signal")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power")
plt.grid()
plt.tight_layout()
plt.show()

# %%
