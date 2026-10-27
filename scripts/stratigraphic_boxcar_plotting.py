from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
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
    """Read measured columns by their own headers; keep missing values missing.

    Numeric units remain those of the CSV. Thickness is also returned in metres
    for compatibility. The sole headerless file, outcrop 10, uses its documented
    eight-column layout. No other headerless layout is guessed.
    """
    import csv
    import re

    def normalize(value):
        return " ".join(str(value).lower().replace("\ufeff", "").split())

    def field_for(header):
        h = normalize(header)
        if h == "thickness (cm)": return "thickness_cm"
        if h.startswith("type of pack"): return "pack_type"
        if h == "l (lamina/cm)": return "L_lamina_per_cm"
        if h == "b/d": return "B_over_D"
        if h.startswith("vorticity"): return "vorticity"
        if h.startswith("dip of constraining layer"): return "dip_constraining_deg"
        if h == "length (cm)": return "length_cm"
        if "vergence" in h and "deg" in h: return "avg_vergence_deg"
        if h.startswith("depth of bottom in core") and "(m)" in h: return "depth_bottom_m"
        return None

    def number(raw):
        # Field-approved conventions: annotations do not alter numeric values;
        # hyphen-separated measurements denote their arithmetic mean.
        text = str(raw).strip().lstrip("~").rstrip("*").strip()
        numeric = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
        separator = r"\s*[-\u2013\u2014]\s*"
        match = re.fullmatch(rf"({numeric})((?:{separator}{numeric})+)", text)
        if match:
            values = [float(match.group(1))]
            tail = match.group(2)
            while tail:
                item = re.match(rf"{separator}({numeric})", tail)
                values.append(float(item.group(1)))
                tail = tail[item.end():]
            value = sum(values) / len(values)
        else:
            try:
                value = float(text)
            except (ValueError, TypeError):
                return None
        return value if np.isfinite(value) else None

    with open(filepath, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2:
        raise ValueError(f"Missing metadata in {filepath}")
    metadata_map = {normalize(h): i for i, h in enumerate(rows[0]) if h.strip()}
    metadata = rows[1]
    def meta(name):
        i = metadata_map.get(name)
        return metadata[i].strip() if i is not None and i < len(metadata) else None
    outcrop_number = meta("outcrop number")
    coordinates = meta("coordinates")
    if not outcrop_number:
        raise ValueError(f"Missing outcrop identifier in {filepath}")

    mapping = None
    mapping_source = "measurement header"
    if outcrop_number == "10" and not any(
            row and normalize(row[0]) == "thickness (cm)" for row in rows[2:]):
        mapping = dict(enumerate([
            "thickness_cm", "pack_type", "L_lamina_per_cm", "B_over_D",
            "vorticity", "dip_constraining_deg", "length_cm", "avg_vergence_deg",
        ]))
        mapping_source = "explicit outcrop-10 layout (header absent)"

    numeric_fields = ["thickness_cm", "L_lamina_per_cm", "B_over_D", "vorticity",
                      "dip_constraining_deg", "length_cm", "avg_vergence_deg", "depth_bottom_m"]
    section = None
    layers = []
    pending_issues = []
    for row_number, row in enumerate(rows[2:], start=3):
        if not row or not any(cell.strip() for cell in row): continue
        if normalize(row[0]).startswith("section"):
            section = row[0].strip()
            continue
        if normalize(row[0]) == "thickness (cm)":
            mapping = {}
            for i, header in enumerate(row):
                key = field_for(header)
                if key:
                    if key in mapping.values():
                        raise ValueError(f"Duplicate measurement {key} in {filepath}, row {row_number}")
                    mapping[i] = key
                elif header.strip():
                    raise ValueError(f"Unknown measurement header {header!r} in {filepath}, row {row_number}")
            if not {"thickness_cm", "pack_type"}.issubset(mapping.values()):
                raise ValueError(f"Missing thickness/type header in {filepath}")
            mapping_source = "measurement header"
            continue
        if mapping is None:
            raise ValueError(f"No measurement header for {filepath}, row {row_number}")
        if len(row) != max(mapping) + 1:
            raise ValueError(f"Unexpected column count in {filepath}, row {row_number}")
        raw_fields = {key: row[i].strip() for i, key in mapping.items()}
        pack_type = raw_fields.get("pack_type", "")
        if "Gypsum" in pack_type:
            name, color, hatch = "Gypsum", "darkgoldenrod", "--"
        elif "Conglomerate" in pack_type:
            name, color, hatch = "Conglomerate", "lightgray", ".."
        elif pack_type in ("L", "L+G"):
            name, color, hatch = "Aragonite-detritus varves", "darkkhaki", "--"
        elif re.match(r"^(S\.|SA)", pack_type):
            name, color, hatch = "Deformation layer", "palegoldenrod", "//"
        else:
            pending_issues.append(f"row {row_number}: unknown layer type {pack_type!r}; skipped")
            continue
        values = {key: number(raw_fields.get(key)) for key in numeric_fields}
        issues = []
        range_conversions = {}
        for key, raw in raw_fields.items():
            if key != "pack_type" and values[key] is not None:
                try:
                    float(raw)
                except (ValueError, TypeError):
                    range_conversions[key] = {"raw": raw, "midpoint": values[key]}
        for key, raw in raw_fields.items():
            if key != "pack_type" and values[key] is None and raw.lower() not in ("", "-", "_", "nan", "none"):
                issues.append(f"{key}: unparsed {raw!r}")
        if values["thickness_cm"] is None or values["thickness_cm"] <= 0:
            pending_issues.append(f"row {row_number}: invalid thickness {raw_fields.get('thickness_cm')!r}; skipped")
            continue
        if values["L_lamina_per_cm"] is not None and values["L_lamina_per_cm"] <= 0:
            issues.append("L_lamina_per_cm: nonpositive measurement left missing")
            values["L_lamina_per_cm"] = None
        layers.append({
            "section": section, "name": name, "color": color, "hatch": hatch,
            "coordinates": coordinates, "outcrop_number": outcrop_number,
            "pack_type": pack_type, "thickness": values["thickness_cm"] * 1e-2,
            **values,
            "source_file": str(filepath), "source_csv_row": row_number,
            "column_mapping_source": mapping_source,
            "raw_fields": raw_fields, "parse_issues": issues,
            "range_conversions": range_conversions,
        })
    if pending_issues:
        import warnings
        warnings.warn(f"{filepath}: " + "; ".join(pending_issues), stacklevel=2)
    return layers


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

def table_to_directory_horizontal(file_path, convert_to_meters=True):
    """
    Extracts the length, layer, and deformation degree data from a fixed-format CSV file.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Error: The file '{file_path}' does not exist!")
    
    df = pd.read_csv(file_path, dtype=str, skipinitialspace=True, skiprows=3)
    df.columns = [col.strip().strip('"') for col in df.columns]
    
    # Match headers exactly (case-sensitive)
    required_headers = ["Length (cm)", "N. of L (0/1)", "DD (1-4)"]
    for header in required_headers:
        if header not in df.columns:
            raise ValueError(f"The file does not contain the expected '{header}' header.")
    
    lengths, layers, DD = [], [], []
    
    for idx, row in df.iterrows():
        # Process Length
        try:
            length_val = float(row["Length (cm)"])
            if convert_to_meters:
                length_val *= 1e-2
        except ValueError:
            print(f"Warning: Could not convert length value '{row['Length (cm)']}' at row {idx}. Skipping row.")
            continue

        # Process Layers
        try:
            layer_val = int(row["N. of L (0/1)"])
        except ValueError:
            print(f"Warning: Could not convert layer value '{row['N. of L (0/1)']}' at row {idx}. Skipping row.")
            continue

        # Process DD - handle missing or non-string values
        dd_raw = row["DD (1-4)"]
        if pd.isna(dd_raw):
            dd_str = ""
        else:
            dd_str = str(dd_raw).strip()
        
        if layer_val == 0:
            dd = 0
        else:
            if dd_str in ("", "nan", "-"):
                dd = 0  # default value when missing or invalid
            else:
                try:
                    dd = int(float(dd_str))
                except ValueError:
                    print(f"Warning: Could not convert DD value '{dd_str}' at row {idx}. Defaulting to 0.")
                    dd = 0

        lengths.append(length_val)
        layers.append(layer_val)
        DD.append(dd)
    
    if all(d == 0 for d in DD):
        DD = [1 if n == 1 else 0 for n in layers]
        print(f"[Info] All DDs zero → using binary fallback from layer data.")

    return lengths, layers, DD

def compute_segments(arr, target=1):
    """
    Compute lengths of contiguous segments in arr that equal the target value.
    """
    segments = [] # each segment is in unit of cm
    current_length = 0
    for item in arr:
        if item == target:
            current_length += 1
        else:
            if current_length > 0:
                segments.append(current_length)
                current_length = 0
    if current_length > 0:
        segments.append(current_length)
    return segments

def P_HIT(x, l):
    '''
    Calculates the probability density function for hitting a seismite 
    using some "borehole thickness" (window) within the section.
    
    Input:
    x - The array of 0s and 1s (numpy array) or DD describing the deformations.
        (0: no deformation, 1: deformation) - each 0 or 0 is i units of cm
    l - The width of the window (int or float) in units of cm 
    
    Output: 
    Hit probability (float)
    '''
    total_length = len(x)
    if total_length == 0:
        raise ValueError('ERROR: Division by zero detected! Check your input arrays for length.')
    
    # Get contiguous segment lengths where no deformation (0) is present.
    L_0 = compute_segments(x, target=0)
    
    # Calculate the "miss" contribution for each segment:
    # If a segment's length exceeds l, then (segment length - l) contributes to missing the seismite.
    miss_contrib = sum(max(0, l_0 - l) for l_0 in L_0)
    
    # Normalize the miss probability by the total length.
    miss_probability = miss_contrib / total_length
    
    # The hit probability is the complement of the miss probability.
    P_hit = 1 - miss_probability
    
    return P_hit