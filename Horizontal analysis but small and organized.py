import os
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt 
from collections import Counter
import seaborn as sns
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score
from scipy import stats

def extract(file_path, convert_to_meters=True):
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

def P_MISS(x, l):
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

    return miss_probability


Horizontal_paths = r"C:\Users\Parthonaax\Desktop\Lisan\Horizontal sections"

all_rest_of_arrays = []
for filename in os.listdir(Horizontal_paths):
    if filename.lower().endswith(".csv"):
        file = os.path.join(Horizontal_paths, filename)
        L, N, DD = extract(file, convert_to_meters=False)
        arr = []
        for l, n, d in zip(L, N, DD):
            if n == 0:
                arr.extend([0] * int(l))
            elif n == 1:
                arr.extend([(d if d is not None else 1)] * int(l))
        if np.max(arr) == 0:
            print(f"Warning: All-zero array detected in file: {filename}")
        if len(arr) > 0:  # check if non-empty!
            all_rest_of_arrays.append(arr)
        else:
            print(f"Warning: Array from file {filename} is empty and will be skipped.")


mis_probs = [P_MISS(X, l=7) for X in all_rest_of_arrays]
lengths = [len(X) for X in all_rest_of_arrays]

mean_miss = np.mean(mis_probs)
STDmiss = np.std(mis_probs)
print(f'{STDmiss}')
num_probs = np.arange(len(mis_probs))

plt.figure(figsize=(10, 6))
plt.scatter(num_probs, mis_probs, color='blue', label='Individual Sections')

# Plotting mean ± std
plt.axhline(mean_miss, color='red', linestyle='-', linewidth=2, label='Mean')
plt.fill_between(num_probs, mean_miss - STDmiss, mean_miss + STDmiss, color='red', alpha=0.2, label=f'$\sigma$ = ±{STDmiss:.2f}')

plt.xlabel('Section Index')
plt.ylabel('$P_{miss}(l=7\,cm)$')
plt.title('Probability to Miss a Deformation at 7cm with STD')
plt.grid(alpha=0.5, linestyle='--')
plt.legend()
plt.show()

# Plot P_miss vs total section length (L)
plt.figure(figsize=(10, 6))
plt.scatter(lengths, mis_probs, color='green', label='Sections')
plt.xlabel('Total Section Length (cm)')
plt.ylabel('$P_{miss}(l=7\,cm)$')
plt.title('Probability to Miss a Deformation vs. Section Length')
plt.grid(alpha=0.5, linestyle='--')
plt.legend()
plt.tight_layout()
plt.show()



