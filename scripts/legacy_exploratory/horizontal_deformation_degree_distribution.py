import os
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt 
from collections import Counter
import seaborn as sns
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score
from scipy import stats
from scipy.stats import linregress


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

def P_MISS(x, l, target):
    total_length = len(x)
    if total_length == 0:
        raise ValueError('ERROR: Division by zero detected! Check your input arrays for length.')
    # Get contiguous segment lengths where no deformation (0) is present.
    L_0 = compute_segments(x, target)
    # Calculate the "miss" contribution for each segment:
    # If a segment's length exceeds l, then (segment length - l) contributes to missing the seismite.
    miss_contrib = sum(max(0, l_0 - l) for l_0 in L_0)
    # Normalize the miss probability by the total length.
    miss_probability = miss_contrib / total_length

    return miss_probability


def relative_parts_all(arr):
    '''
    Computes the percentage of the total horizontal section 
    that is occupied by each deformation degree (0 to 4).

    Returns:
    - dict: keys are DD values (0–4), values are relative percentages
    '''
    total_cm = len(arr)
    if total_cm == 0:
        return {dd: 0.0 for dd in range(5)}
    
    parts = {}
    for dd in range(5):
        seg_lengths = compute_segments(arr, dd)
        parts[dd] = sum(seg_lengths) / total_cm
    
    return parts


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

fig_path = r"C:\Users\Parthonaax\Desktop\Lisan\horizontal presantage of deformation"
os.makedirs(fig_path, exist_ok=True)

for filename, arr in zip(os.listdir(Horizontal_paths), all_rest_of_arrays):
    if not filename.lower().endswith(".csv"):
        continue
    
    dir = relative_parts_all(arr)
    presval = [dir[0], dir[1], dir[2], dir[3], dir[4]] 

    plt.figure()
    plt.bar(['0', '1', '2', '3', '4'], presval)
    plt.ylabel('Relative Part (%)')
    plt.title(f"Relative DD - {filename}")
    plt.tight_layout()
    
    output_file = os.path.join(fig_path, f"{os.path.splitext(filename)[0]}_relative_deformation.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()


    # Collect all relative parts into a DataFrame for scatter plotting

relative_data = []  # list of (DD, value, outcrop_name)
for filename, arr in zip(os.listdir(Horizontal_paths), all_rest_of_arrays):
    if not filename.lower().endswith(".csv"):
        continue
    dd_fractions = relative_parts_all(arr)
    for dd in range(5):
        relative_data.append({
            "DD": dd,
            "Value": dd_fractions[dd],
            "Outcrop": os.path.splitext(filename)[0]
        })

df = pd.DataFrame(relative_data)

vorticity_labels = {
    0: "No deformation",
    1: "Linear waves",
    2: "Asymmetric billows",
    3: "Coherent vortices",
    4: "Breccia"
}

# Prepare data
x = df["DD"].values
y = df["Value"].values

# Linear fit
lin_slope, lin_intercept, lin_r, _, lin_std_err = linregress(x, y)
x_fit = np.linspace(min(x), max(x), 100)
y_lin_fit = lin_intercept + lin_slope * x_fit

# Exponential fit
def exp_func(x, a, b):
    return a * np.exp(b * x)

params, covariance = curve_fit(exp_func, x, y, p0=[1, 0.1])
y_exp_fit = exp_func(x_fit, *params)

# Confidence intervals for exponential fit
std_errors = np.sqrt(np.diag(covariance))
y_exp_upper = exp_func(x_fit, *(params + 1.96 * std_errors))
y_exp_lower = exp_func(x_fit, *(params - 1.96 * std_errors))

# R^2 for exponential fit
y_exp_pred = exp_func(x, *params)
exp_r2 = r2_score(y, y_exp_pred)

# Plotting
plt.figure(figsize=(7, 5))
sns.stripplot(data=df, x="DD", y="Value", jitter=True, size=5, alpha=0.7)

# Plot linear fit
plt.plot(x_fit, y_lin_fit, color='red', label=f'Linear fit: y={lin_slope:.2f}x+{lin_intercept:.2f}\n$R^2$={lin_r**2:.2f}')

# Plot exponential fit with confidence interval
plt.plot(x_fit, y_exp_fit, color='green', label=f'Exp fit: $y={params[0]:.2f} e^{{{params[1]:.2f} x}}$ \n$R^2$={exp_r2:.2f}')
plt.fill_between(x_fit, y_exp_lower, y_exp_upper, color='green', alpha=0.2, label='Exp fit 95% CI')

plt.title("Relative Deformation Degree Across Sections")
plt.ylabel("Relative Part (%)")
plt.xticks(ticks=list(vorticity_labels.keys()), labels=list(vorticity_labels.values()), rotation=15)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()

# Save figure
scatter_plot_path = os.path.join(fig_path, "relative_deformation_scatter_lin_exp_fit.png")
plt.savefig(scatter_plot_path, dpi=300)
plt.show()


# ==== Probability to hit each DD category across all horizontal outcrops ====

# Step 1: Collect data
hit_prob_data = []

for filename, arr in zip(os.listdir(Horizontal_paths), all_rest_of_arrays):
    if not filename.lower().endswith(".csv"):
        continue

    for dd in range(5):  # For each DD type
        miss_prob = P_MISS(arr, 7, dd)
        hit_prob = 1 - miss_prob  # Convert miss probability to hit
        hit_prob_data.append({
            "DD": dd,
            "Probability": hit_prob,
            "Outcrop": os.path.splitext(filename)[0]
        })

df_hit = pd.DataFrame(hit_prob_data)

# === Plot ===
plt.figure(figsize=(6, 5))
sns.stripplot(data=df_hit, x="DD", y="Probability", jitter=True, size=6, alpha=0.75)

vorticity_labels = {
    0: "No deformation",
    1: "Linear waves",
    2: "Asymmetric billows",
    3: "Coherent vortices",
    4: "Breccia"
}

plt.xticks(
    ticks=list(vorticity_labels.keys()),
    labels=list(vorticity_labels.values()),
    rotation=15
)

plt.title("Probability of Hitting a Single Type of Deformation in a 7cm Window")
plt.ylabel("Hit Probability")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()

# Save
hit_prob_path = os.path.join(fig_path, "horizontal_hit_probability_scatter.png")
plt.savefig(hit_prob_path, dpi=300)
plt.show()
