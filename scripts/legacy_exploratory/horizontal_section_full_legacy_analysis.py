import os
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt 
from collections import Counter
import seaborn as sns
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score
from scipy import stats

# =============== DEFINING FUNCTIONS =================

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

def antropy(P_hit, P_miss):
    H = -(P_miss * np.log2(P_miss) + (P_hit) * np.log2(P_hit))
    return H

def binary_hits_from_array(arr, l):
    """
    Convert a deformation array to a sequence of hit/miss values (1/0) using sliding window.
    This functions result devided by the length of the array - arr - should give us P_HIT with up to 0.01 accuracy
    """
    hits = []
    for i in range(len(arr) - l + 1):
        window = arr[i:i+l]
        hit = 1 if any(x > 0 for x in window) else 0
        hits.append(hit)
    return hits

def MI(X, Y, l=7):
    # Step 1: Pad to equal length
    if len(X) > len(Y):
        Y = Y + [0] * (len(X) - len(Y))
    elif len(Y) > len(X):
        X = X + [0] * (len(Y) - len(X))

    # Step 3: Convert to binary sequences using window logic
    X_hits = binary_hits_from_array(X, l)
    Y_hits = binary_hits_from_array(Y, l)

    # Step 4: Equalize lengths again in case windowing shortened them - number of possible windows will be 
    # len(binary_hits) = N - l + 1
    min_len = min(len(X_hits), len(Y_hits))
    X_hits = X_hits[:min_len]
    Y_hits = Y_hits[:min_len]

    # Step 5: Count joint occurrences
    joint_counts = Counter(zip(X_hits, Y_hits))
    N = len(X_hits)

    # Step 6: Compute joint probabilities
    pxy = {}
    for a in [0, 1]:
        for b in [0, 1]:
            pxy[(a, b)] = joint_counts.get((a, b), 0) / N

    px = {0: pxy[(0, 0)] + pxy[(0, 1)], 1: pxy[(1, 0)] + pxy[(1, 1)]}
    py = {0: pxy[(0, 0)] + pxy[(1, 0)], 1: pxy[(0, 1)] + pxy[(1, 1)]}

    # Step 7: Calculate MI
    MI = 0
    for (a, b), p_ab in pxy.items():
        if p_ab > 0:
            MI += p_ab * np.log2(p_ab / (px[a] * py[b]))

    return MI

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

# =================================== END OF FUNCTION DEFINITION ======================================

# ================ managining the first 2 field recordings without DD =======================
horizontal_1 = r"C:\Users\Parthonaax\Desktop\Lisan\Horizontal sections\Horizontal section 1_1_V3 - Sheet1.csv"
horizontal_1_2 = r"C:\Users\Parthonaax\Desktop\Lisan\Horizontal sections\Horizontal section 1_2_V3 - Sheet1.csv"
Horizontal_paths12 = [horizontal_1, horizontal_1_2]

H_arrays = [] # Each element of the array is a single cm 
for path in Horizontal_paths12:
    L, N, DD = extract(path, convert_to_meters=False) # we dont convert to m because we wanna work with integers 
    H_array = []
    for l, n in zip(L, N):
        if n == 0: 
            H_array.extend([0] * int(l))
        elif n== 1: 
            H_array.extend([1] * int(l))
    H_arrays.append(H_array)

for arr in H_arrays:
    P = P_HIT(x = arr, l = 7)
    print(f'\n Hit probability: {P} ')
# =============================== END OF "FIRST TWO" ANALYSIS =================================

# ===================== creating boxcar functions for all arrays with recorded DD =========================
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
# =============================== end of boxcar generation =================================

# ===================== calculating probabilities, antropy and MI using the boxcar =========================
hit_probabilities = []
miss_probabilities = []
antropies = []

for i, arr in enumerate(all_rest_of_arrays):
    # calculating the probabilities for all data
    pit = P_HIT(x = arr, l = 7)
    hit_probabilities.append(pit)
    pis = P_MISS(x = arr, l = 7)
    miss_probabilities.append(pis)

    #calculating the antropy for all data
    ant = antropy(hit_probabilities[i], miss_probabilities[i])
    antropies.append(ant)

###### NEED TO CALCULATE MI MATRIX FOR HEAT MAP

print(f'\n NUMBER OF probabilities calculated {len(hit_probabilities)} / {len(all_rest_of_arrays)}')
# ===================== end of calculation =========================

# ===================== Using the calculations for the previuse section in order to creat plots =========================

#ploting the array, fft and laplace transfrom for all arrays
save_dir = r"C:\Users\Parthonaax\Desktop\Lisan\horizontal figs"  # Make sure this directory exists

for i, arr in enumerate(all_rest_of_arrays):
    arr_np = np.array(arr)  # Convert to a numpy array for processing
    
    # Create a new figure with 3 subplots (stacked vertically)
    fig, axs = plt.subplots(3, 1, figsize=(12, 15))
    
    # ---- Plot 1: Deformation Degree vs Distance ----
    axs[0].plot(np.arange(len(arr_np)), arr_np, lw=1)
    axs[0].set_title(f'Array {i+1}: Deformation Degree vs Distance')
    axs[0].set_xlabel('Distance (cm)')
    axs[0].set_ylabel('Deformation Degree')
    
    # ---- Plot 2: FFT Spectrum ----
    fft_vals = np.fft.fft(arr_np)
    freqs = np.fft.fftfreq(len(arr_np), d=1)  # assuming a sampling interval of 1 cm
    pos_mask = freqs >= 0
    axs[1].plot(freqs[pos_mask], np.abs(fft_vals)[pos_mask], lw=1)
    axs[1].set_title(f'Array {i+1}: FFT Spectrum')
    axs[1].set_xlabel('Frequency (1/cm)')
    axs[1].set_ylabel('Magnitude')
    
    # ---- Plot 3: Autocorrelation ----
    ac = autocorrelation(arr_np)
    lags = np.arange(len(ac))
    axs[2].plot(lags, ac, lw=1)
    axs[2].set_title(f'Array {i+1}: Autocorrelation')
    axs[2].set_xlabel('Lag (cm)')
    axs[2].set_ylabel('Autocorrelation')
    
    plt.tight_layout()
    
    # Save the figure to the specified directory
    save_path = os.path.join(save_dir, f"array_{i+1}_plot.png")
    plt.savefig(save_path, dpi=300)
    plt.close()  # Close the figure to free up memory

#plotting the antropy as a function of window length - expecting the entropy to decrease with window length
ls = np.arange(1, 10000)  # window lengths from 1 to 400 cm (avoid 0 to prevent log(0) issues)
plt.figure(figsize=(14, 8))

# Loop over each layer/array
for i, arr in enumerate(all_rest_of_arrays):
    antl = [antropy(P_HIT(x=arr, l=L), P_MISS(x=arr, l=L)) for L in ls]
    plt.plot(ls, antl)

plt.xlabel('Window length (cm)')
plt.ylabel('H(l)')
plt.title('Antropy as a function of window length')
plt.axvline(x=7, color='gray', linestyle='--', label='ICDP 5017-1')
plt.legend()
save_dir = r"C:\Users\Parthonaax\Desktop\Lisan\horizontal figs"
save_path = os.path.join(save_dir, "antropy_vs_window_length.png")
plt.savefig(save_path, dpi=300)

plt.close()

#plotting a heat map of MI between layers
# ---- Normalized Mutual Information Matrix ----
num_layers = len(all_rest_of_arrays)
nmi_matrix = np.zeros((num_layers, num_layers))

for i in range(num_layers):
    for j in range(num_layers):
        arr_i = all_rest_of_arrays[i]
        arr_j = all_rest_of_arrays[j]

        # Compute MI
        l = 59
        mi = MI(arr_i, arr_j, l)

        # Compute entropies
        hits_i = binary_hits_from_array(arr_i, l)
        hits_j = binary_hits_from_array(arr_j, l)

        # Truncate to same length for H(X), H(Y)
        min_len = min(len(hits_i), len(hits_j))
        hits_i = hits_i[:min_len]
        hits_j = hits_j[:min_len]

        p_hit_i = sum(hits_i) / len(hits_i)
        p_miss_i = 1 - p_hit_i
        Hx = antropy(p_hit_i, p_miss_i)

        p_hit_j = sum(hits_j) / len(hits_j)
        p_miss_j = 1 - p_hit_j
        Hy = antropy(p_hit_j, p_miss_j)

        # Normalize
        if Hx > 0 and Hy > 0:
            nmi_matrix[i, j] = mi / np.sqrt(Hx * Hy)
        else:
            nmi_matrix[i, j] = 0  # Avoid divide by zero

# ---- Plot Heatmap ----
plt.figure(figsize=(12, 10))
sns.heatmap(nmi_matrix, cmap="YlGnBu", annot=False, fmt=".2f", square=False,
            xticklabels=[f'Layer {i+1}' for i in range(num_layers)],
            yticklabels=[f'Layer {i+1}' for i in range(num_layers)])
plt.title("Mutual Information Between Layers (Window l = 59 cm)", fontsize=14)
plt.xlabel(f'Outcrop Index $i$', fontsize=18)
plt.ylabel(f'Outcrop Index $i$', fontsize=18)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

# Save figure
heatmap_path = os.path.join(save_dir, "MI_heatmap_largest_window.png")
plt.savefig(heatmap_path, dpi=300)
plt.close()

#plotting probabilities as a function of window length 

ls = np.arange(1, 400, 1)  # window lengths from 1 to 400 cm

plt.figure(figsize=(14, 8))
for i, arr in enumerate(all_rest_of_arrays):
    pmiss_curve = [P_MISS(x=arr, l=L) for L in ls]
    plt.plot(ls, pmiss_curve, label=f'Layer {i+1}')

plt.xlabel('Window length (l) [cm]', fontsize=18)
plt.ylabel('$ P_{miss}(l) $', fontsize=18)
plt.title('P_miss as a function of window length for all layers')
plt.axvline(x=7, color='gray', linestyle='--', label='ICDP 5017-1 (l=7 cm)')
plt.legend(fontsize='small', ncol=2)
plt.tight_layout()

# Save the figure if needed
save_path = os.path.join(save_dir, "pmiss_vs_window_length.png")
plt.savefig(save_path, dpi=300)
plt.close()



# plotting theoretical Vs empirical data for all 
# Define required functions
def P_MISS_with_error(arr, l):
    total_windows = len(arr) - int(l) + 1
    if total_windows <= 0:
        return 0, 0
    miss_count = 0
    for i in range(total_windows):
        window = arr[i:i+int(l)]
        if all(x == 0 for x in window):
            miss_count += 1
    p_miss = miss_count / total_windows
    stderr = np.sqrt(p_miss * (1 - p_miss) / total_windows)
    return p_miss, stderr

def cdf_miss_log_alpha(l_array, alpha, L):
    return 1 - (np.log(alpha * l_array + 1)) / (np.log(alpha * L + 1))

# Create save directory
save_dir = r"C:\Users\Parthonaax\Desktop\Lisan\horizontal figs"
os.makedirs(save_dir, exist_ok=True)

r2all = []
# Loop and generate plots
for i, arr in enumerate(all_rest_of_arrays):
    L = len(arr)
    ll = np.linspace(1, L, 200)
    
    p_emp, p_err = [], []
    for l in ll:
        p, e = P_MISS_with_error(arr, l)
        p_emp.append(p)
        p_err.append(e)
    p_emp = np.array(p_emp)
    p_err = np.array(p_err)

    def fit_model(l_array, alpha):
        return cdf_miss_log_alpha(l_array, alpha, L)

    try:
        # Fit logarithmic model
        popt, _ = curve_fit(fit_model, ll, p_emp, bounds=(0.0001, 10000))
        alpha_fit = popt[0]

        tho_fitted = fit_model(ll, alpha_fit)

        # Calculate R² for log model
        r2 = r2_score(p_emp, tho_fitted)
        r2all.append(r2)

        # Calculate Pearson correlation coefficient
        r, _ = stats.pearsonr(p_emp, tho_fitted)

        # Calculate t-statistic
        n = len(p_emp)
        t_stat = r * np.sqrt((n-2) / (1 - r**2))
        
        # Two-sided p-value from t-distribution
        p_value = 2 * (1 - stats.t.cdf(np.abs(t_stat), df=n-2))

        print(f"Layer {i+1}: alpha = {alpha_fit:.3f}, R² (log) = {r2:.3f}, p = {p_value:.3e}")

    except Exception as e:
        print(f"Layer {i+1}: Fitting failed - {e}")
        continue

    # Plot
    plt.figure(figsize=(10, 6))
    plt.fill_between(ll, p_emp - p_err, p_emp + p_err, color='gray', alpha=0.3, label='Measured $P_{miss}$ ± SE')
    plt.plot(ll, p_emp, color='black', label='Measured $P_{miss}$')
    plt.plot(ll, tho_fitted, color='blue', linestyle='--', linewidth=2, 
             label=fr'Log Model ($\alpha$ = {alpha_fit:.3f}, $R^2$ = {r2:.3f}, p = {p_value:.1e})')

    plt.xlabel("Window length $l$ [cm]")
    plt.ylabel("$P_{miss}(l)$")
    plt.title(f"Fitted Model with Standard Error (Layer {i+1})")
    plt.axvline(x=7, color='gray', linestyle='--', label='ICDP 5017-1 (7 cm)')
    plt.legend()
    plt.tight_layout()

    # Save to file
    filename = os.path.join(save_dir, f"layer_{i+1:02d}_pmiss_fit_p_value.png")
    plt.savefig(filename, dpi=300)
    plt.close()



##### alpha Vs L
# Define empirical P_miss with error
def P_MISS_with_error(arr, l):
    total_windows = len(arr) - int(l) + 1
    if total_windows <= 0:
        return 0, 0
    miss_count = 0
    for i in range(total_windows):
        window = arr[i:i+int(l)]
        if all(x == 0 for x in window):
            miss_count += 1
    p_miss = miss_count / total_windows
    stderr = np.sqrt(p_miss * (1 - p_miss) / total_windows)
    return p_miss, stderr

# Logarithmic model with alpha
def cdf_miss_log_alpha(l_array, alpha, L):
    return 1 - (np.log(alpha * l_array + 1)) / (np.log(alpha * L + 1))

# Initialize storage
alpha_list = []
length_list = []

# Loop over all layers
for i, arr in enumerate(all_rest_of_arrays):
    L = len(arr)
    ll = np.linspace(1, L, 200)

    # Compute empirical P_miss
    p_emp = []
    for l in ll:
        p, _ = P_MISS_with_error(arr, l)
        p_emp.append(p)
    p_emp = np.array(p_emp)

    # Fit alpha
    def fit_model(l_array, alpha):
        return cdf_miss_log_alpha(l_array, alpha, L)

    try:
        popt, _ = curve_fit(fit_model, ll, p_emp, bounds=(0.0001, 10000))
        alpha_fit = popt[0]
        alpha_list.append(alpha_fit)
        length_list.append(L)
    except:
        continue

mean_alpha = np.mean(alpha_list)
std_alpha = np.std(alpha_list)
meadian_alpha = np.median(alpha_list)
print(f'\n Mean alpha: {mean_alpha} \n STD alpha: {std_alpha} \n Meadian alpha: {meadian_alpha}')

# Plot alpha vs R^2
plt.figure(figsize=(8, 5))
plt.scatter(r2all, alpha_list, color='darkblue', alpha=0.8)
plt.xlabel('$R^{2}$')
plt.ylabel(r'$\alpha$')
plt.yscale('log')
plt.tight_layout()
# Save to file
filename = os.path.join(save_dir, "alphaVSR2.png")
plt.savefig(filename, dpi=300)
plt.close()

# Plot alpha vs L
plt.figure(figsize=(10, 6))
plt.scatter(length_list, alpha_list, color='darkblue', alpha=0.8)
plt.xlabel('Section Length $L$ [cm]')
plt.ylabel(r'Fitted $\alpha$')
plt.title(r'$\alpha$ vs. Total Layer Length $L$')
plt.grid(True)
plt.tight_layout()
# Save to file
filename = os.path.join(save_dir, f"layer_{i+1:02d}_pmiss_fit.png")
plt.savefig(filename, dpi=300)
plt.close()



# Assuming alpha_list and r2all are ready
alpha_list = np.array(alpha_list)
r2all = np.array(r2all)

# Find order of magnitude
orders = np.floor(np.log10(alpha_list))

# Group R² values by order
order_r2 = {}
for order, r2 in zip(orders, r2all):
    if order not in order_r2:
        order_r2[order] = []
    order_r2[order].append(r2)

# Sort orders
sorted_orders = sorted(order_r2.keys())
counts = [len(order_r2[o]) for o in sorted_orders]
mean_r2 = [np.mean(order_r2[o]) for o in sorted_orders]
std_r2 = [np.std(order_r2[o], ddof=1) for o in sorted_orders]

# Plot
plt.figure(figsize=(7, 7))
bars = plt.bar(
    [f'$10^{{{int(o)}}}$' for o in sorted_orders],
    counts,
    color='lightsteelblue',
    edgecolor='black'
)

plt.xlabel('Order of Magnitude of Alpha')
plt.ylabel('Number of Layers')
plt.title('Distribution of Alpha Values by Order of Magnitude With $R^{2}$ For \n Alpha Values With Coresponding Order Of Magnitude')

# Annotate each bar with mean ± std of R²
for bar, mean, std in zip(bars, mean_r2, std_r2):
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.1,
        f'{mean:.2f}±{std:.2f}',
        ha='center',
        va='bottom',
        fontsize=9,
        rotation=0
    )

plt.tight_layout()

# Save and show
filename = os.path.join(save_dir, "alpha_order_distribution_with_R2_annotation.png")
plt.savefig(filename, dpi=300)
plt.show()



# Calculate R² between measured Pmiss and theoretical model with alpha = 10
fixed_alpha = 1
r2_fixed_alpha_all = []

for i, arr in enumerate(all_rest_of_arrays):
    L = len(arr)
    ll = np.linspace(1, L, 200)

    # Empirical P_miss
    p_emp = []
    for l in ll:
        p, _ = P_MISS_with_error(arr, l)
        p_emp.append(p)
    p_emp = np.array(p_emp)

    # Theoretical P_miss using fixed alpha
    p_theory = 1 - (np.log(fixed_alpha * ll + 1) / np.log(fixed_alpha * L + 1))

    # Calculate R²
    r2_fixed = r2_score(p_emp, p_theory)
    print(r2_fixed)
    r2_fixed_alpha_all.append(r2_fixed)

    print(f"Layer {i+1}: R² with fixed alpha = 10 is {r2_fixed:.4f}")

mean_alpha10 = np.mean(r2_fixed_alpha_all)
std_alpha10 = np.std(r2_fixed_alpha_all)
meadian_alpha10 = np.median(r2_fixed_alpha_all)
print(f'\n Mean alpha: {mean_alpha10} \n STD alpha: {std_alpha10} \n Meadian alpha: {meadian_alpha10}')

# Assume all_rest_of_arrays and P_MISS_with_error are defined in the user's workspace

# Define alpha values from 10^-4 to 10^4
alphas = np.logspace(-4, 4, num=9)
stats_results = []

for alpha in alphas:
    r2_fixed_alpha_all = []

    for arr in all_rest_of_arrays:
        L = len(arr)
        ll = np.linspace(1, L, 200)

        # Empirical P_miss
        p_emp = []
        for l in ll:
            p, _ = P_MISS_with_error(arr, l)
            p_emp.append(p)
        p_emp = np.array(p_emp)

        # Theoretical P_miss using current alpha
        p_theory = 1 - (np.log(alpha * ll + 1) / np.log(alpha * L + 1))

        # Calculate R²
        r2_fixed = r2_score(p_emp, p_theory)
        r2_fixed_alpha_all.append(r2_fixed)

    # Calculate mean and standard deviation of R² for current alpha
    mean_r2 = np.mean(r2_fixed_alpha_all)
    std_r2 = np.std(r2_fixed_alpha_all)
    stats_results.append((alpha, mean_r2, std_r2))

# Convert results to DataFrame for clearer presentation
results_df = pd.DataFrame(stats_results, columns=['Alpha', 'Mean_R2', 'STD_R2'])

# Ensure alphas are in log scale for labeling clearly
labels = [f"$10^{{{int(np.log10(a))}}}$" for a in results_df['Alpha']]

plt.figure(figsize=(10, 6))

# Scatter plot with error bars
plt.errorbar(
    results_df['Alpha'], 
    results_df['Mean_R2'], 
    yerr=results_df['STD_R2'], 
    fmt='o-', 
    capsize=5, 
    markersize=7, 
    linewidth=1.5
)

plt.xscale('log')
plt.xlabel(r'$\alpha$')
plt.ylabel('Mean R²')
plt.title('Mean R² ± STD vs. α (log scale)')
plt.grid(True, which='both', linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()



# --- Horizontal Cross-Correlation Matrix ---

# 1. Prepare boxcar arrays
boxcar_arrays_horizontal = []
for i, arr in enumerate(all_rest_of_arrays):
    arr = np.array(arr)
    if len(arr) > 0 and np.max(arr) > 0:
        boxcar_arrays_horizontal.append(arr)
    else:
        print(f"Warning: Horizontal Array {i+1} is empty or zero.")

# 2. Pad all arrays to same length
max_len_horizontal = max(len(arr) for arr in boxcar_arrays_horizontal)
standardized_boxcars_horizontal = [
    np.pad(arr, (0, max_len_horizontal - len(arr)), mode='constant')
    for arr in boxcar_arrays_horizontal
]

# 3. Compute normalized cross-correlation matrix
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

num_layers_horizontal = len(standardized_boxcars_horizontal)
cc_matrix_horizontal = np.zeros((num_layers_horizontal, num_layers_horizontal))

for i in range(num_layers_horizontal):
    for j in range(num_layers_horizontal):
        cc_matrix_horizontal[i, j] = normalized_cross_correlation(
            standardized_boxcars_horizontal[i], standardized_boxcars_horizontal[j]
        )

# 4. Plot the cross-correlation matrix
save_dir = r"C:\Users\Parthonaax\Desktop\Lisan\horizontal figs"  # Reuse your horizontal figures folder
fig_name = "cross_correlation_horizontal_boxcar_matrix.png"
fig_path = os.path.join(save_dir, fig_name)

plt.figure(figsize=(8, 6))
contour = plt.contourf(np.arange(num_layers_horizontal), np.arange(num_layers_horizontal), cc_matrix_horizontal, cmap="viridis", levels=100)
plt.colorbar(contour, label="Cross-Correlation Coefficient")
plt.title("Cross-Correlation of Horizontal Boxcar Deformation Signals")
plt.xlabel("Horizontal Layer Index")
plt.ylabel("Horizontal Layer Index")
plt.xticks(ticks=np.arange(num_layers_horizontal), labels=[f"H{i+1}" for i in range(num_layers_horizontal)], rotation=45)
plt.yticks(ticks=np.arange(num_layers_horizontal), labels=[f"H{i+1}" for i in range(num_layers_horizontal)])

# Annotate significant values
for i in range(num_layers_horizontal):
    for j in range(num_layers_horizontal):
        if i != j and abs(cc_matrix_horizontal[i, j]) > 0.6:
            plt.text(j, i, f"{cc_matrix_horizontal[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white", fontweight="bold")

plt.tight_layout()
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Cross-correlation heatmap saved at: {fig_path}")




# ===================== end of plots =========================
