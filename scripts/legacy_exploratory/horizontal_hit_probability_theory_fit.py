import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score
from scipy import stats

# --- Model & Miss Function ---
def cdf_miss_log_alpha(l_array, alpha, L):
    return 1 - (np.log(alpha * l_array + 1)) / (np.log(alpha * L + 1))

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

# --- Load Horizontal Section Data ---
horizontal_dir = r"C:\Users\Parthonaax\Desktop\Lisan\Horizontal sections"
all_rest_of_arrays = []

for filename in os.listdir(horizontal_dir):
    if filename.lower().endswith(".csv"):
        filepath = os.path.join(horizontal_dir, filename)
        with open(filepath, "r", encoding="utf-8") as file:
            lines = file.readlines()[3:]  # Skip first 3 header lines
        L, N, DD = [], [], []
        for line in lines:
            parts = [p.strip().strip('"') for p in line.split(',')]
            try:
                length = float(parts[0])
                layer = int(parts[1])
                dd = parts[2].strip()
                dd = int(float(dd)) if dd not in ("", "nan", "-") else 0
                L.append(length)
                N.append(layer)
                DD.append(dd if layer == 1 else 0)
            except:
                continue
        arr = []
        for l, n, d in zip(L, N, DD):
            arr.extend([d if n == 1 else 0] * int(l))
        if len(arr) > 0 and np.max(arr) > 0:
            all_rest_of_arrays.append(arr)

# --- Plot P_miss with single theoretical curve per subplot ---
alphas = [1, 10, 100, 1000]
fig, axs = plt.subplots(2, 2, figsize=(14, 10))
axs = axs.flatten()

for idx, alpha in enumerate(alphas):
    r2_values = []
    all_ll = []

    for arr in all_rest_of_arrays:
        L = len(arr)
        ll = np.linspace(1, L, 200)
        all_ll.append(ll)  # Collect for later theoretical curve

        p_emp, p_err = [], []
        for l in ll:
            p, e = P_MISS_with_error(arr, l)
            p_emp.append(p)
            p_err.append(e)
        p_emp = np.array(p_emp)
        p_err = np.array(p_err)

        # Theoretical curve will be plotted once below using average L
        p_theory = cdf_miss_log_alpha(ll, alpha, L)
        r2 = r2_score(p_emp, p_theory)
        r2_values.append(r2)

        axs[idx].fill_between(ll, p_emp - p_err, p_emp + p_err, color='gray', alpha=0.3)
        axs[idx].plot(ll, p_emp, color='black', lw=1)

    # Plot average theoretical curve ONCE using average L
    avg_L = np.mean([len(arr) for arr in all_rest_of_arrays])
    ll_avg = np.linspace(1, avg_L, 200)
    p_theory_avg = cdf_miss_log_alpha(ll_avg, alpha, avg_L)
    axs[idx].plot(ll_avg, p_theory_avg, color='blue', linestyle='--', lw=2, label=f'Theory α={alpha}')

    avg_r2 = np.mean(r2_values)
    axs[idx].set_title(f'α = {alpha} | Avg $R^2$ = {avg_r2:.3f}')
    axs[idx].set_xlabel("Window length [cm]")
    axs[idx].set_ylabel("$P_{miss}(l)$")
    axs[idx].legend()
    axs[idx].grid(True)

plt.tight_layout()
plt_path = r"C:\Users\Parthonaax\Desktop\Lisan\horizontal figs\pmiss_subplots_alpha_variants.png"
plt.savefig(plt_path, dpi=300)
plt.show()
