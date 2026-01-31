#!/usr/bin/env python3
"""
Standalone script to compute and plot the relative proportion of deformation degrees (DD) across all vertical outcrops,
annotated with total seismite events, mean ± STD per DD, and fitted exponential and polynomial models with R² and equations.
Uses the existing functions `table_to_directory` and `outcrop_to_boxcar` defined elsewhere.
"""
import os
from collections import Counter
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit

# Import the required functions from your existing module
# Adjust the import path according to your project structure
from outplot import table_to_directory, outcrop_to_boxcar

# -----------------------------------------------------------------------------
# User parameters: update these paths as needed
# -----------------------------------------------------------------------------
CSV_DIR = r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files"
FIG_DIR = r"C:\Users\Parthonaax\Desktop\Lisan\vertical box figures"
os.makedirs(FIG_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# 1) Load all outcrops and tally seismite events
# -----------------------------------------------------------------------------
csv_files = sorted(
    [os.path.join(CSV_DIR, f) for f in os.listdir(CSV_DIR) if f.lower().endswith('.csv')]
)
all_outcrops = [table_to_directory(fp) for fp in csv_files]

total_seismites = 0
records = []
for idx, outcrop in enumerate(all_outcrops, start=1):
    boxcar = outcrop_to_boxcar(outcrop, scale=1000)
    if len(boxcar) == 0:
        continue
    counts = Counter(boxcar)
    total_seismites += sum(counts.get(dd, 0) for dd in range(1, 5))
    total = len(boxcar)
    for dd in range(5):
        records.append({"DD": dd, "Value": counts.get(dd, 0) / total})

print(f"Total number of seismite events used: {total_seismites}")

# -----------------------------------------------------------------------------
# 2) Build DataFrame and compute mean, STD per DD
# -----------------------------------------------------------------------------
df = pd.DataFrame(records)
stats = df.groupby('DD')['Value'].agg(['mean', 'std']).reset_index()
x = stats['DD'].values
mean_y = stats['mean'].values
std_y = stats['std'].values

# -----------------------------------------------------------------------------
# 3) Define fit functions and compute fits with R²
# -----------------------------------------------------------------------------
def exp_fn(x, a, b):
    return a * np.exp(b * x)

def poly_fn(x, a, b, c):
    return a * x**2 + b * x + c

# Masks
mask_pos = mean_y > 0

# Exponential fit
exp_popt, _ = curve_fit(exp_fn, x[mask_pos], mean_y[mask_pos], p0=(1, -0.5))
pred_exp = exp_fn(x[mask_pos], *exp_popt)
ss_res_exp = np.sum((mean_y[mask_pos] - pred_exp)**2)
ss_tot_exp = np.sum((mean_y[mask_pos] - np.mean(mean_y[mask_pos]))**2)
r2_exp = 1 - ss_res_exp/ss_tot_exp
# Equation string
exp_eq = f"y={exp_popt[0]:.2f}e^({exp_popt[1]:.2f}x)"

# Polynomial fit
poly_popt, _ = curve_fit(poly_fn, x, mean_y)
pred_poly = poly_fn(x, *poly_popt)
ss_res_poly = np.sum((mean_y - pred_poly)**2)
ss_tot_poly = np.sum((mean_y - np.mean(mean_y))**2)
r2_poly = 1 - ss_res_poly/ss_tot_poly
# Equation string
poly_eq = f"y={poly_popt[0]:.2e}x²+{poly_popt[1]:.2e}x+{poly_popt[2]:.2e}"

# Smooth domain for plotting
x_fit = np.linspace(x.min(), x.max(), 200)
y_exp_s = exp_fn(x_fit, *exp_popt)
y_poly_s = poly_fn(x_fit, *poly_popt)

# -----------------------------------------------------------------------------
# 4) Plot raw jitter, mean ± STD annotations, and fits
# -----------------------------------------------------------------------------
plt.figure(figsize=(8, 6))
# Raw jittered points
sns.stripplot(data=df, x='DD', y='Value', jitter=True, size=5, alpha=0.6)
# Mean ± STD error bars
plt.errorbar(x, mean_y, yerr=std_y, fmt='o', color='black', capsize=5)
# Annotate mean ± STD above each point
for xi, my, sy in zip(x, mean_y, std_y):
    plt.text(xi, my + sy + 0.01, f"{my:.2f}±{sy:.2f}", ha='center', va='bottom', fontsize=8)
# Fit curves with legends including equations and R²
plt.plot(x_fit, y_exp_s, 'b-.', label=f'{exp_eq}, R²={r2_exp:.3f}')
plt.plot(x_fit, y_poly_s, 'g-', label=f'{poly_eq}, R²={r2_poly:.3f}')

# Labels & title
vorticity_labels = {
    0: "No deformation",
    1: "Linear waves",
    2: "Asymmetric billows",
    3: "Coherent vortices",
    4: "Breccia"
}
plt.xticks(ticks=list(vorticity_labels.keys()), labels=list(vorticity_labels.values()), rotation=15)
plt.xlabel('Deformation Degree')
plt.ylabel('Relative Proportion')
plt.title(f'DD Distribution Across Outcrops (n events = {total_seismites})')
plt.legend(fontsize=8)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()

# Save figure
outpath = os.path.join(FIG_DIR, 'dd_distribution_expo_poly_with_equations.png')
plt.savefig(outpath, dpi=300)
plt.close()

print(f"Saved plot with equations and fits to: {outpath}")
