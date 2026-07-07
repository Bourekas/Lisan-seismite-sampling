import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from stratigraphic_boxcar_plotting import table_to_directory
from tqdm import tqdm

# ─── Parameters ──────────────────────────────────────────────────────────────
data_dir = r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files"
fig_dir = r"C:\Users\Parthonaax\Desktop\Lisan\bootstraping modle figs"
os.makedirs(fig_dir, exist_ok=True)

n_sims = 5000  # bootstrap replicates

# Helper simulation function
def simulate_count(thicks, flags, target_length):
    tot = 0.0
    count = 0
    n = len(thicks)
    while tot < target_length:
        i = np.random.randint(n)
        tot += thicks[i]
        if flags[i]:
            count += 1
    return count

# Storage for all bootstrap results
all_counts = []

# ─── Loop over outcrops ────────────────────────────────────────────────────────
for fn in tqdm(os.listdir(data_dir)):
    if not fn.lower().endswith(".csv"):
        continue
    path = os.path.join(data_dir, fn)
    out = table_to_directory(path)
    
    # Build arrays
    thicks = np.array([layer["thickness"] for layer in out])
    flags  = np.array([layer["name"] == "Deformation layer" for layer in out])
    
    length_m  = thicks.sum()
    observed  = int(flags.sum())
    
    # Bootstrap
    sims = np.array([simulate_count(thicks, flags, length_m) for _ in range(n_sims)])
    all_counts.append(sims)
    
    # Fit Gaussian
    mu, sigma = norm.fit(sims)
    
    # Plot
    plt.figure(figsize=(6,4))
    counts, bins, _ = plt.hist(sims, bins=30, density=True, alpha=0.6, label="Bootstrap")
    x = np.linspace(bins[0], bins[-1], 200)
    plt.plot(x, norm.pdf(x, mu, sigma), 'r--', label=f'Gaussian fit\n$\mu$={mu:.1f}, σ={sigma:.1f}')
    plt.axvline(observed, color='k', ls='-', label=f'Observed = {observed}')
    plt.title(f'Bootstrap Distribution: {fn}')
    plt.xlabel('Seismite count')
    plt.ylabel('Density')
    plt.legend(fontsize=8)
    plt.tight_layout()
    
    # Save figure
    fig_name = fn.replace('.csv','_bootstrap.png')
    plt.savefig(os.path.join(fig_dir, fig_name), dpi=300)
    plt.close()

# ─── Combined plot ────────────────────────────────────────────────────────────
plt.figure(figsize=(8,5))
# Flatten and combine all sims
combined = np.concatenate(all_counts)
mu_c, sigma_c = norm.fit(combined)
counts, bins, _ = plt.hist(combined, bins=50, density=True, alpha=0.5, label="All outcrops")
x = np.linspace(bins[0], bins[-1], 300)
plt.plot(x, norm.pdf(x, mu_c, sigma_c), 'r-', lw=2, label=f'Gaussian fit\n$\mu$={mu_c:.1f}, σ={sigma_c:.1f}')
plt.title('Combined Bootstrap Distributions')
plt.xlabel('Seismite count')
plt.ylabel('Density')
plt.legend(fontsize=9)
plt.tight_layout()

# Save combined figure
plt.savefig(os.path.join(fig_dir, 'combined_bootstrap.png'), dpi=300)
plt.show()
