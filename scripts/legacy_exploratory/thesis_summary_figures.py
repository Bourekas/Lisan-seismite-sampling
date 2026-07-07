import os, glob
import numpy as np
import matplotlib.pyplot as plt
from stratigraphic_boxcar_plotting import table_to_directory, outcrop_to_boxcar

DATA_DIR = r"D:\Lisan\outcrop data files"
#DATA_DIR = r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files"
DX_M = 0.001  # 1 mm per sample

def phi(k):
    if k == 1:   return 0.02, 0.03
    elif k == 2: return 0.05, 0.06
    elif k == 3: return 0.10, 0.10
    elif k == 4: return 0.14, 0.11
    else:        raise ValueError("k must be 1..4")

def T(k):
    if k == 1:   return 0.03, 0.03
    elif k == 2: return 0.04, 0.04
    elif k == 3: return 0.10, 0.11
    elif k == 4: return 0.10, 0.15
    else:        raise ValueError("k must be 1..4")

# n = length * sum_k phi_k / T_k, with your variance expression
def n_model(length, sigma_len=0.01):
    n_val = 0.0
    n_var = 0.0
    for k in (1, 2, 3, 4):
        phi_val, phi_err = phi(k)
        T_val,   T_err   = T(k)
        n_val += length * (phi_val / T_val)
        n_var += (phi_val / T_val)**2 * sigma_len**2 \
               + (length / T_val)**2 * phi_err**2 \
               + ((length * phi_val) / (T_val**2))**2 * T_err**2
    return n_val, n_var   # variance; take sqrt for 1σ

# ---------- Build observed arrays once ----------
# ---------- Build observed arrays once ----------
lengths_m, counts = [], []

csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
print(f"Found {len(csv_files)} CSV files in {DATA_DIR}")

for fp in csv_files:
    layers = table_to_directory(fp)
    if not layers:
        print(f"  [WARN] {os.path.basename(fp)} → no layers, skipping")
        continue

    try:
        sig = outcrop_to_boxcar(layers)
    except TypeError:
        # if your function's signature is outcrop_to_boxcar(layers, scale)
        sig = outcrop_to_boxcar(layers, 0.00053)

    # if function returns (signal, x), take the signal part
    if isinstance(sig, (list, tuple)) and len(sig) > 0 and hasattr(sig[0], "__len__"):
        sig = sig[0]

    sig = np.asarray(sig, float)
    if sig.size == 0:
        print(f"  [WARN] {os.path.basename(fp)} → empty signal, skipping")
        continue

    # seismite count = transitions from 0 to non-zero
    thresh = 0.0
    seismites = 0
    if sig[0] > thresh:
        seismites += 1
    for i in range(1, sig.size):
        if sig[i-1] <= thresh and sig[i] > thresh:
            seismites += 1

    lengths_m.append(sig.size * DX_M)   # outcrop length in meters
    counts.append(seismites)

lengths_m = np.asarray(lengths_m, float)
counts    = np.asarray(counts,    int)

print(f"Number of valid outcrops used: {len(lengths_m)}")

if lengths_m.size == 0:
    raise RuntimeError(
        "lengths_m is empty: no valid outcrops/boxcar signals were found.\n"
        "→ Check DATA_DIR and what table_to_directory / outcrop_to_boxcar return."
    )

lengths_m = np.asarray(lengths_m, float)
counts    = np.asarray(counts,    int)

# ---------- Theoretical n for those lengths ----------
pairs = [n_model(L) for L in lengths_m]   # each element = (n_val, n_var)
n_pred, n_var = zip(*pairs)               # unzip into two sequences
n_pred = np.asarray(n_pred, float)
n_sig  = np.sqrt(np.asarray(n_var, float))   # 1σ error bars


# ---------- Helper for linear fit ----------
def safe_fit(xv, yv):
    """Return slope, intercept, r2; robust to degenerate cases."""
    xv = np.asarray(xv, float); yv = np.asarray(yv, float)
    mask = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[mask], yv[mask]
    if xv.size < 2 or (xv.max() - xv.min()) <= 0:
        return None
    try:
        slope, intercept = np.polyfit(xv, yv, 1)
    except Exception:
        xm, ym = xv.mean(), yv.mean()
        denom = np.sum((xv - xm)**2)
        if denom == 0:
            return None
        slope = np.sum((xv - xm)*(yv - ym)) / denom
        intercept = ym - slope*xm
    yhat = slope * xv + intercept
    ss_res = np.sum((yv - yhat)**2)
    ss_tot = np.sum((yv - yv.mean())**2)
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else np.nan
    return slope, intercept, r2

# ---------- ONE FIGURE with TWO SUBPLOTS ----------
fig, axs = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)

# (A) Observed vs. Theoretical (with error bars)
axs[0].scatter(lengths_m, counts, alpha=0.9, label='Observed', color='blue')
axs[0].errorbar(lengths_m, n_pred, yerr=n_sig, fmt='o', capsize=3,
                color = 'red', label='Theoretical$\pm\sigma^2$')
axs[0].set_xlabel(r'$\lambda$ (m)')
axs[0].set_ylabel('Seismite count')
axs[0].set_title('Observed vs. Theoretical')
axs[0].legend()

# (B) Seismites vs. Outcrop Length + fits
x, y = lengths_m, counts
axs[1].scatter(x, y, alpha=0.9, label="Outcrops", color = 'blue')

# Fit for ALL outcrops
fit_all = safe_fit(x, y)
if fit_all:
    slope, intercept, r2 = fit_all
    xx = np.linspace(x.min(), x.max(), 200)
    yy = slope * xx + intercept
    axs[1].plot(xx, yy, '--', label=f"Fit (all): N ≈ {slope:.2f}·L + {intercept:.2f}  (R²={r2:.2f})",
                color = 'red')

# Fit for NON-ICDP (length < 10 m)
mask_lt10 = x < 10.0
x_sub, y_sub = x[mask_lt10], y[mask_lt10]
fit_sub = safe_fit(x_sub, y_sub)
if fit_sub:
    slope_s, intercept_s, r2_s = fit_sub
    xx_s = np.linspace(x_sub.min(), x_sub.max(), 200)
    yy_s = slope_s * xx_s + intercept_s
    axs[1].plot(xx_s, yy_s, '-', label=f"Fit (<10 m): N ≈ {slope_s:.2f}·L + {intercept_s:.2f}  (R²={r2_s:.2f})",
                color = 'blue')

axs[1].set_xlabel(r"$\lambda$ (m)")
axs[1].set_ylabel("Seismite count")
axs[1].set_title("Seismites vs. Outcrop Length")
axs[1].legend()

plt.show()

# ---------- 3D Binomial PMF (kept as a separate figure) ----------
from scipy.stats import binom
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

p = 0.38                       # probability of success
n_values = np.arange(0, 300, 10)   # range of n
k_max = 120                    # maximum k to display

N, K = np.meshgrid(n_values, np.arange(0, k_max+1))
PDF = binom.pmf(K, N, p)

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(N, K, PDF, cmap="viridis", alpha=0.8)

# Highlight the line for n = 106
n_const = 106
k_line = np.arange(0, n_const+1)
pdf_line = binom.pmf(k_line, n_const, p)
ax.plot(np.full_like(k_line, n_const), k_line, pdf_line,
        color="red", lw=2, label=f"n = {n_const}")

ax.set_xlabel("n (number of possible SSD)")
ax.set_ylabel("k (number of interceptions)")
ax.set_zlabel("P(X=k)")
ax.set_title(f"Binomial PMF as function of n and k (p={p})")
ax.legend()

plt.tight_layout()
plt.show()


##counting the number of seismites found in each outcrop 
Phit = 0.38
# Observed counts
mu = counts.astype(float)

# Theoretical Ns from Eq. 3.24 for each outcrop length
Ns_list, Ns_var_list = zip(*(n_model(L) for L in lengths_m))
Ns     = np.asarray(Ns_list)              # N_s(λ)


Ns_err = np.sqrt((1/Phit**2)*(Ns*Phit*(1 - Phit))**2 + (mu/Phit**2)**2 * 0.16**2)

Nmiss = Ns - mu 
Nmiss_err = np.sqrt(Ns_err**2 + (Ns*Phit*(1 - Phit))**2)
mu_err = Ns*Phit*(1 - Phit)

succ_pres = mu / Nmiss

files  = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
labels = []

for fp in files:
    layers = table_to_directory(fp)           # returns a list of layer dicts
    if layers:
        label = layers[0].get("outcrop_number") or layers[0].get("coordinates")
    else:
        label = None
    if not label:
        label = os.path.splitext(os.path.basename(fp))[0]
    labels.append(str(label))

try:
    labels 
except NameError:
    labels = [f"Outcrop {i+1}" for i in range(len(Ns))]

idx = np.arange(len(Ns))
width = 0.42

fig, ax = plt.subplots(figsize=(12, 5))
bars1 = ax.bar(
    idx - width/2, mu, width, yerr=mu_err, 
    capsize=3, alpha=0.85, color='blue',
    label=r"$\mu_{\mathrm{observed}}$"
)
bars2 = ax.bar(
    idx + width/2, Nmiss, width, yerr=Nmiss_err, capsize=3,
    alpha=0.85, color='red',
    label=r"$N_{\mathrm{miss}}$"
)

ax.set_xticks(idx)
ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_ylabel("Count")
ax.set_title("Potential seismites (N_s) and missing counts (N_miss) per outcrop")
ax.legend()
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.show()

######################################################################################################################################################################
## counting the number of seismites found in each outcrop 

# Observed counts (one value per outcrop)
mu = counts.astype(float)

# Uncertainty on lambda (outcrop length) in meters:
sigma_lambda = 0.01   # σ_λ, change if you use a different value

# Compute N_s(λ) and its σ_N from Eq. 3.24 and the variance formula
Ns_list     = []
Ns_err_list = []

for L in lengths_m:   # L = λ for this outcrop
    phi_vals, phi_errs = [], []
    T_vals,   T_errs   = [], []

    for k in (1, 2, 3, 4):
        phi_val, phi_err = phi(k)   # (φ_k, σ_φk)
        T_val,   T_err   = T(k)     # (T_k, σ_Tk)
        phi_vals.append(phi_val); phi_errs.append(phi_err)
        T_vals.append(T_val);   T_errs.append(T_err)

    phi_vals = np.asarray(phi_vals)
    phi_errs = np.asarray(phi_errs)
    T_vals   = np.asarray(T_vals)
    T_errs   = np.asarray(T_errs)

    # Eq. 3.24: N_s = λ * Σ_k (φ_k / T_k)
    sum_phi_over_T = np.sum(phi_vals / T_vals)
    Ns_i = L * sum_phi_over_T

    # Var(N_s) = (Σ φ_k/T_k)^2 σ_λ^2
    #          + Σ (λ / T_k)^2 σ_φk^2
    #          + Σ (λ φ_k / T_k^2)^2 σ_Tk^2
    term1 = (sum_phi_over_T**2) * (sigma_lambda**2)
    term2 = np.sum((L / T_vals)**2 * (phi_errs**2))
    term3 = np.sum(((L * phi_vals) / (T_vals**2))**2 * (T_errs**2))
    sigma_N_i = np.sqrt(term1 + term2 + term3)

    Ns_list.append(Ns_i)
    Ns_err_list.append(sigma_N_i)

Ns     = np.asarray(Ns_list)      # N_s(λ) for each outcrop
Ns_err = np.asarray(Ns_err_list)  # σ_N

# Missing seismites and errors
Nmiss     = Ns - mu
mu_err    = np.sqrt(mu)           # e.g. Poisson 1σ; adjust if you prefer
Nmiss_err = np.sqrt(Ns_err**2 + mu_err**2)

# Fraction of potential seismites that are actually observed
succ_pres = mu / Ns

files  = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
labels = []

for fp in files:
    layers = table_to_directory(fp)           # returns a list of layer dicts
    if layers:
        label = layers[0].get("outcrop_number") or layers[0].get("coordinates")
    else:
        label = None
    if not label:
        label = os.path.splitext(os.path.basename(fp))[0]
    labels.append(str(label))

try:
    labels
except NameError:
    labels = [f"Outcrop {i+1}" for i in range(len(Ns))]

idx   = np.arange(len(Ns))
width = 0.42

fig, ax = plt.subplots(figsize=(12, 5))
bars1 = ax.bar(idx - width/2, mu, width, yerr=mu_err,
               capsize=3, alpha=0.85, color='blue',
               label=r"$\mu_{\mathrm{observed}}$")
bars2 = ax.bar(idx + width/2, Nmiss, width, yerr=Nmiss_err,
               capsize=3, alpha=0.85, color='red',
               label=r"$N_{\mathrm{miss}}$")

ax.set_xticks(idx)
ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_ylabel("Count")
ax.set_title("Potential seismites (N_s) and missing counts (N_miss) per outcrop")
ax.legend()
ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.show()
