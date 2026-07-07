import numpy as np
import matplotlib.pyplot as plt
import os
from stratigraphic_boxcar_plotting import table_to_directory_horizontal, P_HIT
from sklearn.metrics import r2_score, mean_squared_error
from tqdm import tqdm

# --- 1) load & normalize -----------------------------------------------
data_dir = r"C:\Users\Parthonaax\Desktop\Lisan\Horizontal sections"
all_arrays, true_lengths = [], []
for fn in os.listdir(data_dir):
    if not fn.lower().endswith(".csv"):
        continue
    L, N, DD = table_to_directory_horizontal(
        os.path.join(data_dir, fn), convert_to_meters=False
    )
    arr = []
    for seg_len, n, d in zip(L, N, DD):
        arr.extend([0]*int(seg_len) if n==0 else [d or 1]*int(seg_len))
    if len(arr) < 500:  # skip <5 m
        print(f'\nSkipping {fn}: shorter than 5 m\n')
        continue
    all_arrays.append(arr)
    true_lengths.append(len(arr))

ell = np.linspace(1e-6, 200, 200)
# precompute each array’s observed curve
P_obs_list = [np.array([P_HIT(arr, L_win) for L_win in ell])
              for arr in all_arrays]

# flatten for the grid‐search
X_all = np.concatenate([[L_win/L_true for L_win in ell]
                        for L_true in true_lengths])
P_all = np.concatenate(P_obs_list)

# --- 2) grid‐search α,β; track R² and per-array RMS ---------------------
alphas = np.linspace(0.1, 100, 500)
betas  = np.linspace(0.1,   5, 500)

best = {"r2": -np.inf}
r2_history        = []
residuals_history = []  # will be list of lists

for α in tqdm(alphas, desc="Searching α"):
    # try all β
    for β in betas:
        P_pred = 1 - np.exp(-α * X_all**β)
        r2 = r2_score(P_all, P_pred)
        if r2 > best["r2"]:
            best.update(r2=r2, α=α, β=β)
    # record best‐so‐far R²
    r2_history.append(best["r2"])
    # compute RMS for each array under current best(α,β)
    αb, βb = best["α"], best["β"]
    rms_list = []
    for P_obs, L_true in zip(P_obs_list, true_lengths):
        x = ell / L_true
        P_model = 1 - np.exp(-αb * x**βb)
        rms_list.append(np.sqrt(np.mean((P_obs - P_model)**2)))
    residuals_history.append(rms_list)

α_opt, β_opt = best["α"], best["β"]
print(f"Best α={α_opt:.4f}, β={β_opt:.4f},  R²={best['r2']:.4f}")

# compute global RMSE
P_pred_best = 1 - np.exp(-α_opt * X_all**β_opt)
rmse = np.sqrt(mean_squared_error(P_all, P_pred_best))
print(f"Global RMSE of best fit: {rmse:.4f}")

# --- 3) main plot with error bars, model band, and ℓ=7 markers ---------
plt.figure(figsize=(8,5))

# a) binned data error bars
bins = np.linspace(0,1,31)
inds = np.digitize(X_all, bins) - 1
centers = (bins[:-1] + bins[1:]) / 2
means   = np.array([P_all[inds==i].mean() for i in range(30)])
ses     = np.array([P_all[inds==i].std(ddof=1)/np.sqrt((inds==i).sum())
                    for i in range(30)])
plt.errorbar(centers, means, yerr=1.96*ses, fmt='o', ms=4,
             capsize=3, label="binned mean ±95% CI", alpha=0.8)

# b) raw data
plt.scatter(X_all, P_all, s=6, alpha=0.15, color='gray', label="raw data")

# c) best-fit + RMSE band
x_fit = np.linspace(0,1,300)
y_fit = 1 - np.exp(-α_opt * x_fit**β_opt)
plt.plot(x_fit, y_fit, lw=2, color="C3",
         label=rf"$1 - e^{{-{α_opt:.3f}(\ell/L)^{{{β_opt:.3f}}}}}, R^2={best['r2']:.3f}$")
plt.fill_between(x_fit, y_fit-rmse, y_fit+rmse, color="C3", alpha=0.2,
                 label=f"±RMSE band ({rmse:.3f})")

# d) markers at ℓ = 7 cm
L_q = 7.0
x7   = np.array([L_q / L_true for L_true in true_lengths])
P7   = np.array([P_HIT(arr, L_q) for arr in all_arrays])
P7m  = 1 - np.exp(-α_opt * x7**β_opt)
plt.scatter(x7, P7, marker='^', s=80, color='green', edgecolor='k',
            label=r"data $\ell=7\,$cm")
plt.scatter(x7, P7m, marker='v', s=80, color='lime', edgecolor='k',
            label=r"model $\ell=7\,$cm")

plt.xlabel(r"$\ell/L$")
plt.ylabel("Hit probability")
plt.legend(loc="lower right", fontsize="small", ncol=2)
plt.tight_layout()
plt.show()

# --- 4) plot R² vs α‐iteration ------------------------------------------
plt.figure(figsize=(8,4))
plt.plot(alphas, r2_history, lw=2)
plt.xlabel("α (iteration)")
plt.ylabel("Best $R^2$")
plt.title("Convergence of best $R^2$")
plt.tight_layout()
plt.show()

# --- 5) plot residuals per array vs α‐iteration ------------------------
residuals_history = np.array(residuals_history)  # shape (n_alpha, n_arrays)
plt.figure(figsize=(8,4))
for j in range(residuals_history.shape[1]):
    plt.plot(alphas, residuals_history[:, j],
             color='gray', alpha=0.3)
plt.plot(alphas, residuals_history.mean(axis=1),
         color='C3', lw=2, label="mean RMS error")
plt.xlabel("α (iteration)")
plt.ylabel("Per-array RMS residual")
plt.title("Residuals per array vs. α‐iteration")
plt.legend()
plt.tight_layout()
plt.show()

# --- 6) final prediction function --------------------------------------
def hit_prob_best(L_seismite_cm, L_win_cm):
    x = L_win_cm / L_seismite_cm
    return 1 - np.exp(-α_opt * x**β_opt)

print("Example P_hit(120 cm, 50 cm) =", hit_prob_best(120,50))

l_cm = 7.0
P7 = np.array([P_HIT(arr, l_cm) for arr in all_arrays])

print("\nObserved hit probabilities for l = 7 cm:")
for idx, p in enumerate(P7, start=1):
    print(f"Array {idx}: {p:.4f}\n")

mean_p7 = P7.mean()
std_p7 = P7.std(ddof=1)
sem_p7 = std_p7 / np.sqrt(len(P7))

print(f"\n\nMean hit probability: {mean_p7:.4f}")
print(f"Standard deviation:       {std_p7:.4f}")
print(f"Standard error of mean:   {sem_p7:.4f}\n\n")