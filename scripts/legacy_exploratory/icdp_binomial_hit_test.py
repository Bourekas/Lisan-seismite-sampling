import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom, norm

# ─── Parameters ──────────────────────────────────────────────────────────────
n_layers = 151       # total suspected layers
p_hat    = 0.38      # detection probability
k_obs    = 106       # observed seismites

# ─── Binomial expectation ────────────────────────────────────────────────────
mean_hits = n_layers * p_hat
std_hits  = np.sqrt(n_layers * p_hat * (1 - p_hat))

# z-score and two-tailed p-value via normal approx
z_score = (k_obs - mean_hits) / std_hits
p_two_tailed = 2 * (1 - norm.cdf(abs(z_score)))

# 95% CI for K (exact binomial)
lower = int(binom.ppf(0.025, n_layers, p_hat))
upper = int(binom.ppf(0.975, n_layers, p_hat))

# ─── Print summary ────────────────────────────────────────────────────────────
print(f"Binomial(n={n_layers}, p={p_hat:.2f})")
print(f"  Expected hits       = {mean_hits:.1f} ± {std_hits:.1f}")
print(f"  Observed hits       = {k_obs}")
print(f"  z-score             = {z_score:.2f}")
print(f"  two-tailed p-value  = {p_two_tailed:.1e}")
print(f"  Exact 95% CI for K  = [{lower}, {upper}]\n")

# ─── Plot PMF with annotations ────────────────────────────────────────────────
k = np.arange(0, n_layers+1)
pmf = binom.pmf(k, n_layers, p_hat)

plt.figure(figsize=(8, 4))
plt.plot(k, pmf, lw=2, label="PMF")
plt.axvspan(mean_hits-std_hits, mean_hits+std_hits, color='green', alpha=0.2,
            label=f"±1 σ = {std_hits:.1f}")
plt.axvline(mean_hits, color='green', ls='-', lw=1.5, label=f"Mean = {mean_hits:.1f}")
plt.axvline(k_obs, color='gray', ls='--', lw=1.5, label=f"Observed = {k_obs}")
plt.axvline(lower, color='red', ls=':', lw=1.5, label=f"2.5 % = {lower}")
plt.axvline(upper, color='red', ls=':', lw=1.5, label=f"97.5 % = {upper}")

plt.title("Binomial PMF of Seismite Hits")
plt.xlabel("Number of detected seismites (k)")
plt.ylabel("Probability")
plt.legend(fontsize=8, loc="upper right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
