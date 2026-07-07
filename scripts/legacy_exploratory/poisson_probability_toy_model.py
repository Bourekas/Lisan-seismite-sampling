
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson

# Parameters
lam = 10.422  # seismites per meter
p = 0.38      # detection probability
L = 10.17     # core length in meters

# Effective mean of observed hits
mu = lam * L * p

# k range
k = np.arange(0, 152)

# Poisson PMF and tail CDF
pmf = poisson.pmf(k, mu)
cdf = poisson.cdf(k, mu)

# Plot PMF
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(k, pmf, marker='o', linestyle='-')
plt.xlabel('Number of detected seismites (k)')
plt.ylabel('Probability mass function')
plt.title(f'Poisson PMF (μ={mu:.1f})')
plt.grid(True)

# Plot tail probability P(K ≥ k)
plt.subplot(1, 2, 2)
plt.plot(k, 1 - cdf, marker='o', linestyle='-')
plt.xlabel('Number of detected seismites (k)')
plt.ylabel('Tail probability P(K ≥ k)')
plt.title('Poisson tail probabilities')
plt.grid(True)

plt.tight_layout()
plt.show()

