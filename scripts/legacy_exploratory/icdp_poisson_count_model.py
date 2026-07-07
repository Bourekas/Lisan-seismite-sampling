import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson
from stratigraphic_boxcar_plotting import table_to_directory

icdp_dir = r"C:\Users\Parthonaax\Desktop\Lisan\outcrop data files\ICDP_5017_1__A_59_1-61_4-BGU-CGU - Sheet1.csv"
icdp = table_to_directory(icdp_dir)

number = []
thickness = []
for layer in icdp:
    thickness.append(layer['thickness'])
    if layer['name'] == "Deformation layer":
        number.append(1)

seismites = len(number)
length = sum(thickness)
seismite_avg = seismites/length
print(f'Number of seismites: {seismites}\nICDP length: {length}\nAvg seismites per m: {seismite_avg}')

k  = np.linspace(1, 151)
mu = seismite_avg * length

pmf = poisson.pmf(k, mu)
cdf = poisson.cdf(k, mu)

plt.subplot(1,2,1)
plt.plot(k, pmf)
plt.scatter(seismites, poisson.pmf(seismites, mu), color = 'red', label = 'Obsereved')
plt.xlabel('Number of hits'), plt.ylabel('Probability')
plt.legend()

plt.subplot(1,2,2)
plt.plot(k, cdf)
plt.scatter(seismites, poisson.cdf(seismites, mu), color = 'red', label = 'Obsereved')
plt.xlabel('Number of hits'), plt.ylabel('Probability')
plt.legend()
plt.show()


thicks = np.array([L["thickness"] for L in icdp])
flags  = np.array([L["name"]=="Deformation layer" for L in icdp])

L_target = thicks.sum()  # total core length (~10.17 m)
k_obs    = flags.sum()   # 106

def simulate_once():
    tot = 0
    count = 0
    n = len(thicks)
    while tot < L_target:
        i = np.random.randint(n)
        tot += thicks[i]
        if flags[i]:
            count += 1
    return count

# Monte Carlo
n_sims = 20000
counts = np.array([simulate_once() for _ in range(n_sims)])
p_emp  = np.mean(counts >= k_obs)

print(f"Bootstrap P(K ≥ {k_obs}) = {p_emp:.3f}")

# Plot histogram
plt.hist(counts, bins=range(np.max(counts)+2), density=True, alpha=0.6)
plt.axvline(k_obs, color='r', ls='--', label=f'Observed = {k_obs}')
plt.title('Bootstrap distribution of seismite counts')
plt.xlabel('Seismite count per core')
plt.ylabel('Probability')
plt.legend()
plt.show()