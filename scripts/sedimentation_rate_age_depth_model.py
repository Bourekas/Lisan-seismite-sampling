from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

# Original data
h = np.array([1690, 1586, 1528, 1480, 1236])*10  # increasing depth = deeper
age = np.array([39.7, 41.6, 42.6, 43.5, 48.25])*10**3  # adjusted last age

# Linear regression fit (depth vs age)
slope, intercept, r_value, p_value, std_err = linregress(age, h)
line_fit = slope * age + intercept
r_squared = r_value ** 2

# Redo the plot with BGU and CGU annotations

plt.figure(figsize=(7, 5))
plt.plot(age, h, 'o', label='Data', color='blue')
plt.plot(age, line_fit, '-', color='black',
         label=f'Fit: h = {slope:.2f}·age + {intercept:.2f}\n$R^2$ = {r_squared:.3f}')
'''
plt.errorbar(age[-1], h[-1],
             xerr=[[abs(age[-1] - 49.0)], [abs(age[-1] - 47.5)]],
             fmt='o', color='blue', capsize=5)
'''
plt.xlabel('Age (Years BP)')
plt.ylabel('Depth (mm)')
plt.title('Linear Age Model: Depth vs Age')

# Add annotations for BGU and CGU
plt.annotate('BGU', xy=(age[0], h[0]), xytext=(age[0] + 1000, h[0]),
             arrowprops=dict(arrowstyle='->'))
plt.annotate('CGU', xy=(age[-1], h[-1]), xytext=(age[-1]-100, h[-1] + 800),
             arrowprops=dict(arrowstyle='->'))

plt.legend()
plt.show()

