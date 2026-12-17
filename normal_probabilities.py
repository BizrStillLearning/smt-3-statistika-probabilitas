"""
Module 3 -- Continuous Distributions, Sampling Distributions & the CLT
normal_probabilities.py -- reproduce the z-score / Normal-probability hand
examples, and the quick-count margin-of-error calculation.

Run:  python normal_probabilities.py
"""
import numpy as np
from scipy import stats

# ------------------------------------------------- z-scores and the Normal
print("== z-scores on Normal(mu=5.0, sigma=1.25) ==")
mu, sigma = 5.0, 1.25
norm = stats.norm(mu, sigma)

for x in [6.25, 3.75, 7.5]:
    z = (x - mu) / sigma
    print(f"x={x}: z={z:+.2f}  P(X<x)=Phi(z)={norm.cdf(x):.4f}")

p_within_1sd = norm.cdf(6.25) - norm.cdf(3.75)
p_within_2sd = norm.cdf(7.5) - norm.cdf(2.5)
print(f"\nP(3.75 < X < 6.25) [mu +/- 1 sigma] = {p_within_1sd:.4f}  (empirical rule: ~0.68)")
print(f"P(2.5  < X < 7.5 ) [mu +/- 2 sigma] = {p_within_2sd:.4f}  (empirical rule: ~0.95)")
assert abs(p_within_1sd - 0.6827) < 0.001
assert abs(p_within_2sd - 0.9545) < 0.001

# --- inverse lookup: the value that cuts off the top 5% ---
z_95 = stats.norm.ppf(0.95)
x_95 = mu + z_95 * sigma
print(f"\nz for the top 5% (95th percentile): z={z_95:.4f} (hand value: 1.645)")
print(f"x = mu + z*sigma = {x_95:.4f}  (hand value: ~7.06)")
assert abs(z_95 - 1.645) < 0.001
assert abs(x_95 - 7.056) < 0.01

# ---------------------------------------- margin of error / sample size ---
print("\n== Quick-count-style margin of error ==")
# SE of a sample proportion, p=0.5 (worst case, maximises SE), n=2000
p, n = 0.5, 2000
se = np.sqrt(p * (1 - p) / n)
moe95 = 1.96 * se
print(f"p={p}, n={n}: SE = {se:.5f}, 95% margin of error = +/-{moe95:.4f} "
      f"({moe95*100:.2f} percentage points)")
assert abs(moe95 - 0.0219) < 0.001

# how big a sample to guarantee MoE <= 0.01 (1 percentage point) at p=0.5?
target_moe = 0.01
n_needed = (1.96 / target_moe) ** 2 * p * (1 - p)
print(f"sample size needed for MoE <= {target_moe} at p=0.5: n >= {n_needed:.0f}")

print("\nall checks passed.")
