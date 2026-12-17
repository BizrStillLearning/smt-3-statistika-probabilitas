"""
Module 3 -- Continuous Distributions, Sampling Distributions & the CLT
sampling_distribution.py -- Example E4 (exact enumeration, n=2, with
replacement, from the tiny 6-value population) and the Central Limit
Theorem case study (Monte Carlo resampling of the mean at n=5,15,30,60 from
the strongly right-skewed ingest_latency_ms population).

Run:  python make_data.py  &&  python sampling_distribution.py
"""
import numpy as np
import pandas as pd
from itertools import product

# ============================================================ Example E4 ===
print("== Example E4: exact sampling distribution, n=2, with replacement ==")
pop = np.array([1, 2, 3, 4, 5, 15])
N = len(pop)
mu = pop.mean()
sigma2 = ((pop - mu) ** 2).mean()          # population variance (divide by N)
print(f"population = {pop.tolist()}, mu = {mu}, sigma^2 = {sigma2:.4f}")

pairs = list(product(pop, repeat=2))       # 36 equally likely ordered pairs
xbars = np.array([(a + b) / 2 for a, b in pairs])
print(f"number of equally likely pairs = {len(pairs)}  (expected 36)")
print(f"E[Xbar]  (mean of the 36 sample means) = {xbars.mean():.4f}  (expected {mu})")
print(f"Var(Xbar) (of the 36 sample means)     = {xbars.var():.4f}  "
      f"(expected sigma^2/n = {sigma2/2:.4f})")
assert np.isclose(xbars.mean(), mu)
assert np.isclose(xbars.var(), sigma2 / 2)

# print the 6x6 grid, matching the table in the module text
grid = xbars.reshape(N, N)
print("\n6x6 grid of Xbar = (a+b)/2:")
header = "      " + "  ".join(f"{v:>5}" for v in pop)
print(header)
for a, row in zip(pop, grid):
    print(f"a={a:>3} " + "  ".join(f"{v:>5.1f}" for v in row))

# ================================================== CLT case study =========
print("\n== CLT case study: sampling distribution of the mean latency ==")
df = pd.read_csv("data/population.csv")
population = df["ingest_latency_ms"].to_numpy()
pop_mean = population.mean()
pop_sd = population.std(ddof=0)
pop_skew = pd.Series(population).skew()
print(f"population (N={len(population)}): mean={pop_mean:.3f}  sd={pop_sd:.3f}  "
      f"skew={pop_skew:.3f}  (strongly right-skewed, gamma-shaped)")

rng = np.random.default_rng(2025)
B = 5000                                    # number of simulated samples per n
results = []
sample_means_by_n = {}
for n in [5, 15, 30, 60]:
    draws = rng.choice(population, size=(B, n), replace=True)
    means = draws.mean(axis=1)
    sample_means_by_n[n] = means
    theo_se = pop_sd / np.sqrt(n)
    results.append(dict(n=n, sim_mean=means.mean(), sim_se=means.std(ddof=0),
                        theo_se=theo_se, sim_skew=pd.Series(means).skew()))
    print(f"n={n:>2}: mean(Xbar)={means.mean():.3f} (pop mean {pop_mean:.3f}), "
          f"SE(Xbar)={means.std(ddof=0):.3f} (theory sigma/sqrt(n)={theo_se:.3f}), "
          f"skew(Xbar)={pd.Series(means).skew():.3f}")

res_df = pd.DataFrame(results)
res_df.to_csv("data/clt_summary.csv", index=False)
for n, means in sample_means_by_n.items():
    pd.Series(means).to_csv(f"data/clt_means_n{n}.csv", index=False, header=["xbar"])
print("\nwrote data/clt_summary.csv and data/clt_means_n{5,15,30,60}.csv")
print("\nall checks passed.")
