"""
Module 3 -- Continuous Distributions, Sampling Distributions & the CLT
bootstrap_ci.py -- a percentile bootstrap confidence interval for the
median ingest_latency_ms, where no simple closed-form standard error
exists (unlike the mean).

Run:  python make_data.py  &&  python bootstrap_ci.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(2025)
df = pd.read_csv("data/population.csv")

# Pretend we only have a modest SAMPLE (n=200) from the population, as a
# real analyst would -- not the full N=5000 "population" (which exists
# here only so the module can grade itself against ground truth).
sample = rng.choice(df["ingest_latency_ms"].to_numpy(), size=200, replace=False)
sample_median = np.median(sample)
true_median = df["ingest_latency_ms"].median()   # ground truth, for comparison only

B = 2000
boot_medians = np.empty(B)
for b in range(B):
    resample = rng.choice(sample, size=len(sample), replace=True)
    boot_medians[b] = np.median(resample)

lo, hi = np.percentile(boot_medians, [2.5, 97.5])

print(f"sample size n = {len(sample)}")
print(f"sample median = {sample_median:.2f}")
print(f"population (ground-truth) median = {true_median:.2f}")
print(f"bootstrap B = {B}")
print(f"95% percentile bootstrap CI for the median: [{lo:.2f}, {hi:.2f}]")
print(f"ground-truth median inside the interval? {lo <= true_median <= hi}")

pd.Series(boot_medians).to_csv("data/bootstrap_medians.csv", index=False,
                               header=["median"])
print("\nwrote data/bootstrap_medians.csv")
