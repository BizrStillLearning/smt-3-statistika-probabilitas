"""
Module 3 -- Continuous Distributions, Sampling Distributions & the CLT
make_data.py -- generate the "population" used for the sampling-distribution
and CLT case study.

Module 3 needs something Modules 1-2 did not: a POPULATION large enough
that resampling from it behaves like resampling from a true infinite
population, so we can compare a simulated sampling distribution against the
exact theoretical formulas (E[Xbar]=mu, SE=sigma/sqrt(n)). We build a
N=5000 synthetic population of SuryaLog plant-days using the SAME
generative model as Module 1's case study (same gamma-shaped latency, same
lognormal-shaped energy), but WITHOUT Module 1's injected data-quality
faults -- those were Module 1's lesson; this module's lesson is about
sampling variability in an otherwise-clean population.

Writes:
  data/population.csv      -- N=5000 rows: ingest_latency_ms, energy_kwh,
                              irradiance (independent columns; each is its
                              own "population" for resampling).
  data/tiny_population.csv -- the 6-value hand-worked population
                              {1, 2, 3, 4, 5, 15} (Example E4).

Run FIRST:  python make_data.py
Seed 2025 -> every number quoted in the module text is reproducible.
"""
import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)
rng = np.random.default_rng(2025)
N = 5000

# ---- irradiance: same shape as Module 1's simulator (Normal, clipped) ----
irradiance = np.clip(rng.normal(5.0, 1.3, N), 1.0, 8.0)

# ---- ingest_latency_ms: identical generative model to Module 1's case
#      study (a strongly right-skewed gamma) -- this is the CLT workhorse
#      variable, precisely because it is far from Normal ----
latency = rng.gamma(shape=2.0, scale=45.0, size=N)

# ---- energy_kwh: identical lognormal-noise model to Module 1 ----
module_temp = 27 + 1.8 * (irradiance - 5) + rng.normal(0, 1.5, N)
humidity = np.clip(82 - 2.5 * (irradiance - 5) + rng.normal(0, 6, N), 45, 99)
panel_age = rng.uniform(0, 8, N)
mu = 0.2 + 0.95 * irradiance - 0.015 * module_temp - 0.004 * humidity - 0.03 * panel_age
energy = np.maximum(0.1, mu) * rng.lognormal(mean=0.0, sigma=0.25, size=N)

df = pd.DataFrame(dict(
    irradiance=irradiance.round(3),
    ingest_latency_ms=latency.round(2),
    energy_kwh=energy.round(3),
))
df.to_csv("data/population.csv", index=False)
print(f"wrote data/population.csv  {df.shape}")
print(df.describe().round(3))

# ---- the tiny hand-worked population (Example E4) ----
tiny = pd.DataFrame({"value": [1, 2, 3, 4, 5, 15]})
tiny.to_csv("data/tiny_population.csv", index=False)
print("\nwrote data/tiny_population.csv:", tiny["value"].tolist())
print("population mean =", tiny["value"].mean(),
      " population variance (divide by N) =",
      round(((tiny["value"] - tiny["value"].mean()) ** 2).mean(), 4))
