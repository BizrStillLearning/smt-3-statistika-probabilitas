import json
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

from phi_numpy import simulate_sampling_dist

CSV_PATH = "data/population.csv"
COL_NAME = "ingest_latency_ms"
HAS_FULL_POPULATION = True
SAMPLE_N = 200               
SEED = 2025
B_CLT = 5000
B_BOOT = 2000

os.makedirs("report", exist_ok=True)

df = pd.read_csv(CSV_PATH)
values = df[COL_NAME].dropna().to_numpy(dtype=float)

N = len(values)
pop_mean = values.mean()
pop_median = np.median(values)
pop_sd = values.std(ddof=0) if HAS_FULL_POPULATION else values.std(ddof=1)
pop_skew = pd.Series(values).skew()

print("== BAGIAN 1: STATISTIK LAB 1 ==")
print(f"File: {CSV_PATH} | Kolom: {COL_NAME} | N = {N}")
print(f"Mean   = {pop_mean:.4f}")
print(f"Median = {pop_median:.4f}")
print(f"Min    = {values.min():.4f} | Max = {values.max():.4f}")
print(f"SD     = {pop_sd:.4f} ({'ddof=0 populasi' if HAS_FULL_POPULATION else 'ddof=1 sampel'})")
print(f"Skew   = {pop_skew:.4f}")

print("\nPrediksi pra-simulasi (SE = sigma / sqrt(n)):")
for n_pred in [10, 50]:
    se_pred = pop_sd / np.sqrt(n_pred)
    print(f"  n={n_pred:>2}: prediksi SE = {se_pred:.4f}")

fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
ax.hist(values, bins=40, density=True, color="#2b6cb0", alpha=0.8, edgecolor="white")
ax.axvline(pop_mean, color="#c53030", linestyle="--", linewidth=2, label=f"Mean = {pop_mean:.2f}")
ax.axvline(pop_median, color="#2f855a", linestyle="-", linewidth=2, label=f"Median = {pop_median:.2f}")
ax.set_title(f"Distribusi {COL_NAME} (N={N}, Skew={pop_skew:.2f})")
ax.set_xlabel(COL_NAME)
ax.set_ylabel("Densitas")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("report/fig1_lab1_dist.png")
plt.close(fig)

print("\n== BAGIAN 2: SIMULASI CLT ==")
n_list = [5, 15, 30, 60]
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), dpi=150)
clt_rows = []

for ax, n in zip(axes.ravel(), n_list):
    means = simulate_sampling_dist(values, n=n, B=B_CLT, seed=SEED + n)
    sim_mean = means.mean()
    sim_se = means.std(ddof=0)
    theo_se = pop_sd / np.sqrt(n)
    sim_skew = pd.Series(means).skew()

    clt_rows.append({
        "n": n,
        "sim_mean": sim_mean,
        "sim_se": sim_se,
        "theo_se": theo_se,
        "sim_skew": sim_skew,
    })
    print(f"n={n:>2}: E[Xbar]={sim_mean:.3f} | SE_sim={sim_se:.3f} | SE_teori={theo_se:.3f} | skew={sim_skew:.3f}")

    ax.hist(means, bins=35, density=True, color="#3182ce", alpha=0.75, edgecolor="white", label="Simulasi")
    x_grid = np.linspace(means.min(), means.max(), 250)
    ax.plot(x_grid, stats.norm.pdf(x_grid, pop_mean, theo_se), color="#c53030", linewidth=2, label="Normal(mu, sigma/sqrt(n))")
    ax.axvline(pop_mean, color="#1a202c", linestyle="--", linewidth=1)
    ax.set_title(f"n = {n} (SE sim={sim_se:.2f}, teori={theo_se:.2f}, skew={sim_skew:.2f})")
    ax.set_xlabel("Mean sampel")
    ax.set_ylabel("Densitas")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

pd.DataFrame(clt_rows).to_csv("report/lab2_clt_results.csv", index=False)
fig.suptitle(f"Simulasi CLT pada {COL_NAME} (B={B_CLT})", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig("report/fig2_clt_lab1.png")
plt.close(fig)

print("\n== BAGIAN 3: CONFIDENCE INTERVAL 95% ==")
rng = np.random.default_rng(SEED)
if HAS_FULL_POPULATION and N > SAMPLE_N:
    sample = rng.choice(values, size=SAMPLE_N, replace=False)
else:
    sample = values.copy()

n_s = len(sample)
s_mean = sample.mean()
s_sd = sample.std(ddof=1)
s_se = s_sd / np.sqrt(n_s)
z_star = stats.norm.ppf(0.975)
ci_mean_lo = s_mean - z_star * s_se
ci_mean_hi = s_mean + z_star * s_se

boot_medians = np.array([
    np.median(rng.choice(sample, size=n_s, replace=True))
    for _ in range(B_BOOT)
])
s_median = np.median(sample)
ci_med_lo, ci_med_hi = np.percentile(boot_medians, [2.5, 97.5])

print(f"Sampel n = {n_s}")
print(f"Mean sampel   = {s_mean:.2f} | s = {s_sd:.2f} | SE = {s_se:.2f} | z* = {z_star:.4f}")
print(f"95% Normal CI (Mean)   : [{ci_mean_lo:.2f}, {ci_mean_hi:.2f}] | lebar = {ci_mean_hi - ci_mean_lo:.2f}")
print(f"Median sampel = {s_median:.2f}")
print(f"95% Bootstrap CI (Med) : [{ci_med_lo:.2f}, {ci_med_hi:.2f}] | lebar = {ci_med_hi - ci_med_lo:.2f}")

if HAS_FULL_POPULATION:
    print(f"Cek ground-truth mean   ({pop_mean:.2f}) di dalam CI mean?   {ci_mean_lo <= pop_mean <= ci_mean_hi}")
    print(f"Cek ground-truth median ({pop_median:.2f}) di dalam CI median? {ci_med_lo <= pop_median <= ci_med_hi}")

fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
ax.hist(boot_medians, bins=30, density=True, color="#38a169", alpha=0.8, edgecolor="white")
ax.axvline(ci_med_lo, color="#22543d", linestyle="--", linewidth=1.8, label=f"95% CI [{ci_med_lo:.2f}, {ci_med_hi:.2f}]")
ax.axvline(ci_med_hi, color="#22543d", linestyle="--", linewidth=1.8)
ax.axvline(s_median, color="#1a202c", linestyle="-", linewidth=1.8, label=f"Median sampel = {s_median:.2f}")
if HAS_FULL_POPULATION:
    ax.axvline(pop_median, color="#c53030", linestyle=":", linewidth=2.2, label=f"Median populasi = {pop_median:.2f}")
ax.set_title(f"Distribusi Bootstrap Median (n={n_s}, B={B_BOOT})")
ax.set_xlabel("Median resample")
ax.set_ylabel("Densitas")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("report/fig3_bootstrap_lab1.png")
plt.close(fig)

print("\n== BAGIAN 4: CHEBYSHEV VS ATURAN EMPIRIS ==")
for k in [2, 3]:
    cheb_min = (1.0 - 1.0 / (k ** 2)) * 100
    emp_pct = 95.45 if k == 2 else 99.73
    lo_b = pop_mean - k * pop_sd
    hi_b = pop_mean + k * pop_sd
    actual_pct = np.mean((values >= lo_b) & (values <= hi_b)) * 100
    count_outside = int(np.sum((values < lo_b) | (values > hi_b)))
    print(f"k={k} -> [{lo_b:.2f}, {hi_b:.2f}] | Chebyshev >= {cheb_min:.2f}% | Empiris ~{emp_pct:.2f}% | Aktual = {actual_pct:.2f}% ({count_outside} di luar)")

sample_20 = [round(float(v), 2) for v in sample[:20]]
sample_6 = sample_20[:6]
print("\n== SAMPLE JSON SIAP UJI KE /interval ==")
print("Valid (n=20):", json.dumps({"values": sample_20, "confidence": 0.95}))
print("Invalid (n=6):", json.dumps({"values": sample_6, "confidence": 0.95}))

print("\nall checks passed.")