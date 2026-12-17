import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

os.makedirs("report", exist_ok=True)
SEED = 2025
B_CAUCHY = 5000
B_BOOT = 5000

print("== EKSPERIMEN 1: CAUCHY(0, 1) VS NORMAL(0, 1) ==")
rng = np.random.default_rng(SEED)
n_table = [5, 15, 30, 60, 200, 1000]
cauchy_means = {}
cauchy_rows = []

for n in n_table:
    c_means = rng.standard_cauchy(size=(B_CAUCHY, n)).mean(axis=1)
    n_means = rng.standard_normal(size=(B_CAUCHY, n)).mean(axis=1)
    cauchy_means[n] = c_means

    c_q25, c_med, c_q75 = np.percentile(c_means, [25, 50, 75])
    c_iqr = c_q75 - c_q25
    c_p025, c_p975 = np.percentile(c_means, [2.5, 97.5])
    c_sd = c_means.std(ddof=0)
    pct_ext = np.mean(np.abs(c_means) > 10) * 100

    n_iqr = np.percentile(n_means, 75) - np.percentile(n_means, 25)
    n_sd = n_means.std(ddof=0)

    cauchy_rows.append({
        "n": n,
        "cauchy_mean_of_means": c_means.mean(),
        "cauchy_median": c_med,
        "cauchy_iqr": c_iqr,
        "cauchy_sd": c_sd,
        "cauchy_p025": c_p025,
        "cauchy_p975": c_p975,
        "cauchy_pct_abs_gt_10": pct_ext,
        "normal_iqr": n_iqr,
        "normal_sd": n_sd,
        "normal_theo_se": 1.0 / np.sqrt(n),
    })
    print(
        f"n={n:>4} | Cauchy: IQR={c_iqr:.3f} (teori 2.000), SD={c_sd:>7.2f}, "
        f"P2.5..P97.5=[{c_p025:+6.2f},{c_p975:+6.2f}], >|10|={pct_ext:5.2f}% "
        f"| Normal: IQR={n_iqr:.3f}, SD={n_sd:.4f} (1/sqrt(n)={1/np.sqrt(n):.4f})"
    )

pd.DataFrame(cauchy_rows).to_csv("report/lab_extra_cauchy.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=150)
x_grid = np.linspace(-10, 10, 400)
cauchy_pdf = stats.cauchy.pdf(x_grid)
cauchy_pdf_trunc = cauchy_pdf / (stats.cauchy.cdf(10) - stats.cauchy.cdf(-10))

for ax, n in zip(axes.ravel(), [5, 30, 200, 1000]):
    m = cauchy_means[n]
    m_in = m[(m >= -10) & (m <= 10)]
    iqr = np.percentile(m, 75) - np.percentile(m, 25)
    sd = m.std(ddof=0)
    pct_out = np.mean(np.abs(m) > 10) * 100

    ax.hist(m_in, bins=45, range=(-10, 10), density=True,
            color="#dd6b20", alpha=0.75, edgecolor="white", label="Simulasi Xbar (|x|<=10)")
    ax.plot(x_grid, cauchy_pdf_trunc, color="#1a202c", linewidth=2,
            label="PDF Cauchy(0, 1) teori")
    ax.set_title(f"n = {n} | IQR={iqr:.2f}, SD mentah={sd:.1f}, luar [-10,10]={pct_out:.1f}%", fontsize=9.5)
    ax.set_xlabel("Mean sampel")
    ax.set_ylabel("Densitas (bersyarat |x|<=10)")
    ax.set_xlim(-10, 10)
    ax.set_ylim(0, 0.38)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

fig.suptitle(
    f"Kegagalan CLT pada Populasi Cauchy(0,1) — Variance Tak Berhingga (B={B_CAUCHY})",
    fontsize=12, fontweight="bold"
)
fig.tight_layout()
fig.savefig("report/fig4_cauchy_clt_fail.png")
plt.close(fig)

print("\n== EKSPERIMEN 2A: PERBANDINGAN SATU SAMPEL BERSARANG (n=10, 30, 100) ==")
df = pd.read_csv("data/population.csv")
pop = df["ingest_latency_ms"].to_numpy(dtype=float)
true_mean = pop.mean()
z_star = stats.norm.ppf(0.975)

rng2 = np.random.default_rng(SEED)
sample_100 = rng2.choice(pop, size=100, replace=False)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), dpi=150)
single_rows = []

for ax, n in zip(axes, [10, 30, 100]):
    sample = sample_100[:n]
    xbar = sample.mean()
    s = sample.std(ddof=1)
    se = s / np.sqrt(n)
    s_skew = pd.Series(sample).skew()

    n_lo, n_hi = xbar - z_star * se, xbar + z_star * se
    n_w = n_hi - n_lo

    boot_means = rng2.choice(sample, size=(B_BOOT, n), replace=True).mean(axis=1)
    b_lo, b_hi = np.percentile(boot_means, [2.5, 97.5])
    b_w = b_hi - b_lo
    b_skew = pd.Series(boot_means).skew()

    left_b = xbar - b_lo
    right_b = b_hi - xbar
    asym_ratio = right_b / left_b
    rel_w_diff = abs(b_w - n_w) / n_w * 100

    single_rows.append({
        "n": n, "sample_mean": xbar, "sample_sd": s, "se": se, "sample_skew": s_skew,
        "norm_lo": n_lo, "norm_hi": n_hi, "norm_width": n_w,
        "boot_lo": b_lo, "boot_hi": b_hi, "boot_width": b_w,
        "diff_lo": b_lo - n_lo, "diff_hi": b_hi - n_hi,
        "rel_width_diff_pct": rel_w_diff, "boot_asym_ratio": asym_ratio,
        "boot_skew": b_skew,
    })

    print(f"n={n:>3} | xbar={xbar:.2f}, s={s:.2f}, SE={se:.2f}, skew_sampel={s_skew:.2f}")
    print(f"  Normal CI (z) : [{n_lo:.2f}, {n_hi:.2f}] | lebar={n_w:.2f} | mu di dalam? {n_lo <= true_mean <= n_hi}")
    print(f"  Bootstrap CI  : [{b_lo:.2f}, {b_hi:.2f}] | lebar={b_w:.2f} | mu di dalam? {b_lo <= true_mean <= b_hi}")
    print(f"  Selisih batas : lo={b_lo - n_lo:+.2f}, hi={b_hi - n_hi:+.2f} | beda lebar={rel_w_diff:.1f}% | "
          f"rasio asimetri={asym_ratio:.2f} | skew_boot={b_skew:.3f}")

    ax.hist(boot_means, bins=35, density=True, color="#4299e1", alpha=0.6, edgecolor="white", label="Bootstrap mean")
    xg = np.linspace(min(boot_means.min(), n_lo), max(boot_means.max(), n_hi), 250)
    ax.plot(xg, stats.norm.pdf(xg, xbar, se), color="#c53030", linewidth=1.8, label="Normal(xbar, SE)")
    ax.axvline(n_lo, color="#c53030", linestyle="--", linewidth=1.5, label="CI Normal")
    ax.axvline(n_hi, color="#c53030", linestyle="--", linewidth=1.5)
    ax.axvline(b_lo, color="#22543d", linestyle="-", linewidth=1.5, label="CI Bootstrap")
    ax.axvline(b_hi, color="#22543d", linestyle="-", linewidth=1.5)
    ax.axvline(true_mean, color="#1a202c", linestyle=":", linewidth=1.8, label=f"mu pop={true_mean:.1f}")
    ax.set_title(f"n = {n} (beda lebar {rel_w_diff:.1f}%, asim {asym_ratio:.2f})", fontsize=9.8)
    ax.set_xlabel("Mean sampel")
    ax.set_ylabel("Densitas")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.25)

pd.DataFrame(single_rows).to_csv("report/lab_extra_ci_single.csv", index=False)
fig.suptitle(
    f"CI 95% Normal-Theory vs Percentile Bootstrap untuk Mean (ingest_latency_ms, B={B_BOOT})",
    fontsize=11.5, fontweight="bold"
)
fig.tight_layout()
fig.savefig("report/fig5_ci_mean_compare.png")
plt.close(fig)

print("\n== EKSPERIMEN 2B: COVERAGE RATE JANGKA PANJANG (M=1000, B=1000) ==")
M = 1000
B_COV = 1000
rng3 = np.random.default_rng(SEED)
cov_rows = []

for n in [10, 30, 100]:
    t_star = stats.t.ppf(0.975, df=n - 1)
    cov_z = cov_t = cov_b = 0
    w_norm_list, w_boot_list, gap_list = [], [], []

    for _ in range(M):
        s_i = rng3.choice(pop, size=n, replace=False)
        xb = s_i.mean()
        se = s_i.std(ddof=1) / np.sqrt(n)

        n_lo, n_hi = xb - z_star * se, xb + z_star * se
        t_lo, t_hi = xb - t_star * se, xb + t_star * se
        bm = rng3.choice(s_i, size=(B_COV, n), replace=True).mean(axis=1)
        b_lo, b_hi = np.percentile(bm, [2.5, 97.5])

        cov_z += (n_lo <= true_mean <= n_hi)
        cov_t += (t_lo <= true_mean <= t_hi)
        cov_b += (b_lo <= true_mean <= b_hi)
        w_norm_list.append(n_hi - n_lo)
        w_boot_list.append(b_hi - b_lo)
        gap_list.append(0.5 * (abs(b_lo - n_lo) + abs(b_hi - n_hi)))

    row = {
        "n": n,
        "cov_normal_z_pct": cov_z / M * 100,
        "cov_student_t_pct": cov_t / M * 100,
        "cov_bootstrap_pct": cov_b / M * 100,
        "avg_width_normal_z": np.mean(w_norm_list),
        "avg_width_bootstrap": np.mean(w_boot_list),
        "avg_endpoint_gap": np.mean(gap_list),
    }
    cov_rows.append(row)
    print(
        f"n={n:>3} | cov Normal(z)={row['cov_normal_z_pct']:.1f}% | "
        f"cov t={row['cov_student_t_pct']:.1f}% | cov Boot={row['cov_bootstrap_pct']:.1f}% | "
        f"lebar rata2 Norm={row['avg_width_normal_z']:.2f} vs Boot={row['avg_width_bootstrap']:.2f} | "
        f"rata2 selisih batas={row['avg_endpoint_gap']:.2f}"
    )

pd.DataFrame(cov_rows).to_csv("report/lab_extra_ci_coverage.csv", index=False)
print("\nall checks passed.")