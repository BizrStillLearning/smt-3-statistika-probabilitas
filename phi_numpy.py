import numpy as np
import pandas as pd
from scipy import stats

NODES, WEIGHTS = np.polynomial.legendre.leggauss(64)


def phi_numpy(z):
    z_arr = np.asarray(z, dtype=float)
    b = np.minimum(np.abs(z_arr), 10.0)  # Phi(10) sudah 1.0 pada presisi float64
    t = 0.5 * b[..., None] * (NODES + 1.0)  # petakan [-1, 1] -> [0, b]
    pdf = (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * t ** 2)
    integral = 0.5 * b * np.sum(WEIGHTS * pdf, axis=-1)
    res = np.where(z_arr >= 0.0, 0.5 + integral, 0.5 - integral)
    return float(res) if np.ndim(z) == 0 else res


def simulate_sampling_dist(population, n, B=5000, seed=2025):
    pop = np.asarray(population, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(pop, size=(B, n), replace=True)
    return draws.mean(axis=1)


if __name__ == "__main__":
    z_grid = np.linspace(-8, 8, 1601)
    max_err = np.max(np.abs(phi_numpy(z_grid) - stats.norm.cdf(z_grid)))
    print(f"Max abs error Phi(z) pada [-8, 8]: {max_err:.3e}")
    assert max_err < 1e-6, f"Error terlalu besar: {max_err}"

    for z_val in [-2.0, -1.0, 0.0, 1.0, 1.6448536269514722, 1.959963984540054, 2.0, 3.0]:
        p_np = phi_numpy(z_val)
        p_sp = stats.norm.cdf(z_val)
        print(f"z={z_val:+.4f} | numpy={p_np:.10f} | scipy={p_sp:.10f} | diff={abs(p_np - p_sp):.2e}")

    mu, sigma = 5.0, 1.25
    p_1sd = phi_numpy((6.25 - mu) / sigma) - phi_numpy((3.75 - mu) / sigma)
    p_2sd = phi_numpy((7.5 - mu) / sigma) - phi_numpy((2.5 - mu) / sigma)
    print(f"\nCek E2 -> +-1sd={p_1sd:.6f}, +-2sd={p_2sd:.6f}")

    lat = pd.read_csv("data/population.csv")["ingest_latency_ms"].to_numpy()
    means_30 = simulate_sampling_dist(lat, n=30, B=5000, seed=2025)
    pop_sd = lat.std(ddof=0)
    print(
        f"\nSimulator (n=30, B=5000): mean={means_30.mean():.3f} (pop {lat.mean():.3f}), "
        f"sim_se={means_30.std(ddof=0):.3f} (teori {pop_sd / np.sqrt(30):.3f})"
    )
    print("\nall checks passed.")