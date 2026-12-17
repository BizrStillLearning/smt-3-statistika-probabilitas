import numpy as np
from itertools import product

pop = np.array([2, 4, 4, 6, 14])
assert len(pop) <= 6, "Ukuran populasi harus N <= 6"

N = len(pop)
mu = pop.mean()
sigma2 = ((pop - mu) ** 2).mean()

pairs = list(product(pop, repeat=2))
xbars = np.array([(a + b) / 2 for a, b in pairs])

print(f"populasi = {pop.tolist()} (N={N}, total pasangan={len(pairs)})")
print(f"mu = {mu:.4f} | sigma^2 = {sigma2:.4f}")
print(f"E[Xbar]   = {xbars.mean():.4f} (harus = {mu:.4f})")
print(f"Var(Xbar) = {xbars.var():.4f} (harus sigma^2/2 = {sigma2 / 2:.4f})")

assert np.isclose(xbars.mean(), mu)
assert np.isclose(xbars.var(), sigma2 / 2)

grid = xbars.reshape(N, N)
print(f"\nGrid {N}x{N} dari Xbar = (a + b) / 2:")
print("      " + "  ".join(f"{v:>5}" for v in pop))
for a, row in zip(pop, grid):
    print(f"a={a:>3} " + "  ".join(f"{v:>5.1f}" for v in row))

print("\nall checks passed.")