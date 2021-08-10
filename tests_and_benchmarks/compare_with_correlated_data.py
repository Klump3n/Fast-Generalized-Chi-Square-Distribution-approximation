#! /usr/bin/env python3
import numpy as np
from matplotlib import pyplot as plt
from scipy.stats import ncx2

import sys
sys.path.append("..")
import GenChi2 as GX2

N = 100

mu = np.random.rand(N) * 2

A = np.random.rand(len(mu), len(mu)) * 2
A = (A + A.T) / 2
A = A.T @ np.diag(np.random.rand(len(mu))) @ A

A = np.identity(len(mu))

# A = np.diag(np.random.rand(N)) * 0.1

diag_term = np.diag(np.random.rand(N) * 2)
off_diag_term = (np.random.rand(N, N) - 0.5) * 1
for i in range(N):
    off_diag_term[i, i] = 0.0

for i in range(1, N):
    for j in range(i):
        off_diag_term[i, j] = 0.0

sigma_base = off_diag_term

rs = np.diag(np.random.rand(len(mu)))

logs = np.logspace(-2, -1, 5)
logs = [0, *logs]
for scaling in logs:
# for scaling in [0, 1e-5, 1e-3, 1e-1, 1]:

    off_diag_term = np.zeros_like(sigma_base)

    for i in range(N):
        for j in range(i+1, N):
            idxscaling = scaling / (j - i)**2
            off_diag_term[i, j] = idxscaling * sigma_base[i, j]

    off_diag_term = (off_diag_term + off_diag_term.T)

    Sigma = off_diag_term.T @ rs @ off_diag_term

    # sanitize
    for i in range(N):
        Sigma[i, i] = 0.0
    Sigma += diag_term

    gx2 = GX2.GX2(mu, Sigma, A, d=1)
    mean, std = gx2.mean_std()
    ls = np.linspace(mean - std, mean + std, 101)

    print(mean, std)

    print(2 * mean - 0.5 * std**2)
    print(- mean + 0.5 * std**2)

    cdf = gx2.cdf(ls)
    p = plt.plot(ls, cdf, label="d = {}".format(1))

    # c = p[0].get_color()
    # GX2 = hpgx2.HaPro_SC(mu, Sigma, A, d=3)
    # mean, std = GX2.mean_std()
    # ls = np.linspace(mean - 3 * std, mean + 3 * std, 101)
    # cdf = GX2.cdf(ls)
    # p = plt.plot(ls, cdf, label="d = {}".format(3), c=c, ls="dashed")

    print()

plt.show()
