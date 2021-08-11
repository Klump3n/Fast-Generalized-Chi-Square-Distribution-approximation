#! /usr/bin/env python3
import numpy as np
from scipy.stats import ncx2
from matplotlib import pyplot as plt

import sys
sys.path.append("..")
import GenChi2 as GX2

if __name__ == "__main__":

    N = 1000

    mu = np.random.rand(N) * 1
    Sigma = np.identity(len(mu))
    A = np.identity(len(mu))

    ncK = len(mu)
    ncLambda = np.linalg.norm(mu)**2

    gx2 = GX2.GX2(mu, Sigma, A, d=1)
    dist = ncx2(ncK, ncLambda)

    mean, std = gx2.mean_std()

    ls = np.linspace(mean - 2 * std, mean + 2 * std, 101)

    plt.plot(ls, dist.cdf(ls), label="exact")
    plt.plot(ls, gx2.cdf(ls), label="GX2 d = 1", ls="dashed")

    plt.ylabel("cdf")
    plt.title("comparison of non central Chi square to HaProvostGChi2\n approximation for parameters where this can work")
    plt.legend(loc="best")
    plt.vlines(mean, 0, 1)
    plt.show()
