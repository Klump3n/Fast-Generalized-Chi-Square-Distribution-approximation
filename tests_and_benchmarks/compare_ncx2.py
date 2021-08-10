#! /usr/bin/env python3
import numpy as np
from scipy.stats import ncx2
from matplotlib import pyplot as plt

import sys
sys.path.append("..")
import GenChi2 as GX2


def mean_std(lambdas, deltas):
    """Analytical from Wikipedia [1].

    [1] https://en.wikipedia.org/wiki/Generalized_chi-squared_distribution

    """
    mean = 0
    for lambda_m, delta_m in zip(lambdas, deltas):
        mean += lambda_m * (1 + delta_m)  # 1 is for the dofs

    var = 0
    for lambda_m, delta_m in zip(lambdas, deltas):
        var += 2 * lambda_m ** 2 * (1 + 2 * delta_m)  # 1 is for the dofs

    return mean, np.sqrt(var)


if __name__ == "__main__":

    N = 1000

    mu = np.random.rand(N) * 1
    Sigma = np.identity(len(mu))
    A = np.identity(len(mu))

    ncK = len(mu)
    ncLambda = np.sum(np.square(mu))

    # non hermitian because A @ sigma
    as_eigvals, as_eigvecs = np.linalg.eig(A @ Sigma)

    # sort the eigenvalues and vectors, largest eigenvalues first;
    # eigenvectors are unit length
    srtidx = np.argsort(as_eigvals)[::-1]
    as_eigvals = as_eigvals[srtidx]
    as_eigvecs = as_eigvecs[:, srtidx]

    P = as_eigvecs
    lambdas = as_eigvals

    s_eigvals, s_eigvecs = np.linalg.eig(Sigma)

    gamma = s_eigvals
    T = s_eigvecs
    inv_sigma_sqrt = T @ np.diag(np.sqrt(1 / gamma)) @ T.T

    b = P.T @ inv_sigma_sqrt @ mu

    weights = lambdas
    noncentralities = b

    mean, std = mean_std(weights, noncentralities**2)

    ls = np.linspace(mean - 2 * std, mean + 2 * std, 101)

    dist = ncx2(ncK, ncLambda)
    plt.plot(ls, dist.cdf(ls), label="exact")

    gx2 = GX2.GX2(mu, Sigma, A, d=1)
    plt.plot(ls, gx2.cdf(ls), label="HaProvostGChi2 d = 1", ls="dashed")

    plt.ylabel("cdf")
    plt.title("comparison of non central chi square to HaProvostGChi2\n approximation for parameters where this can work")
    plt.legend(loc="best")
    plt.vlines(mean, 0, 1)
    plt.show()
