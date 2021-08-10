#! /usr/bin/env python3
import numpy as np
from scipy.stats import norm, ncx2
from matplotlib import pyplot as plt

import sys
sys.path.append("..")
import GenChi2 as GX2


print("THIS DOES NOT WORK YET")

def calc_approx(t, K, lamb):
    """Approximation according to Uhrenholt (or rather M. Sankaran).

    Approximate the non-central Chi square CDF by a Gaussian CDF.

    """
    r1 = K + lamb
    r2 = 2 * (K + 2 * lamb)
    r3 = 8 * (K + 3 * lamb)

    h = 1 - r1 * r3 / (3 * r2 ** 2)

    z = (t / (K + lamb)) ** h

    mean = (
        1
        + h * (h - 1) * r2 / (2 * r1 ** 2)
        - h * (h - 1) * (2 - h) * (1 - 3 * h) * r2 ** 2 / (8 * r1 ** 4)
    )

    std = (
        h * np.sqrt(r2) / r1 * (1 - (1 - h) * (1 - 3 * h) / (4 * r1 ** 2) * r2)
    )

    gauss = norm(mean, std)
    res = gauss.cdf(z)
    return res


if __name__ == "__main__":

    N = 3

    m = 1.56
    b = 3.2

    tvec = list()
    tunc = list()
    mu = list()
    sigma = list()

    xr = np.arange(N)
    for i in xr:
        unc_i = np.random.rand() * 2
        vec_i = m * i + b + np.random.normal(unc_i)
        tunc.append(unc_i)
        tvec.append(vec_i)

        sigma_i = np.random.rand() * 3
        mu_i = m * i + b + np.random.normal(sigma_i)
        mu.append(mu_i)
        sigma.append(sigma_i)

    tvec = np.asarray(tvec)
    tunc = np.asarray(tunc)
    mu = np.asarray(mu)
    sigma = np.asarray(sigma)


    # plt.errorbar(xr, tvec, tunc)
    # plt.errorbar(xr, mu, sigma)
    # plt.show()


    muy = mu - tvec
    Sigma = np.diag(sigma**2)
    A = np.diag(tunc**-2)



    # print("simple unity case")

    # # mu = (np.random.rand(N) - 0.5) * 20
    # sigma_sq = np.ones(N)
    # Sigma = np.diag(sigma_sq)
    # eta_sq = np.ones(N)
    # A = np.diag(1 / eta_sq)

    # scale = len(muy)

    # gamma_sq = 1 / scale * np.sum(sigma_sq / eta_sq)
    # lamb = 1 / gamma_sq * np.sum(muy**2 / eta_sq)
    # K = len(mu)

    # gx2 = hpgx2.HaPro_SC(muy, Sigma, A)
    # mean, std = gx2.mean_std()
    # print(mean, std)

    # ls = np.linspace(0, 2 * mean, 101)

    # plt.plot(ls, gx2.cdf(ls), label="GX2")
    # plt.plot(ls, calc_approx(ls, K, lamb), label="Uhrenholt approx")
    # plt.plot(ls, ncx2.cdf(ls, K, lamb), label="Exact NCX2")
    # plt.legend(loc="best")
    # plt.show()


    print("full weighted case")

    gx2 = hpgx2.HaPro_SC(muy, Sigma, A)
    mean, std = gx2.mean_std()
    print(mean, std)

    ls = np.linspace(0, 2 * mean, 101)

    plt.plot(ls, gx2.cdf(ls), label="GX2")

    scale = len(muy)

    gamma_sq = 1 / scale * np.sum(sigma**-2 / tunc**-2)
    lamb = 1 / gamma_sq * np.sum(muy**2 / tunc**2)
    K = len(muy)


    plt.plot(ls, calc_approx(ls, K, lamb), label="Uhrenholt approx")
    plt.legend(loc="best")
    plt.show()
