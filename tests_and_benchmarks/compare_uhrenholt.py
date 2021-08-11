#! /usr/bin/env python3
import numpy as np
from scipy.stats import norm, ncx2
from matplotlib import pyplot as plt

import sys

sys.path.append("..")
import GenChi2 as GX2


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


def compare_gx2_uhrenholt(mu, mu_std, tvec, tvec_std):
    # for GX2
    means = mu - tvec
    Sigma = np.diag(mu_std ** 2)
    A = np.diag(1 / tvec_std ** 2)

    gx2 = GX2.GX2(means, Sigma, A, d=1)
    gx2_mean, gx2_std = gx2.mean_std()

    ls = np.linspace(
        np.max([0, gx2_mean - 2 * gx2_std]), gx2_mean + 2 * gx2_std, 101
    )

    # for Uhrenholt
    scale = len(means)
    gamma_sq = 1 / scale * np.sum(mu_std ** 2 / tvec_std ** 2)
    lamb = 1 / gamma_sq * np.sum((mu - tvec) ** 2 / tvec_std ** 2)
    K = len(means)

    uh_mean = gamma_sq * (K + lamb)
    uh_std = gamma_sq * np.sqrt(2 * (K + 2 * lamb))

    return (
        ls,
        gx2.cdf(ls),
        gx2_mean,
        gx2_std,
        calc_approx(ls / gamma_sq, K, lamb),
        uh_mean,
        uh_std,
        K,
        lamb,
        gamma_sq
    )


if __name__ == "__main__":

    scaling = 1 + np.random.rand() * 5
    print("mean and target vector scaling = {}".format(scaling))

    for K in [1, 3, 10, 30, 300]:

        print("degrees of freedom is {}".format(K))
        fig, ax = plt.subplots(2)

        mu = np.random.rand(K) * scaling
        tvec = np.random.rand(K) * scaling

        # case for unit uncertainties in both the GP and the measurement/target
        # vector
        sigma = np.ones(K)
        tunc = np.ones(K)
        (
            ls,
            gx2_cdf,
            gx2_mean,
            gx2_std,
            uh_cdf,
            uh_mean,
            uh_std,
            K,
            lamb,
            gamma_sq
        ) = compare_gx2_uhrenholt(mu, sigma, tvec, tunc)
        ax[0].set_ylabel("CDF for unit\nuncertainties")
        ax[0].plot(ls, gx2_cdf, label="GX2 CDF ({} DoF)".format(K))
        ax[0].plot(ls, uh_cdf, label="Uhrenholt CDF ({} DoF)".format(K))
        ax[0].plot(ls, norm(gx2_mean, gx2_std).cdf(ls), label="Gaussian CDF ({} DoF)".format(K))
        # ax[0].plot(ls, ncx2(K, lamb).cdf(ls/gamma_sq), label="NCX2 CDF ({} DoF)".format(K))
        ax[0].legend(loc="best")
        ax[0].set_title(
            r"Gen $\chi^2$: $\mu$ = {:.3f}, $\sigma$ = {:.3f}".format(gx2_mean, gx2_std)
            + "\n"
            + r"Uhrenholt: $\mu$ = {:.3f}, $\sigma$ = {:.3f}".format(
                uh_mean, uh_std
            )
        )
        ax[0].vlines(gx2_mean, 0, 1)
        ax[0].vlines([gx2_mean - gx2_std, gx2_mean + gx2_std], 0, 1, ls="dashed")

        # print(K + lamb, np.sqrt(2 * (K + 2 * lamb)))
        # print(gamma_sq * (K + lamb), gamma_sq * np.sqrt(2 * (K + 2 * lamb)))
        # print(gamma_sq * (K + lamb), np.sqrt(gamma_sq * 2 * (K + 2 * lamb)))

        # randomly weighted case; this scales well for small K, for large K the
        # stdev is really heavily underestimated
        sigma = np.random.normal(size=K)
        tunc = np.random.normal(size=K)
        (
            ls,
            gx2_cdf,
            gx2_mean,
            gx2_std,
            uh_cdf,
            uh_mean,
            uh_std,
            K,
            lamb,
            gamma_sq
        ) = compare_gx2_uhrenholt(mu, sigma, tvec, tunc)
        ax[1].set_ylabel("CDF for random\nnormal uncertainties")
        ax[1].plot(ls, gx2_cdf, label="GX2 CDF ({} DoF)".format(K))
        ax[1].plot(ls, uh_cdf, label="Uhrenholt CDF ({} DoF)".format(K))
        ax[1].plot(ls, norm(gx2_mean, gx2_std).cdf(ls), label="Gaussian CDF ({} DoF)".format(K))
        # ax[1].plot(ls, ncx2(K, lamb).cdf(ls/gamma_sq), label="NCX2 CDF ({} DoF)".format(K))
        ax[1].legend(loc="best")
        ax[1].set_title(
            r"Gen $\chi^2$: $\mu$ = {:.3f}, $\sigma$ = {:.3f}".format(gx2_mean, gx2_std)
            + "\n"
            + r"Uhrenholt: $\mu$ = {:.3f}, $\sigma$ = {:.3f}".format(
                uh_mean, uh_std
            )
        )

        # print(K + lamb, np.sqrt(2 * (K + 2 * lamb)))
        # print(gamma_sq * (K + lamb), gamma_sq * np.sqrt(2 * (K + 2 * lamb)))
        # print(gamma_sq * (K + lamb), np.sqrt(gamma_sq * 2 * (K + 2 * lamb)))

        # mean = gamma_sq * (K + lamb)
        # std = gamma_sq * np.sqrt(2 * (K + 2 * lamb))

        ax[1].vlines(uh_mean, 0, 1)
        ax[1].vlines([uh_mean - uh_std, uh_mean + uh_std], 0, 1, ls="dashed")
        plt.tight_layout()
        plt.show()
