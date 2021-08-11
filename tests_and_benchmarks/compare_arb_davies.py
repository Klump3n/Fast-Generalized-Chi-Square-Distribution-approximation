#! /usr/bin/env python3
import numpy as np
from matplotlib import pyplot as plt

import sys
sys.path.append("..")
import GenChi2 as GX2


if __name__ == "__main__":
    NN = np.load("arb_acc_data/N.npy")

    for N in NN:
        # if not N == 3:
        #     continue

        mu = np.load("arb_acc_data/N_{}_mu.npy".format(N))
        Sigma = np.load("arb_acc_data/N_{}_Sigma.npy".format(N))
        A = np.load("arb_acc_data/N_{}_A.npy".format(N))
        # weights = np.load("arb_acc_data/N_{}_weights.npy".format(N))
        # noncentralities = np.load("arb_acc_data/N_{}_noncentralities.npy".format(N))

        print("N = {}".format(N))
        print("mu = {}".format(mu))
        print("Sigma = {}".format(Sigma))
        print("A = {}".format(A))

        imhof_t = np.load("arb_acc_data/N_{}_tvals.npy".format(N))
        imhof_data = np.load("arb_acc_data/N_{}_imhofvals.npy".format(N))

        ls = np.linspace(imhof_t[0], imhof_t[-1], 101)

        fig, ax = plt.subplots(4)

        plt.suptitle(
            "Ha/Provost approximation to Gen Chi2 with len(X) = {}".format(N)
        )

        for d in [1, 3, 5, 10]:
            gx2 = GX2.GX2(mu, Sigma, A, d=d)
            gx2_mean, gx2_std = gx2.mean_std()
            cdf = gx2.cdf(ls)
            ax[0].plot(ls, cdf, label="d = {}".format(d))
            ax[0].vlines(gx2_mean, 0, 1)
            ax[0].vlines([gx2_mean - gx2_std, gx2_mean + gx2_std], 0, 1, ls="dashed")
            # print("gx2 at mean value: {}".format(gx2.cdf(gx2_mean)))

        ax[0].set_ylabel("cdf")
        ax[0].plot(
            imhof_t,
            imhof_data,
            marker="+",
            ls="",
            label="Davies; RelTol = 1e-4",
        )
        ax[0].legend(loc="best")

        for d in [1, 3, 5, 10]:
            gx2 = GX2.GX2(mu, Sigma, A, d=d)
            pdf = gx2.pdf(ls)
            ax[1].plot(ls, pdf, label="d = {}".format(d))

        ax[1].set_ylabel("pdf")
        ax[0].legend(loc="best")

        ls = np.linspace(imhof_t[0], imhof_t[-1], 11)

        for d in [1, 3, 5, 10]:
            gx2 = GX2.GX2(mu, Sigma, A, d=d)
            cdf = gx2.cdf(ls)
            ax[2].plot(
                ls,
                np.abs(cdf - imhof_data),
                label="d = {}".format(d),
                marker="+",
                ls="",
            )
        ax[2].set_ylabel("abs. difference")
        ax[2].set_yscale("log")

        for d in [1, 3, 5, 10]:
            gx2 = GX2.GX2(mu, Sigma, A, d=d)
            cdf = gx2.cdf(ls)
            ax[3].plot(
                ls,
                np.abs(cdf - imhof_data) / imhof_data,
                label="d = {}".format(d),
                marker="+",
                ls="",
            )
        ax[3].set_ylabel("rel. difference")
        ax[3].set_yscale("log")

        plt.show()
