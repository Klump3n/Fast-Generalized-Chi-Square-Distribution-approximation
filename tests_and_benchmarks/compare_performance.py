#! /usr/bin/env python3
import time
import numpy as np

import sys
sys.path.append("..")
import GenChi2 as GX2

if __name__ == "__main__":

    d = 1

    print("costs of the Ha Provost Gen Chi 2 implementation for d = {}".format(d))

    # first instantiation to get things going
    N = 1
    mu = np.random.rand(N) * 3
    Sigma = np.diag(np.random.rand(N))
    A = np.random.rand(len(mu), len(mu))
    A = (A + A.T) / 2
    A = A.T @ np.diag(np.random.rand(len(mu))) @ A
    GX2.GX2(mu, Sigma, A, d=d)

    for N in [5, 50, 500]:
        print()
        print("{} dimensions".format(N))

        times = list()
        it = 0
        for _ in range(100):
            N = 50
            mu = np.random.rand(N)
            Sigma = np.diag(np.random.rand(N))

            A = np.random.rand(len(mu), len(mu))
            A = (A + A.T) / 2
            A = A.T @ np.diag(np.random.rand(len(mu))) @ A

            start = time.time()
            gx2 = GX2.GX2(mu, Sigma, A, d=d)
            times.append(time.time() - start)
            it += 1

        print("instantiating:\t{:.6f} s (across {} values)".format(np.mean(times), it))


        times = list()
        it = 0
        for _ in range(100):
            mu = np.random.rand(N)
            Sigma = np.diag(np.random.rand(N))

            A = np.random.rand(len(mu), len(mu))
            A = (A + A.T) / 2
            A = A.T @ np.diag(np.random.rand(len(mu))) @ A

            gx2 = GX2.GX2(mu, Sigma, A, d=d)

            for i in range(100):
                x = np.random.rand(100)
                start = time.time()
                gx2.pdf(x)
                times.append(time.time() - start)
                it += 1

        print("pdf eval:\t{:.6f} s (across {} values)".format(np.mean(times), it))


        times = list()
        it = 0
        for _ in range(100):
            mu = np.random.rand(N)
            Sigma = np.diag(np.random.rand(N))

            A = np.random.rand(len(mu), len(mu))
            A = (A + A.T) / 2
            A = A.T @ np.diag(np.random.rand(len(mu))) @ A

            gx2 = GX2.GX2(mu, Sigma, A, d=d)

            for i in range(100):
                x = np.random.rand(100)
                start = time.time()
                gx2.cdf(x)
                times.append(time.time() - start)
                it += 1

        print("cdf eval:\t{:.6f} s (across {} values)".format(np.mean(times), it))
