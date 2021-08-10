#! /usr/bin/env python3
import numpy as np
import matlab.engine


print("starting MATLAB interface...")
ENG = matlab.engine.start_matlab()
print("... done.\n")


def gx2_matlab(t, lambdas, deltas):
    """Call the generalized chi square distribution approximations in MATLAB."""
    t = matlab.double(t)

    ms = matlab.double(
        list(np.ones_like(lambdas))
    )  # each distribution has one dof
    lambdas = matlab.double(lambdas)
    deltas = matlab.double(deltas)

    # important! for matlab 0 is an int and 0.0 is a float, float is very
    # important here.
    s = 0.0
    c = 0.0

    print("calculating Davies approximation")
    imhof_res = ENG.gx2cdf_davies(
        t, lambdas, ms, deltas, s, c, "AbsTol", 0.0, "RelTol", 1e-4
    )

    # print("calculating Imhof approximation")
    # imhof_res = ENG.gx2cdf_imhof(
    #     t, lambdas, ms, deltas, c, "AbsTol", 0.0, "RelTol", 1e-4
    # )

    imhof_res = np.asarray(imhof_res[0])

    return imhof_res

def mean_std(lambdas, deltas):
    """Analytical from Wikipedia [1].

    [1] https://en.wikipedia.org/wiki/Generalized_chi-squared_distribution

    """
    mean = 0
    for lambda_m, delta_m in zip(lambdas, deltas):
        # mean += lambda_m * (1 + delta_m ** 2)  # 1 is for the dofs
        mean += lambda_m * (1 + delta_m)  # 1 is for the dofs

    var = 0
    for lambda_m, delta_m in zip(lambdas, deltas):
        # var += 2 * lambda_m ** 2 * (1 + 2 * delta_m ** 2)  # 1 is for the dofs
        var += 2 * lambda_m ** 2 * (1 + 2 * delta_m)  # 1 is for the dofs

    return mean, np.sqrt(var)

def prepare_plot(t, lambdas, sqrt_deltas):

    # two alternative approximations for the distribution
    imhof = gx2_matlab(t, lambdas, list(np.power(sqrt_deltas, 2)))
    return imhof

if __name__ == "__main__":

    NN = np.load("arb_acc_data/N.npy")
    import time
    for N in NN:
        print("creating data for N = {}".format(N))
        mu = np.load("arb_acc_data/N_{}_mu.npy".format(N))
        Sigma = np.load("arb_acc_data/N_{}_Sigma.npy".format(N))
        A = np.load("arb_acc_data/N_{}_A.npy".format(N))
        weights = np.load("arb_acc_data/N_{}_weights.npy".format(N))
        noncentralities = np.load("arb_acc_data/N_{}_noncentralities.npy".format(N))

        mean, std = mean_std(weights, noncentralities**2)

        # for the MATLAB interface make sure everything is a list
        weights = list(weights)
        noncentralities = list(noncentralities)

        t_exact = np.linspace(np.max([0.0, mean - 3 * std]), mean + 3 * std, 11)
        t_exact = [float(np.round(t_exact, 3)) for t_exact in t_exact]

        start = time.time()
        np.save("arb_acc_data/N_{}_tvals".format(N), t_exact)
        imhof = prepare_plot(t_exact, weights, noncentralities)
        np.save("arb_acc_data/N_{}_imhofvals".format(N), imhof)
        print("{} seconds".format(time.time() - start))
