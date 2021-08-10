#! /usr/bin/env python3
import numpy as np

if __name__ == "__main__":

    mu_scale = 10
    var_scale = 2
    A_scale = 3

    NN = np.logspace(0, 2.7, 7, dtype=int)

    np.save("acc_data/N", NN)

    for N in NN:
        mu = (np.random.rand(N)) * mu_scale
        variances = np.random.rand(N) * var_scale
        Sigma = np.diag(variances)

        # A = np.identity(len(mu))

        A = np.random.rand(len(mu), len(mu)) * A_scale
        A = (A + A.T) / 2
        A = A.T @ np.diag(np.random.rand(len(mu))) @ A

        np.testing.assert_allclose(A, A.T, rtol=1e-10)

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

        np.save("acc_data/N_{}_mu".format(N), mu)
        np.save("acc_data/N_{}_Sigma".format(N), Sigma)
        np.save("acc_data/N_{}_A".format(N), A)
        np.save("acc_data/N_{}_weights".format(N), weights)
        np.save("acc_data/N_{}_noncentralities".format(N), noncentralities)
