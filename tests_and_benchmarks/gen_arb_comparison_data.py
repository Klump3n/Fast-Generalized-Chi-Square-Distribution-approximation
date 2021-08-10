#! /usr/bin/env python3
import numpy as np

if __name__ == "__main__":

    mu_scale = 10
    var_scale = 2
    A_scale = 3

    NN = [3, 5, 9]

    np.save("arb_acc_data/N", NN)

    for N in NN:
        mu = (np.random.rand(N)) * mu_scale

        # diag_term = np.diag(np.random.rand(N) * 2)
        # off_diag_term = (np.random.rand(N, N) - 0.5) * 1
        # for i in range(N):
        #     off_diag_term[i, i] = 0.0

        # for i in range(1, N):
        #     for j in range(i):
        #         off_diag_term[i, j] = 0.0

        # sigma_base = off_diag_term

        # off_diag_term = np.zeros_like(sigma_base)

        # rs = np.diag(np.random.rand(len(mu)))

        # scaling = 1e-1

        # for i in range(N):
        #     for j in range(i+1, N):
        #         idxscaling = scaling / (j - i)**2
        #         off_diag_term[i, j] = idxscaling * sigma_base[i, j]

        # off_diag_term = (off_diag_term + off_diag_term.T)

        # Sigma = off_diag_term.T @ rs @ off_diag_term

        # # sanitize
        # for i in range(N):
        #     Sigma[i, i] = 0.0
        # Sigma += diag_term

        Sigma = np.random.rand(len(mu), len(mu)) * var_scale
        Sigma = (Sigma + Sigma.T) / 2
        Sigma = Sigma.T @ np.diag(np.random.rand(len(mu))) @ Sigma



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

        np.save("arb_acc_data/N_{}_mu".format(N), mu)
        np.save("arb_acc_data/N_{}_Sigma".format(N), Sigma)
        np.save("arb_acc_data/N_{}_A".format(N), A)
        np.save("arb_acc_data/N_{}_weights".format(N), weights)
        np.save("arb_acc_data/N_{}_noncentralities".format(N), noncentralities)
