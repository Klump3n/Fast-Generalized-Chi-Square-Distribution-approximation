#! /usr/bin/env python3
"""Implements an approximation for linear combinations of (non-central)
chi-square random variables, following [1].

This implementation is valid for quadratic forms Q = X'AX with A symmetric and
all eigenvalues of A >= 0. The general case for an indefinite symmetric real
matrix A is not as trivial, and the Gamma functions that appear in the
equations are wildly unstable. The situation can be improved slightly by
factoring out all integers and then crossing out duplicates, but still... I
have not been able to verify the results I found in example 2.

[1] Ha, Hyung-Tae, and Serge B. Provost. "An accurate approximation to the
distribution of a linear combination of non-central chi-square random
variables." REVSTAT–Statistical Journal 11.3 (2013): 231-254.

"""
import numpy as np
from scipy.special import factorial, gamma, gammaincc, gammaln
from scipy.integrate import quad
from scipy.optimize import root


class GX2:
    """Implements the special case for symmetric A with all eigenvalues >= 0."""

    def __init__(self, means, Sigma, A, d=1):
        """d is the approximation of infinity for the infinite series summation; d=1 is
        coarse but already pretty ok...

        """
        # make sure we use this only on positive definite symmetric matrices.
        # for the general case of indefinite matrices A we have to implement
        # the rest of the paper. this is not trivial... gamma functions are
        # kind of mean
        np.testing.assert_allclose(A, A.T, rtol=1e-10)

        self._d = int(d)

        s_eigvals, s_eigvecs = np.linalg.eigh(Sigma)

        inv_sigma_sqrt = (
            s_eigvecs @ np.diag(np.sqrt(1 / s_eigvals)) @ s_eigvecs.T
        )

        sigma_sqrt = s_eigvecs @ np.diag(np.sqrt(s_eigvals)) @ s_eigvecs.T

        # Use the symmetric matrix Sigma^{1/2} A Sigma^{1/2} to get orthonormal
        # eigenvectors as required by the paper (Eq. 2.1/2.2).
        sym_mat = sigma_sqrt @ A @ sigma_sqrt
        as_eigvals, as_eigvecs = np.linalg.eigh(sym_mat)

        # inverse the ordering, largest eigenvalues first; eigenvectors are
        # unit length
        srtidx = np.argsort(as_eigvals)[::-1]
        as_eigvals = as_eigvals[srtidx]
        as_eigvecs = as_eigvecs[:, srtidx]

        self._b = as_eigvecs.T @ inv_sigma_sqrt @ means

        self._A1_eigvals = as_eigvals

        A1 = np.diag(as_eigvals)

        self._GX2_mom = GX2_mom_cum(
            self._b, A1, Sigma=None, A_eigvals=self._A1_eigvals
        )

        self._moments_cache = dict()

        moments = list()
        for i in range(3):
            self._moments_cache[i] = self._GX2_mom.moments(i)

        self._beta = (
            self._moments_cache[2] / self._moments_cache[1]
            - self._moments_cache[1]
        )
        self._nu = (
            self._moments_cache[1] ** 2
            / (self._moments_cache[2] - self._moments_cache[1] ** 2)
            - 1
        )

        # Precompute factorials and gamma values up to order d for reuse.
        self._factorials = [factorial(i) for i in range(self._d + 1)]
        self._log_factorials = [gammaln(i + 1) for i in range(self._d + 1)]
        # Gamma-related values can be unstable; keep differences in log-space.
        base_log_gamma = gammaln(self._nu + 1)
        self._gamma_factorization = [
            np.exp(
                np.clip(gammaln(self._nu + i + 1) - base_log_gamma, -700, 700)
            )
            for i in range(self._d + 1)
        ]

        # Cache for derived polynomial coefficients/moments.
        self._mu_X_cache = dict()
        self._eta_cache = dict()
        self._delta_cache = dict()
        self._xi_cache = dict()
        self._laguerre_coeffs = dict()
        self._pdf_prefactor = (
            1
            / self._beta
            * np.exp(np.clip(-self._nu * np.log(self._beta), -700, 700))
        )

    def mean_std(self):
        """Returns the expectation value and standard deviation of the
        distribution.

        Analytical from Wikipedia [1].

        [1] https://en.wikipedia.org/wiki/Generalized_chi-squared_distribution

        """
        mean = 0
        for lambda_m, b_m in zip(self._A1_eigvals, self._b):
            mean += lambda_m * (1 + b_m ** 2)  # 1 is for the dofs

        var = 0
        for lambda_m, b_m in zip(self._A1_eigvals, self._b):
            var += 2 * lambda_m ** 2 * (1 + 2 * b_m ** 2)  # 1 is for the dofs

        return mean, np.sqrt(var)

    def _d_i_k_nu_nogamma(self, i, k):
        """gamma function is factored out"""
        out = 1
        out *= (-1) ** (i - k)
        for t in range(1, i + 2):
            out *= self._nu + i + 1 - t
        for t in range(1, k + 2):
            out /= self._nu + k + 1 - t
        out /= self._factorials[i - k]
        out /= self._factorials[k]
        return out

    def _L_i_nu(self, x, i):
        """This is ALMOST, but NOT quite, the generalized Laguerre polynomial."""
        try:
            coeffs = self._laguerre_coeffs[i]
        except KeyError:
            coeffs = [self._d_i_k_nu_nogamma(i, k) for k in range(i + 1)]
            self._laguerre_coeffs[i] = coeffs
        # Horner-like evaluation for stability
        out = 0
        for c in reversed(coeffs):
            out = out * x + c
        return out

    def _mu_X(self, k):
        try:
            return self._mu_X_cache[k]
        except KeyError:
            try:
                raw_mom = self._moments_cache[k]
            except KeyError:
                raw_mom = self._GX2_mom.moments(k)
                self._moments_cache[k] = raw_mom
            mom = raw_mom / self._beta ** k
            self._mu_X_cache[k] = mom
            return mom

    def _delta_j_nu(self, j):
        try:
            return self._delta_cache[j]
        except KeyError:
            out = 0
            for k in range(j + 1):
                mu = self._mu_X(j - k)
                if mu <= 0:
                    continue
                sign = (-1) ** k  # should no longer be necessary?
                log_top = self._log_factorials[j] + np.log(mu)
                log_bottom = (
                    self._log_factorials[k]
                    + self._log_factorials[j - k]
                    + gammaln(self._nu + j - k + 1)
                )
                out += sign * np.exp(log_top - log_bottom)
            self._delta_cache[j] = out
            return out

    def _eta_i_nu(self, i):
        try:
            return self._eta_cache[i]
        except KeyError:
            factor = np.exp(
                np.clip(
                    self._log_factorials[i] - gammaln(self._nu + i + 1),
                    -700,
                    700,
                )
            )
            out = 0
            for k in range(i + 1):
                out += self._d_i_k_nu_nogamma(i, k) * self._mu_X(k)
            out *= factor
            self._eta_cache[i] = out
            return out

    def _xi_nu_k(self, k):
        try:
            return self._xi_cache[k]
        except KeyError:
            if k == 0:
                out = 1
                rng = range(2, self._d + 1)
            elif k == 1:
                out = 0
                rng = range(2, self._d + 1)
            else:
                out = 0
                rng = range(k, self._d + 1)

            for i in rng:
                tmp = 1
                tmp *= self._eta_i_nu(i)
                tmp *= self._d_i_k_nu_nogamma(i, k)
                out += tmp
            self._xi_cache[k] = out
            return out

    def pdf(self, y):
        """Approximate probability density function (PDF) for the quadratic form.

        The PDF is a little but unstable for large numbers.

        """
        factor = self._pdf_prefactor * np.float_power(y, self._nu) * np.exp(
            -y / self._beta
        )
        out = 0
        for j in range(self._d + 1):
            tmp = 1
            tmp *= self._delta_j_nu(j)
            tmp *= self._L_i_nu(y / self._beta, j)
            out += tmp
        return factor * out

    def cdf(self, y):
        """Approximate cumulative density function (CDF) for the quadratic form.

        """
        out = 0
        for i in range(self._d + 1):

            # the incomplete gamma function is implemented different to what eq
            # 3.13 expects, so there is a small difference in the code
            out += (
                self._xi_nu_k(i)
                * self._gamma_factorization[i]
                * (1 - gammaincc(self._nu + i + 1, y / self._beta))
            )
        return out

    def EI(self, dmin):
        """Calculates the expected improvement of the distribution for a given
        dmin.

        """
        res = quad(self.cdf, 0, dmin)  # quad is better than quadrature
        return res[0]

    def _quantile_helper_func(self, x, Q):
        return self.cdf(x) - Q

    def quantile(self, Q):
        """Quantile function for the distribution.

        """
        # initial value using the expectation of the distribution
        mean = 0
        for lambda_m, b_m in zip(self._A1_eigvals, self._b):
            mean += lambda_m * (1 + b_m ** 2)  # 1 is for the dofs

        x0 = mean
        sol = root(self._quantile_helper_func, x0, args=Q)

        return sol["x"][0]

    def LCB(self, Q):
        """Lower confidence bound. MAXIMIZE this.

        """
        return -1 * self.quantile(Q)


class GX2_mom_cum:
    """Moments and cumulants of a special case of the generalized chi square (GX2)
    distribution.

    We consider the quadratic form Q = X.T @ A @ X, where X is a vector of
    Gaussian random variables,

    X \\tilde \\mathcal{N} (\\vec{mu}, Sigma),

    with \vec{mu} a vector of means of the random variables and Sigma the
    corresponding covariance matrix. Further, A is a weight matrix for the
    quadratic form. This class calculates the moments and cumulants of this
    quadratic form.

    Args:
      mu: vector of means of the Gaussian random variables
      A: weight matrix of the quadratic form
      Sigma: covariance matrix of the Gaussian random variables, optional. If
             not provided we will assume the appropriate identity matrix.
      A_eigvals: eigenvalues of the matrix A. If not provided this will be
                 calculated.

    """

    def __init__(self, mu, A, Sigma=None, A_eigvals=None):
        self._mu = np.asarray(mu)
        self._A = np.asarray(A)

        if Sigma is None:
            self._Sigma = np.identity(len(mu))
        else:
            self._Sigma = np.asarray(Sigma)

        if A_eigvals is None:
            if Sigma is None:
                # Sigma = I so AΣ = A; use symmetric eigvals when applicable
                if np.allclose(A, A.T, rtol=1e-10):
                    self._A_eigvals = np.linalg.eigvalsh(self._A)
                else:
                    self._A_eigvals = np.linalg.eigvals(self._A)
            else:
                # general case: eigenvalues of AΣ drive cumulants (Eq. 2.4)
                self._A_eigvals = np.linalg.eigvals(self._A @ self._Sigma)
        else:
            self._A_eigvals = np.asarray(A_eigvals)

        # calculating the matrix power is a rather expensive operation,
        # therefore we cache the results and reuse them later
        self._matrix_power_cache = dict()

        self._Amu = self._A @ self._mu
        self._AS = self._A @ self._Sigma

    def cumulants(self, s):
        """Cumulants for a the quadratic form, as given in [1].

        """
        # try to get the cached value or create it
        try:
            mp_cache_value = self._matrix_power_cache[s]
        except KeyError:
            mp_cache_value = np.linalg.matrix_power(self._AS, s - 1)
            self._matrix_power_cache[s] = mp_cache_value

        out = 1
        out *= 2 ** (s - 1)
        out *= factorial(s)
        out *= (
            np.sum(self._A_eigvals ** s) / s
            + self._mu.T @ mp_cache_value @ self._Amu
        )
        return out

    def moments(self, h):
        """Moments for a the quadratic form, as given in [1].

        """
        if h == 0:
            return 1.0

        out = 0
        for i in range(h):
            out += (
                factorial(h - 1)
                / (factorial(h - 1 - i) * factorial(i))
                * self.cumulants(h - i)
                * self.moments(i)
            )
        return out


if __name__ == "__main__":

    from matplotlib import pyplot as plt

    # from scipy.stats import ncx2

    # mu = [1, 2, 3]
    # variances = [1, 1, 1]
    # Sigma = np.diag(variances)
    # A = np.identity(len(mu))

    # ncK = len(mu)
    # ncLambda = np.sum(np.square(mu))

    # mc = GX2_mom_cum(mu, Sigma, A)
    # moms = list()
    # for i in range(3):
    #     moms.append(mc.moments(i))

    # print(
    #     "testing moments against non central chi square moments for simple case"
    # )
    # assert moms == [1.0, 17.0, 351.0]
    # print("GX2_mom_cum(mu, Sigma, A) checks out, moments = {}".format(moms))

    print("generating random dataset")

    N = 100
    mu = np.random.rand(N) * 2  # large numbers make the PDF unstable, CDF
    # seems unaffected
    Sigma = np.diag(np.random.rand(N))

    A = np.random.rand(len(mu), len(mu))
    A = (A + A.T) / 2
    A = A.T @ np.diag(np.random.rand(len(mu))) @ A  # A is now real symmetric
    # and positive definite

    fig, ax = plt.subplots(2)

    gx2 = GX2(mu, Sigma, A, d=1)
    mean, std = gx2.mean_std()

    print("EI at mean = {}".format(gx2.EI(mean)))
    print("LCB at 0.001 quantile = {}".format(gx2.LCB(0.001)))

    ls = np.linspace(np.max([0.0, mean - 3 * std]), mean + 3 * std, 101)

    for i in range(1, 11, 2):
        gx2 = GX2(mu, Sigma, A, d=i)
        mean, std = gx2.mean_std()

        pdf = gx2.pdf(ls)
        ax[0].plot(ls, pdf, label="approx d = {}".format(i))

        cdf = gx2.cdf(ls)
        ax[1].plot(ls, cdf, label="approx d = {}".format(i))

    ax[0].legend(loc="best")
    ax[0].set_title("pdf")

    ax[1].vlines([mean - std, mean + std], 0, 1, ls="dashed")
    ax[1].vlines(mean, 0, 1)
    ax[1].legend(loc="best")
    ax[1].set_title("cdf")

    plt.tight_layout()
    plt.show()
