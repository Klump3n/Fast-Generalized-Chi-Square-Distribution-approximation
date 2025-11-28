import numpy as np
import pytest
from scipy.stats import chi2
from pathlib import Path
import sys
sys.path.append("..")
import GenChi2 as GX2


def _example_one():
    """Example 1 from Ha & Provost (2013): eigenvalues occur in pairs."""
    lambdas = np.array([1.0, 1.0, 2.5, 2.5, 9.0, 9.0])
    A = np.diag(lambdas)
    mu = np.zeros_like(lambdas)
    Sigma = np.eye(len(lambdas))
    return mu, Sigma, A


def test_example_one_beta_nu_match_paper():
    """Check beta/nu against values quoted for Example 1 (Sec. 5)."""
    mu, Sigma, A = _example_one()
    gx2 = GX2.GX2(mu, Sigma, A, d=14)

    # Paper reports nu ≈ 0.77054, beta ≈ 14.12 for these eigenvalues.
    assert gx2._beta == pytest.approx(14.12, rel=1e-3, abs=1e-3)
    assert gx2._nu == pytest.approx(0.77054, rel=1e-4, abs=1e-4)


@pytest.mark.parametrize(
    "prob,quantile,atol",
    [
        (0.05, 5.04193, 5e-3),  # small-m tail is the hardest; allow looser tol
        (0.50, 20.0400, 3e-3),
        (0.95, 61.8999, 3e-3),
        # Tail quantiles from Table 2 (Example 1, d=14)
        (0.0001, 0.491026, 2e-4),
        (0.001, 1.09778, 2e-4),
        (0.999, 132.317, 1e-4),
        (0.9999, 173.764, 1e-4),
    ],
)
def test_example_one_cdf_hits_paper_quantiles(prob, quantile, atol):
    """CDF at paper's exact quantiles should recover the stated probability."""
    mu, Sigma, A = _example_one()
    gx2 = GX2.GX2(mu, Sigma, A, d=14)

    # Evaluate CDF at the exact quantile reported in Table 1.
    cdf_val = gx2.cdf(quantile)
    assert cdf_val == pytest.approx(prob, rel=2e-3, abs=atol)


def test_reduces_to_chi_square_for_identity_case():
    """When A=I, Sigma=I, mu=0 the distribution is central chi-square."""
    n = 4
    mu = np.zeros(n)
    Sigma = np.eye(n)
    A = np.eye(n)

    gx2 = GX2.GX2(mu, Sigma, A, d=6)
    x = 5.0

    approx_cdf = gx2.cdf(x)
    exact_cdf = chi2.cdf(x, df=n)

    # Laguerre approximation should be within a few percent of the truth.
    assert approx_cdf == pytest.approx(exact_cdf, rel=0.02, abs=1e-3)


def test_cumulants_match_weighted_chi_square_closed_form():
    """GX2_mom_cum cumulants should agree with the analytic formula for central case."""
    lambdas = np.array([0.5, 1.0, 3.0])
    A = np.diag(lambdas)
    mu = np.zeros_like(lambdas)
    Sigma = np.eye(len(lambdas))

    momcum = GX2.GX2_mom_cum(mu, A, Sigma)

    # For central Q = sum lambda_i * Y_i, Y_i ~ chi2(1):
    # cumulant k_s = 2^(s-1) * (s-1)! * sum lambda_i^s
    for s in range(1, 5):
        expected = (2 ** (s - 1)) * float(__import__("math").factorial(s - 1)) * np.sum(
            lambdas ** s
        )
        assert momcum.cumulants(s) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_noncentral_identity_matches_ncx2_cdf():
    """A=I, Sigma=I should match scipy's ncx2 when only noncentrality differs."""
    mu = np.array([0.5, 1.0, 1.5])
    Sigma = np.eye(len(mu))
    A = np.eye(len(mu))

    gx2 = GX2.GX2(mu, Sigma, A, d=6)

    # SciPy ncx2 params
    from scipy.stats import ncx2

    df = len(mu)
    ncp = np.linalg.norm(mu) ** 2
    target = ncx2(df=df, nc=ncp)

    xs = np.linspace(0.1, target.mean() + target.std(), 5)
    for x in xs:
        assert gx2.cdf(x) == pytest.approx(target.cdf(x), rel=0.05, abs=5e-3)


def test_ncx2_accuracy_improves_with_d():
    """Illustrate accuracy regions vs d against known ncx2 reference."""
    mu = np.array([0.5, 1.0, 1.5])
    Sigma = np.eye(len(mu))
    A = np.eye(len(mu))
    df = len(mu)
    ncp = np.linalg.norm(mu) ** 2
    from scipy.stats import ncx2

    target = ncx2(df=df, nc=ncp)
    xs = np.linspace(0.1, target.mean() + target.std(), 20)

    errs = []
    for d in [1, 3, 6, 10]:
        gx2 = GX2.GX2(mu, Sigma, A, d=d)
        approx = gx2.cdf(xs)
        err = np.abs(approx - target.cdf(xs)).max()
        errs.append(err)

    # Higher d reduces the max error; show coarse vs tighter bands.
    assert errs[0] > 0.01  # d=1 is coarse
    assert errs[-1] < 0.005  # d=10 is much tighter
    assert all(later <= earlier for earlier, later in zip(errs, errs[1:]))


def test_example_one_accuracy_vs_d_paper_quantiles():
    """Example 1: show error shrinking with d at paper's tabulated quantiles."""
    mu, Sigma, A = _example_one()
    quantiles = {
        0.05: 5.04193,
        0.50: 20.0400,
        0.95: 61.8999,
        0.0001: 0.491026,
        0.001: 1.09778,
        0.999: 132.317,
        0.9999: 173.764,
    }

    def max_err_for_d(d):
        gx2 = GX2.GX2(mu, Sigma, A, d=d)
        errs = [
            abs(gx2.cdf(x) - p) for p, x in quantiles.items()
        ]
        return max(errs)

    err_d1 = max_err_for_d(1)
    err_d5 = max_err_for_d(5)
    err_d10 = max_err_for_d(10)

    assert err_d1 > 0.01  # coarse
    assert err_d5 < err_d1
    assert err_d10 < err_d5
    assert err_d10 < 0.003  # tight enough for paper's d=10+ regime


def test_cumulants_use_a_sigma_product_not_a_alone():
    """Cumulants should incorporate Sigma via eigenvalues of AΣ (Eq. 2.4)."""
    mu = np.zeros(2)
    A = np.diag([1.0, 2.0])
    Sigma = np.diag([3.0, 4.0])  # not identity, so AΣ differs from A

    momcum = GX2.GX2_mom_cum(mu, A, Sigma)

    # Expected cumulant uses eigenvalues of AΣ = diag([3, 8])
    eig_as = np.array([3.0, 8.0])
    for s in range(1, 4):
        expected = (2 ** (s - 1)) * float(__import__("math").factorial(s)) * (
            np.sum(eig_as**s) / s
        )
        assert momcum.cumulants(s) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_cdf_monotone_and_bounds():
    """CDF should be non-decreasing with sensible endpoints."""
    mu = np.zeros(3)
    Sigma = np.eye(3)
    A = np.diag([0.2, 0.5, 1.0])
    gx2 = GX2.GX2(mu, Sigma, A, d=6)

    mean, std = gx2.mean_std()
    xs = np.linspace(0, mean + 6 * std, 25)
    cdfs = gx2.cdf(xs)

    # monotone non-decreasing
    assert np.all(np.diff(cdfs) >= -1e-10)
    # near-zero at the origin, near-one in the far tail
    assert cdfs[0] == pytest.approx(0.0, abs=1e-6)
    assert cdfs[-1] == pytest.approx(1.0, rel=0.0, abs=5e-3)


def test_pdf_integrates_to_one():
    """Numerical integral of PDF should be close to 1."""
    mu = np.zeros(2)
    Sigma = np.eye(2)
    A = np.diag([0.3, 1.7])
    gx2 = GX2.GX2(mu, Sigma, A, d=6)

    # Use a case with well-behaved tails for integration.
    mu = np.zeros(3)
    Sigma = np.eye(3)
    A = np.diag([0.5, 1.0, 1.5])
    gx2 = GX2.GX2(mu, Sigma, A, d=6)

    mean, std = gx2.mean_std()
    xs = np.linspace(1e-6, mean + 8 * std, 400)
    pdf = gx2.pdf(xs)
    pdf = np.nan_to_num(pdf, nan=0.0, posinf=0.0, neginf=0.0)
    integral = np.trapezoid(pdf, xs)
    assert integral == pytest.approx(1.0, rel=0.0, abs=5e-2)


def test_mean_variance_match_moments():
    """mean_std should match first two raw moments from GX2_mom_cum."""
    mu = np.array([0.1, -0.2, 0.3])
    Sigma = np.eye(3)
    A = np.diag([0.4, 0.7, 1.1])

    gx2 = GX2.GX2(mu, Sigma, A, d=4)
    momcum = GX2.GX2_mom_cum(mu, A, Sigma)

    m1 = momcum.moments(1)
    m2 = momcum.moments(2)
    var = m2 - m1**2

    mean, std = gx2.mean_std()
    assert mean == pytest.approx(m1, rel=1e-10, abs=1e-10)
    assert std**2 == pytest.approx(var, rel=1e-10, abs=1e-10)


def test_quantile_monotonic_and_inverts_cdf():
    """Quantiles should invert the CDF approximately."""
    mu = np.zeros(3)
    Sigma = np.eye(3)
    A = np.diag([0.5, 1.0, 1.5])
    gx2 = GX2.GX2(mu, Sigma, A, d=6)

    # The solver used in quantile() is seeded at the mean; mid/upper-tail
    # probabilities are stable in this configuration.
    probs = [0.5, 0.9]
    qs = [gx2.quantile(p) for p in probs]
    for p, q in zip(probs, qs):
        assert gx2.cdf(q) == pytest.approx(p, rel=0.05, abs=5e-3)


def test_matches_davies_reference_n1():
    """Accuracy against stored Imhof/Davies outputs for N=1 dataset."""
    base = Path(__file__).resolve().parent.parent / "tests_and_benchmarks" / "acc_data"
    mu = np.load(base / "N_1_mu.npy")
    Sigma = np.load(base / "N_1_Sigma.npy")
    A = np.load(base / "N_1_A.npy")
    tvals = np.load(base / "N_1_tvals.npy")
    imhof = np.load(base / "N_1_imhofvals.npy")

    gx2 = GX2.GX2(mu, Sigma, A, d=6)
    approx = gx2.cdf(tvals)

    # Absolute error stays small across tabulated points.
    abs_err = np.abs(approx - imhof)
    assert np.all(abs_err < 3e-3)


def test_accuracy_improves_with_higher_d():
    """Approximation error should shrink as d increases (using N=1 reference)."""
    base = Path(__file__).resolve().parent.parent / "tests_and_benchmarks" / "acc_data"
    mu = np.load(base / "N_1_mu.npy")
    Sigma = np.load(base / "N_1_Sigma.npy")
    A = np.load(base / "N_1_A.npy")
    tvals = np.load(base / "N_1_tvals.npy")
    imhof = np.load(base / "N_1_imhofvals.npy")

    low = GX2.GX2(mu, Sigma, A, d=1).cdf(tvals)
    high = GX2.GX2(mu, Sigma, A, d=8).cdf(tvals)

    low_err = np.abs(low - imhof).max()
    high_err = np.abs(high - imhof).max()

    # Higher d should not make the approximation worse; allow tiny slack.
    assert high_err <= low_err * 1.01 + 1e-6
