# Fast Generalized Chi-Square Approximation

Implementation of the Ha & Provost Laguerre-series approximation for linear combinations
of (non-central) chi-square random variables.

## Scope
- Supports symmetric, positive semidefinite quadratic forms $Q = X'AX$ with Gaussian
  $X \sim \mathcal{N}(\mu, \Sigma)$.
- Uses the symmetric eigendecomposition of $\Sigma^{1/2} A \Sigma^{1/2}$ and moment
  matching to a gamma base with Laguerre corrections.
- Indefinite/ratio cases from the paper (hypergeometric formulas) are not implemented
  here.

## Features
- Fast PDF/CDF/quantile via cached moments, gamma/factorial ratios, and polynomial
  coefficients; vectorized over input values.
- Mean/variance helper and EI/LCB utilities built on the approximation.
- Tested against paper Example 1 quantiles (central and tail), ncx2 sanity checks, and
  stored Davies/Imhof reference data.

## Tests & Benchmarks
- Run `pytest` for paper-driven and sanity tests.
- `tests_and_benchmarks/compare_performance.py` benchmarks instantiation/PDF/CDF for
  different dimensions and truncation orders `d`.

## Reference
[1] Ha, Hyung-Tae, and Serge B. Provost. "An accurate approximation to the distribution of
a linear combination of non-central chi-square random variables." REVSTAT–Statistical
Journal 11.3 (2013): 231–254.
