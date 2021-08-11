# Testing, comparing, and profiling the implementation for the generalized Chi square distribution

We approximate the probability and cumulative distribution function of the
quadratic form Q = X.T @ W @ X, which occurs e.g. in weighted least square
problems.

X is a normally distributed random vector with mean mu and covariance matrix
Sigma, i.e. X \tile N(mu, Sigma). W is a symmetric and positive definite matrix.

## Comparing CDF to a non central Chi square distribution

In `compare_ncx2.py` we compare the approximation of the CDF to that of a non
central Chi square distribution. Here, we assume both for Sigma and W the
appropriately sized identity matrix. We set the degrees of freedom to 1000.

## Determining the performance

In `compare_performance.py` the time for the instantiation, a single evaluation
of the PDF, and a single evaluation of the CDF is determined for different
numbers of degrees of freedom. We limit the case to the approximation quality of
d = 1.

## Comparing to reference implementation for diagonal Sigma

In `gen_comparison_data.py` we generate different datasets with random means,
diagonal Sigma matrix and general weight matrix W. For these datasets we
calculate the CDF values at different positions using a reference implementation
by Davies in `gen_davies_data.py`. This is really expensive, especially for
higher numbers of degrees of freedom. Finally, in `compare_davies.py` we then
compare the CDF values for the approximation for different accuracies to the
reference values.

## Comparing to reference implementation for full Sigma

In `gen_arb_comparison_data.py` we generate different datasets with random
means, general Sigma matrix and general weight matrix W. For these datasets we
calculate the CDF values at different positions using a reference implementation
by Davies in `gen_arb_davies_data.py`. This is really expensive, especially for
higher numbers of degrees of freedom. Finally, in `compare_arb_davies.py` we
then compare the CDF values for the approximation for different accuracies to
the reference values.

By assuming a general Sigma matrix we take correlations between data channels
into account.
