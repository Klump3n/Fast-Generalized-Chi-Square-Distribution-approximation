# Fast Generalized Chi Square Distribution approximation

Implements an approximation for linear combinations of (non-central) chi-square
random variables, following [1].

This implementation is valid for quadratic forms Q = X'AX with A symmetric and
all eigenvalues of A >= 0. The general case for an indefinite symmetric real
matrix A is not as trivial, and the Gamma functions that appear in the equations
are wildly unstable. The situation can be improved slightly by factoring out all
integers and then crossing out duplicates, but still... I have not been able to
verify the results I found in example 2.

[1] Ha, Hyung-Tae, and Serge B. Provost. "An accurate approximation to the
distribution of a linear combination of non-central chi-square random
variables." REVSTAT–Statistical Journal 11.3 (2013): 231-254.

