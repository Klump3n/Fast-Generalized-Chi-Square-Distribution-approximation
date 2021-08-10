#! /usr/bin/env python3
import cProfile
import numpy as np
import HaProvostGChi2 as hpgx2

mu = np.load("acc_data/N_7_mu.npy")
Sigma = np.load("acc_data/N_7_Sigma.npy")
A = np.load("acc_data/N_7_A.npy")

pr = cProfile.run("""
gx2 = hpgx2.HaPro_SC(mu, Sigma, A, d=3)
cdfval = gx2.cdf(100)
""", "profiling"
)

import pstats
from pstats import SortKey
p = pstats.Stats('profiling')
p.strip_dirs().sort_stats(SortKey.CUMULATIVE).print_stats(50)
