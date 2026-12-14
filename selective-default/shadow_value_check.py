"""Is revenue cheaper after a default on real debt?  (Section 3.4 and Appendix A.9.)

Model and solver: selective_default.py, unchanged.  gamma^0 is the shadow value of revenue of
the period-1 government that repays all its debt, and gamma^R that of the period-1 government
that has defaulted on its real debt.  Part 2 and part 3 of Proposition 2 need gamma^R < gamma^0.
The script reports both at the optimum of the example, at the three test issues of
selective_default_check.py, at the best issue of nominal debt alone, and at five further issues.

Run from this folder:  python3 shadow_value_check.py > shadow_value_check_out.txt
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selective_default as m
print('issue (S^R, L^R, S^N, L^N)                 P1      gamma^0   gamma^R   gamma^R < gamma^0')
for Z in ([0.0, 0.057383, 0.077468, 0.080501],      # reported optimum, nonnegative issues
          [0.20, 0.05, 0.15, 0.10], [0.10, 0.0, 0.25, 0.0], [0.05, 0.15, 0.05, 0.20],   # the three test issues of selective_default_check.py
          [0.0, 0.0, 0.192664, 0.014025],           # best nominal-only issue
          [0.01, 0.0, 0.19, 0.0], [0.02, 0.0, 0.18, 0.0], [0.04, 0.0, 0.16, 0.0], [0.0, 0.0, 0.10, 0.10], [0.005, 0.0, 0.25, 0.0]):
    st = m.period0(np.array(Z), 'selective')
    print('%-42s %.4f  %.5f   %.5f   %s' % (Z, st['P1'], st['a']['g'], st['b']['g'], st['b']['g'] < st['a']['g']))
