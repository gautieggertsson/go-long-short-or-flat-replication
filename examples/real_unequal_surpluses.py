"""The real example with public spending that differs between periods 1 and 2 (Appendix A.5,
paragraph "Unequal commitment surpluses", and the footnote in Section 4.3).

The real example of the paper (payoff log c - n, households lend, no default), with one change:
public spending g_t, so that the commitment surpluses of periods 1 and 2 can differ.
Resource constraint c_t + g_t = n_t, labor tax, households' labor choice 1 - tau_t = c_t.
Primary surplus s_t(c) = c (1 - c - g_t).  Prices q0S = beta c0/c1, q1 = beta c1/c2.

Question: which inherited payments make the period-1 government choose the commitment plan?
  (i)  equal payments  S0 = L0 = (s1 + beta s2)/(1 + beta)      (the flat structure)
  (ii) payments equal to the commitment surpluses, S0 = s1, L0 = s2   (at which the period-1
       government would trade nothing if it followed the commitment plan)
Both problems are solved by direct constrained maximization, with no first-order condition.

Run from this folder:  python3 real_unequal_surpluses.py > real_unequal_surpluses_out.txt
"""
import numpy as np
from scipy.optimize import minimize, brentq

beta = 0.95

def s(c, g):
    return c * (1.0 - c - g)

def commitment(Dm1, g):
    # max sum beta^t (log c_t - c_t)  s.t.  (s0 - Dm1)/c0 + beta s1/c1 + beta^2 s2/c2 = 0
    def negV(x):
        return -sum(beta ** t * (np.log(x[t]) - x[t]) for t in range(3))
    def con(x):
        return (s(x[0], g[0]) - Dm1) / x[0] + beta * s(x[1], g[1]) / x[1] + beta ** 2 * s(x[2], g[2]) / x[2]
    best = None
    for c0 in (0.6, 0.7, 0.8, 0.9):
        r = minimize(negV, [c0, c0, c0], constraints=[{'type': 'eq', 'fun': con}],
                     bounds=[(0.5, 0.999)] * 3, method='SLSQP', options={'ftol': 1e-15, 'maxiter': 500})
        if r.success and (best is None or r.fun < best.fun):
            best = r
    return best.x, -best.fun

def period1(S0, L0, g):
    # the period-1 government: max log c1 - c1 + beta (log c2 - c2)
    # s.t. (s1(c1) - S0)/c1 + beta (s2(c2) - L0)/c2 = 0      (its budget, with q1 = beta c1/c2 and D1 = s2(c2))
    def negV(x):
        return -(np.log(x[0]) - x[0] + beta * (np.log(x[1]) - x[1]))
    def con(x):
        return (s(x[0], g[1]) - S0) / x[0] + beta * (s(x[1], g[2]) - L0) / x[1]
    best = None
    for a in np.linspace(0.55, 0.95, 9):
        for b in np.linspace(0.55, 0.95, 9):
            r = minimize(negV, [a, b], constraints=[{'type': 'eq', 'fun': con}],
                         bounds=[(0.5, 0.999)] * 2, method='SLSQP', options={'ftol': 1e-15, 'maxiter': 500})
            if r.success and abs(con(r.x)) < 1e-10 and (best is None or r.fun < best.fun - 1e-14):
                best = r
    return best.x, -best.fun

def report(label, g, Dm1=0.25):
    print(label, ' g =', g, ' D_{-1} =', Dm1)
    c, V = commitment(Dm1, g)
    s1, s2 = s(c[1], g[1]), s(c[2], g[2])
    print('  commitment plan: c = %.6f %.6f %.6f   surpluses in periods 1 and 2: %.6f %.6f' % (c[0], c[1], c[2], s1, s2))
    b = (s1 + beta * s2) / (1 + beta)
    x, _ = period1(b, b, g)
    print('  (i)  equal payments S0 = L0 = %.6f: period-1 government chooses c1, c2 = %.6f %.6f' % (b, x[0], x[1]),
          '  distance from the commitment plan %.1e' % max(abs(x[0] - c[1]), abs(x[1] - c[2])),
          '  its new issue S1 = %.6f' % (s(x[1], g[2]) - b))
    x, _ = period1(s1, s2, g)
    print('  (ii) payments equal to the commitment surpluses: period-1 government chooses c1, c2 = %.6f %.6f' % (x[0], x[1]),
          '  distance from the commitment plan %.1e' % max(abs(x[0] - c[1]), abs(x[1] - c[2])),
          '  its new issue S1 = %.6f' % (s(x[1], g[2]) - s2))

report('The example of Section 4.3 (no public spending):', (0.0, 0.0, 0.0))
report('Equal public spending in periods 1 and 2:', (0.1, 0.1, 0.1))
report('Unequal public spending:', (0.1, 0.05, 0.15))
report('Unequal public spending, reversed:', (0.1, 0.15, 0.05))
