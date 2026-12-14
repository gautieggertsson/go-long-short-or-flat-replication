"""Global checks for the selective-default example of Appendix A.9.

Model and solver: selective_default.py, unchanged.  That solver finds each government's
choice from its first-order conditions.  This script asks two further questions.

(a) Is the first-order solution of each period-1 problem the global maximum of that problem?
    It is compared with a global search (differential evolution from four seeds over a wide
    box, plus a coarse grid), in the branch that repays and in the branch after a default on
    real debt, at the reported optima and at the best issues of one denomination.  The
    period-2 solution is compared with a fine grid of repayment rates.
(b) Does the mix of denominations do better than the best issue of real debt alone and the
    best issue of nominal debt alone?  The period-0 value V0 is maximized over each set.

Run from this folder:  python3 selective_default_global.py > selective_default_global_out.txt
"""
import os, sys, warnings
import numpy as np
from scipy.optimize import minimize, differential_evolution
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selective_default as m

# The searches evaluate the objective far from the optimum, where the solver of the next
# period can fail.  Such points get a large negative value, and their warnings are not shown.
warnings.filterwarnings('ignore', category=RuntimeWarning)

MENU = 'selective'

def V1_repay(x, Z0):
    h, DR, DN = x
    SR, LR, SN, LN = Z0
    try:
        p2 = m.period2(DR, DN, MENU)
    except Exception:
        return -1e9
    WN = SN + p2['q1N'] * LN
    WR = SR + p2['q1R'] * LR
    T = h * WN + WR - p2['q1R'] * DR - p2['q1N'] * DN
    v = m.u(T, h) + m.beta * p2['W2']
    return v if np.isfinite(v) else -1e9

def V1_defR(x, SN, LN):
    h, DN = x
    try:
        p2 = m.period2_N_only(DN)
    except Exception:
        return -1e9
    WN = SN + p2['q1N'] * LN
    T = h * WN - p2['q1N'] * DN
    v = m.u(T, h) + m.beta * p2['W2']
    return v if np.isfinite(v) else -1e9

def V2(h, DN, R):
    return m.u(h * DN + R, h)

def global_check(Z0, label):
    print('  issue %s  %s' % (np.round(Z0, 6), label))
    a = m.period1_repay(Z0, MENU)
    b = m.period1_defR(Z0[2], Z0[3])
    # repay branch
    bounds = [(0.6, 1.6), (-0.6, 1.2), (-0.6, 1.2)]
    best = -1e18; bx = None
    for seed in range(4):
        r = differential_evolution(lambda x: -V1_repay(x, Z0), bounds, seed=seed, tol=1e-14, maxiter=3000, popsize=30, polish=True)
        if -r.fun > best: best, bx = -r.fun, r.x
    grid = max(V1_repay((h, dr, dn), Z0) for h in np.linspace(0.6, 1.6, 41) for dr in np.linspace(-0.6, 1.2, 37) for dn in np.linspace(-0.6, 1.2, 37))
    print('    repay branch:    first-order solution V = %.12f at (h, D1R, D1N) = %s' % (a['V'], np.round(a['x'], 6)))
    print('                     global search      V = %.12f at %s   grid max %.12f   gap %.2e' % (best, np.round(bx, 6), grid, best - a['V']))
    # default-on-real branch
    bounds = [(0.6, 1.6), (-0.6, 1.2)]
    best = -1e18; bx = None
    for seed in range(4):
        r = differential_evolution(lambda x: -V1_defR(x, Z0[2], Z0[3]), bounds, seed=seed, tol=1e-14, maxiter=3000, popsize=30, polish=True)
        if -r.fun > best: best, bx = -r.fun, r.x
    grid = max(V1_defR((h, dn), Z0[2], Z0[3]) for h in np.linspace(0.6, 1.6, 201) for dn in np.linspace(-0.6, 1.2, 181))
    print('    default on real: first-order solution V = %.12f at (h, D1N) = %s' % (b['V'], np.round(b['x'], 6)))
    print('                     global search      V = %.12f at %s   grid max %.12f   gap %.2e' % (best, np.round(bx, 6), grid, best - b['V']))
    # period 2, repay branch, at the period-1 choice
    DR, DN = a['x'][1], a['x'][2]
    s = m.p2_solve(DN, DR)
    g2 = max(V2(h, DN, DR) for h in np.linspace(0.3, 3.0, 27001))
    print('    period 2 (repay all, at the period-1 choice): first-order V = %.12f  grid max over h in [0.3, 3] = %.12f  gap %.2e' % (s['V'], g2, g2 - s['V']))

f = lambda z: -m.period0(z, MENU)['V0']

def best_over(free, nonneg, starts):
    """Maximize V0 over the entries listed in free (others zero)."""
    def full(x):
        z = np.zeros(4); z[list(free)] = x; return z
    best = None
    for x0 in starts:
        try:
            if nonneg:
                r = minimize(lambda x: f(full(x)), x0, method='L-BFGS-B', bounds=[(0, None)] * len(free), options=dict(ftol=1e-15, gtol=1e-12))
            else:
                r = minimize(lambda x: f(full(x)), x0, method='Nelder-Mead', options=dict(xatol=1e-11, fatol=1e-15, maxiter=40000, maxfev=80000))
                r = minimize(lambda x: f(full(x)), r.x, method='BFGS', options=dict(gtol=1e-11))
        except Exception as e:
            continue
        if best is None or r.fun < best.fun: best = r
    return full(best.x), -best.fun

print('(a) Global check of the period-1 and period-2 problems')
Zmix_nn = np.array([0.0, 0.057383, 0.077468, 0.080501])
Zmix_un = np.array([-0.034286, 0.093922, 0.036483, 0.124505])
global_check(Zmix_nn, '(reported optimum, nonnegative issues)')
global_check(Zmix_un, '(reported optimum, negative issues allowed)')
print()
print('(b) The mix against one denomination alone (period-0 value V0, higher is better)')
starts2 = [[0.1, 0.1], [0.2, 0.0], [0.0, 0.2], [0.05, 0.15]]
rows = []
for nonneg in (True, False):
    Zm, Vm = best_over((0, 1, 2, 3), nonneg, [[0.02, 0.08, 0.04, 0.12], [0.05, 0.05, 0.05, 0.05], [0.2, 0.05, 0.15, 0.10]])
    Zr, Vr = best_over((0, 1), nonneg, starts2)
    Zn, Vn = best_over((2, 3), nonneg, starts2)
    tag = 'nonnegative issues' if nonneg else 'negative issues allowed'
    print('  %s' % tag)
    for nm, Z, V in (('mix', Zm, Vm), ('real only', Zr, Vr), ('nominal only', Zn, Vn)):
        st = m.period0(Z, MENU)
        print('    %-13s Z0 = %s  V0 = %.12f  P1 = %.4f  T0 = %.5f' % (nm, np.round(Z, 6), V, st['P1'], st['T0']))
    print('    gain of the mix over real only    %.3e' % (Vm - Vr))
    print('    gain of the mix over nominal only %.3e' % (Vm - Vn))
    rows.append((Zm, Zr, Zn))
print()
print('(a, continued) Global check at the best one-denomination issues (nonnegative case)')
global_check(rows[0][1], '(best real-only issue)')
global_check(rows[0][2], '(best nominal-only issue)')
