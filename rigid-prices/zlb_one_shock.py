"""The zero-bound example of Appendix A.11 with ONE demand shock, the one sized as in
Bhattarai, Eggertsson and Gafarov (2023): output falls 7.5 percent in period 0 at the maturity
chosen without the shock. Before 2026-11-20 the appendix reported a round shock xi1/xi0 = 1.12
(m0* = -1.37) next to this calibrated one (m0* = -1.44). This script recomputes every number of
the example at the calibrated shock, for the persistent case (xi2 = xi1) and the transitory case
(xi2 = xi0): optimum, D0, nu0 against gamma0 W1, the two terms of the margin, dV1/dm0, the grid on
[-6, 6], q1 on the grid, the conditions of the 'At the bound' paragraph on [0, 6], and the formula
against a finite-difference derivative at m0 = 0.5 and 1.
Uses the Model class of rigid_prices_check.py in this folder, unchanged."""
import os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
import rigid_prices_check as R

g = lambda f, x, h=1e-6: (f(x + h) - f(x - h)) / (2 * h)
M0 = R.Model(1.0, 1.0, 1.0)
m_ns = R.optimum(M0, 1.0, 1.6)
print(f"no shock: m0* = {m_ns:.4f}")
def Y0_at(rho):
    M = R.Model(1.0, 1.0, rho)
    V, Pi0, D0, bind = M.Vhat0(m_ns)
    return M.Y(Pi0) - 1, Pi0 - 1, bind
rho = brentq(lambda r: Y0_at(r)[0] + 0.075, 1.05, 1.3, xtol=1e-10)
y, pi, bind = Y0_at(rho)
print(f"shock xi1/xi0 = {rho:.5f}: at m0 = {m_ns:.4f}, output {100*y:.2f} pct, inflation {100*pi:.2f} pct, bound binds {bind}")

def fd_margin(M, m0, dm=1e-4):
    V, Pi0, D0, b = M.Vhat0(m0)
    return (M.Vhat0(m0 + dm, (Pi0, D0))[0] - M.Vhat0(m0 - dm, (Pi0, D0))[0]) / (2 * dm)

grid = np.round(np.arange(-6.0, 6.0001, 0.25), 4)
for name, xi21 in (('persistent shock, xi2 = xi1', 1.0), ('transitory shock, xi2 = xi0', 1 / rho)):
    print('=' * 70); print(name)
    M = R.Model(1.0, xi21, rho)
    vals, q1s = {}, {}
    for half in (grid[grid >= 0], grid[grid < 0][::-1]):
        M.g1, x0 = np.array([1.02, 0.5]), (1.0, 0.7)
        for m in half:
            V, Pi0, D0, _ = M.Vhat0(m, x0)
            vals[m] = V; x0 = (Pi0, D0)
            keep = M.g1.copy(); q1s[m] = M.period0(Pi0, D0, m)['q1']; M.g1 = keep
    v = np.array([vals[m] for m in grid]); k = int(np.argmax(v))
    d = np.sign(np.diff(v)); changes = int(np.sum(d[1:] != d[:-1]))
    M = R.Model(1.0, xi21, rho)
    ms = R.optimum(M, grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)])
    t = R.margin_terms(M, ms)
    V, Pi0, D0, b = M.Vhat0(ms); r = M.period0(Pi0, D0, ms)
    fd = fd_margin(M, ms)
    print(f"  grid peak {grid[k]:+.2f}, slope sign changes {changes}; m0* = {ms:+.4f}, D0* = {t['D0']:.4f}, bound binds {t['bind']}")
    print(f"  nu0 = {t['nu0']:.5f}, gamma0 W1 = {t['gamma0W1']:.5f}; first term {t['first']:+.3e}, second {t['second']:+.3e}, "
          f"formula {t['first']+t['second']:+.1e}, finite difference {fd:+.1e}, dV1/dm0 {t['dV1']:+.1e}")
    print(f"  output {100*(M.Y(Pi0)-1):+.2f} pct, inflation {100*(Pi0-1):+.2f} pct, period-1 inflation {100*(r['Pi1']-1):+.2f} pct, q1 = {t['q1']:.5f}")
    above = [m for m in grid if q1s[m] > 1]
    print(f"  q1 > 1 on the grid at: {above if above else 'none'}")
    if xi21 == 1.0:
        ok = True
        for m in np.round(np.arange(0.0, 6.0001, 0.5), 4):
            tt = R.margin_terms(M, m)
            dq = tt['first'] / (tt['gamma0W1'] - tt['nu0'])
            ok = ok and tt['bind'] and tt['nu0'] > tt['gamma0W1'] and dq > 0
        print(f"  on m0 = 0, 0.5, ..., 6: bound binds, nu0 > gamma0 W1 and dq0S/dm0 > 0 at every point: {ok}")
        for m in (0.5, 1.0):
            tt = R.margin_terms(M, m); fd = fd_margin(M, m)
            print(f"  m0 = {m}: formula {tt['first']+tt['second']:.10e}, finite difference {fd:.10e}")
