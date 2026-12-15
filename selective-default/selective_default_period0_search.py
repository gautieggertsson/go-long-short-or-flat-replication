"""Period-0 search in the example with default on real debt alone (Appendix A.9).

The example reports the issue (S0R, L0R, S0N, L0N) = (0, 0.057, 0.077, 0.081) as the optimum with
nonnegative issues. This script asks whether any other nonnegative issue does better. It runs
(1) L-BFGS-B from random starting points, some with coordinates at zero, on issues between 0 and 0.6, and
(2) two differential-evolution searches on the same box.
It uses the solver of selective_default.py unchanged. An issue at which that solver finds no sensible
period-1 equilibrium is treated as infeasible.

Run from this folder: python3 selective_default_period0_search.py   (about seven minutes)
"""
import os, sys, warnings, time
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize, differential_evolution
import selective_default as m

def V0(z):
    try:
        st = m.period0(np.array(z, dtype=float), 'selective')
        v = st['V0']
        # reject solutions that are not sensible equilibria of the period-1 problems
        a, b = st['a'], st['b']
        ok = np.isfinite(v) and 0.5 < a['h'] < 2 and 0.5 < b['h'] < 2 and abs(a['T']) < 2 and abs(st['T0']) < 2
        return v if ok else -1.0
    except Exception:
        return -1.0

Zrep = np.array([0.0, 0.057383, 0.077468, 0.080501])
print('reported optimum V0 = %.12f' % V0(Zrep))
t0 = time.time()
rng = np.random.default_rng(0)
best = (V0(Zrep), Zrep)
found = []
for i in range(80):
    x0 = rng.uniform(0, 0.35, 4) * rng.integers(0, 2, 4)   # random starts, some coordinates at zero
    if V0(x0) <= -1.0: continue
    try:
        r = minimize(lambda x: -V0(x), x0, method='L-BFGS-B', bounds=[(0, 0.6)] * 4, options=dict(ftol=1e-15, gtol=1e-11, maxiter=500))
    except Exception:
        continue
    found.append((-r.fun, r.x))
    if -r.fun > best[0]: best = (-r.fun, r.x)
found.sort(key=lambda t: -t[0])
print('multi-start L-BFGS-B: %d runs, %.0f s' % (len(found), time.time() - t0))
vals = np.array([f[0] for f in found])
print('  best value found %.12f at %s' % (found[0][0], np.round(found[0][1], 6)))
print('  runs within 1e-9 of the reported optimum: %d; runs above it by more than 1e-10: %d' % (np.sum(np.abs(vals - V0(Zrep)) < 1e-9), np.sum(vals > V0(Zrep) + 1e-10)))
# distinct local end points
seen = []
for v, x in found:
    if not any(np.max(np.abs(x - y)) < 2e-3 for _, y in seen): seen.append((v, x))
print('  distinct end points (value, issue):')
for v, x in seen[:10]: print('    %.9f  %s' % (v, np.round(x, 4)))
t0 = time.time()
for seed in (0, 1):
    r = differential_evolution(lambda x: -V0(x), [(0, 0.6)] * 4, seed=seed, tol=1e-12, maxiter=400, popsize=20, polish=True)
    print('differential evolution seed %d: V0 = %.12f at %s  (%.0f s)' % (seed, -r.fun, np.round(r.x, 6), time.time() - t0))
