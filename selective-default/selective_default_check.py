"""Checks for the maturity margin with a default menu (selective default).

Model: selective_default.py.  Three periods, real debt held by risk-neutral
foreign lenders and nominal debt held by risk-neutral lenders.  The government
can default on its real debt alone.  It then keeps its nominal debt, inflates,
and borrows in nominal debt only.  The nominal debt is never defaulted on.

Each government's problem is solved from its own first-order conditions, with
the period-2 policy and the default probabilities substituted in.  The period-0
value is computed directly from the solutions, so the left side of the margin
uses no formula of the paper.

Part 1  envelope in each branch:  dV_1^A/dZ_0(j) = -gamma_1^A h_1^{k(j),A} pi_1^A(j).
Part 2  envelope of the default choice:  d/dZ E max_A{V^A + v^A} = sum_A P(A) dV^A/dZ.
Part 3  the margin along a swap d (q_0'd = 0):
        dVhat_0/dtheta = gamma_0 Z_0' D_d q_0 + H_0(d),
        H_0(d) = -beta sum_A P(A) gamma_1^A sum_j h_1^{k(j),A} pi_1^A(j) d(j),
        for the neutral lengthening of real debt, of nominal debt, and for the
        swap from real into nominal short-term debt.
Part 4  real debt, repaid in one branch only: H_0 = 0, P_1 and V_1 unchanged, own benefit zero.
Part 5  nominal debt, repaid in both branches: H_0 = -beta (sum_A w_A) Cov_w(gamma, pi(L^N)),
        w_A = P(A) h_1^{N,A}, and the two-branch forms of Proposition 3:
        nominal lengthening  H_0 = -beta P(1-P) h^0 h^R (gamma^0-gamma^R)(q1N^0-q1N^R)/(P h^0+(1-P)h^R),
        mix S^R -> S^N       H_0 =  beta (1-P) h^R (gamma^0-gamma^R).
Part 6  the optimal issue: margins zero, maturity of each denomination, the mix.
"""
import numpy as np
from scipy.optimize import minimize
import selective_default as m

np.set_printoptions(precision=6, suppress=False)
MENU = 'selective'
names = ['S^R', 'L^R', 'S^N', 'L^N']


def fd(f, x, d, eps=1e-5):
    x = np.asarray(x, float); d = np.asarray(d, float)
    return (-f(x + 2 * eps * d) + 8 * f(x + eps * d) - 8 * f(x - eps * d) + f(x - 2 * eps * d)) / (12 * eps)


def swaps(st):
    q = st['q0']
    dR = np.array([-q[1] / q[0], 1.0, 0.0, 0.0])     # neutral lengthening, real
    dN = np.array([0.0, 0.0, -q[3] / q[2], 1.0])     # neutral lengthening, nominal
    dM = np.array([-q[2] / q[0], 0.0, 1.0, 0.0])     # mix: real short -> nominal short
    return dict(real_lengthening=dR, nominal_lengthening=dN, mix_real_to_nominal=dM)


issues = [np.array([0.20, 0.05, 0.15, 0.10]),
          np.array([0.10, 0.00, 0.25, 0.00]),
          np.array([0.05, 0.15, 0.05, 0.20])]

print('Parameters: beta =', m.beta, ' lambda_pi =', m.lp, ' lambda_T =', m.lt,
      ' default draw N(%g, %g^2)' % (m.mv[1], m.sv[1]), ' inherited real debt B =', m.B)
print()

# ---------------- Part 1 ----------------
print('Part 1. Envelope in each period-1 branch')
for Z in issues:
    st = m.period0(Z, MENU)
    a, b = st['a'], st['b']
    for j in range(4):
        e = np.eye(4)[j]
        dVa = fd(lambda z: m.period1_repay(z, MENU)['V'], Z, e)
        preda = -a['g'] * (1.0 if j < 2 else a['h']) * st['pi_a'][j]
        if j >= 2:
            dVb = fd(lambda z: m.period1_defR(z[2], z[3])['V'], Z, e)
            predb = -b['g'] * b['h'] * st['pi_b'][j]
        else:
            dVb, predb = 0.0, 0.0   # real debt is wiped out after a default on it
        print('  Z0 = %s  j = %-4s repay: FD % .12f formula % .12f | default on R: FD % .12f formula % .12f'
              % (Z, names[j], dVa, preda, dVb, predb))
print()

# ---------------- Part 2 ----------------
print('Part 2. Envelope of the default choice in period 1')
for Z in issues:
    st = m.period0(Z, MENU)
    a, b = st['a'], st['b']
    def EV(z):
        s = m.period0(z, MENU)
        return s['b']['V'] + m.EM(s['Delta'], 1)
    for j in range(4):
        e = np.eye(4)[j]
        lhs = fd(EV, Z, e)
        dVa = -a['g'] * (1.0 if j < 2 else a['h']) * st['pi_a'][j]
        dVb = 0.0 if j < 2 else -b['g'] * b['h'] * st['pi_b'][j]
        rhs = st['P1'] * dVa + (1 - st['P1']) * dVb
        print('  Z0 = %s  j = %-4s FD % .12f  sum_A P(A) dV^A % .12f  diff % .1e' % (Z, names[j], lhs, rhs, lhs - rhs))
print()

# ---------------- Part 3 ----------------
print('Part 3. The margin along swaps (left: derivative of the period-0 value; right: formula)')
for Z in issues:
    st = m.period0(Z, MENU)
    for nm, d in swaps(st).items():
        lhs = fd(lambda th: m.period0(Z + th[0] * d, MENU)['V0'], [0.0], [1.0])
        Dq = np.array([fd(lambda th: m.period0(Z + th[0] * d, MENU)['q0'][i], [0.0], [1.0]) for i in range(4)])
        inc = st['g0'] * Z @ Dq
        H = m.H0(st, d)
        print('  Z0 = %s  %-20s  dV/dtheta % .12f  incentive % .12f  hedging % .12f  sum % .12f  diff % .1e'
              % (Z, nm, lhs, inc, H, inc + H, lhs - inc - H))
print()

# ---------------- Part 4 ----------------
print('Part 4. Real debt, repaid in one branch only: no hedging term, P_1 and V_1 unchanged, no own benefit')
for Z in issues:
    st = m.period0(Z, MENU)
    d = swaps(st)['real_lengthening']
    dP = fd(lambda th: m.period0(Z + th[0] * d, MENU)['P1'], [0.0], [1.0])
    dVa = fd(lambda th: m.period1_repay(Z + th[0] * d, MENU)['V'], [0.0], [1.0])
    dqSR = fd(lambda th: m.period0(Z + th[0] * d, MENU)['q0'][0], [0.0], [1.0])
    print('  Z0 = %s  H_0 = % .1e   dP_1 = % .1e   dV_1(repay) = % .1e   d q0(S^R) = % .1e'
          % (Z, m.H0(st, d), dP, dVa, dqSR))
print()

# ---------------- Part 5 ----------------
print('Part 5. Nominal debt, repaid in both branches: the hedging term as a covariance')
for Z in issues:
    st = m.period0(Z, MENU)
    a, b = st['a'], st['b']
    d = swaps(st)['nominal_lengthening']
    w = np.array([st['P1'] * a['h'], (1 - st['P1']) * b['h']])
    g = np.array([a['g'], b['g']])
    pL = np.array([a['q1N'], b['q1N']])
    W = w.sum()
    cov = w @ ((g - w @ g / W) * (pL - w @ pL / W)) / W
    print('  Z0 = %s  P1 = %.4f  gamma_1 (repay, default on R) = (%.4f, %.4f)  q_1^N = (%.4f, %.4f)'
          % (Z, st['P1'], a['g'], b['g'], a['q1N'], b['q1N']))
    print('      H_0 = % .12f   -beta sum(w) Cov_w = % .12f' % (m.H0(st, d), -m.beta * W * cov))
    P, hA, hB, gA, gB = st['P1'], a['h'], b['h'], a['g'], b['g']
    two = -m.beta * P * (1 - P) * hA * hB * (gA - gB) * (a['q1N'] - b['q1N']) / (P * hA + (1 - P) * hB)
    dM = swaps(st)['mix_real_to_nominal']
    mix = m.beta * (1 - P) * hB * (gA - gB)
    print('      two-branch formulas: nominal lengthening % .12f   mix % .12f (H_0 along the mix % .12f)'
          % (two, mix, m.H0(st, dM)))
print()

# ---------------- Part 6 ----------------
print('Part 6. The optimal issue')
f = lambda z: -m.period0(z, MENU)['V0']
best = None
for z0 in ([0.2, 0.05, 0.15, 0.10], [0.1, 0.0, 0.2, 0.1], [0.0, 0.1, 0.1, 0.1]):
    r = minimize(f, z0, method='Nelder-Mead', options=dict(xatol=1e-11, fatol=1e-15, maxiter=40000, maxfev=80000))
    r = minimize(f, r.x, method='BFGS', options=dict(gtol=1e-11))
    print('  start %s -> %s  V0 = %.14f' % (z0, r.x, -r.fun))
    if best is None or r.fun < best.fun:
        best = r
Z = best.x
st = m.period0(Z, MENU)
q = st['q0']
valR, valN = q[0] * Z[0] + q[1] * Z[1], q[2] * Z[2] + q[3] * Z[3]
print('  optimum Z0 = (S^R, L^R, S^N, L^N) = %s' % Z)
print('  prices q0 = %s   P1 = %.6f' % (q, st['P1']))
print('  maturity m^R = L^R/D^R = %.4f   m^N = L^N/D^N = %.4f' % (Z[1] / (Z[0] + Z[1]), Z[3] / (Z[2] + Z[3])))
print('  market value of real debt %.6f, of nominal debt %.6f, nominal share %.4f' % (valR, valN, valN / (valR + valN)))
a, b = st['a'], st['b']
print('  period 1, repay all:          h1 = %.6f  D1^R = %.6f  D1^N = %.6f  gamma = %.6f  q1^N = %.6f'
      % (a['h'], a['x'][1], a['x'][2], a['g'], a['q1N']))
print('  period 1, default on real:    h1 = %.6f  D1^N = %.6f  gamma = %.6f  q1^N = %.6f'
      % (b['h'], b['x'][1], b['g'], b['q1N']))
for nm, d in swaps(st).items():
    lhs = fd(lambda th: m.period0(Z + th[0] * d, MENU)['V0'], [0.0], [1.0])
    Dq = np.array([fd(lambda th: m.period0(Z + th[0] * d, MENU)['q0'][i], [0.0], [1.0]) for i in range(4)])
    # benefit: through the short-term prices; dilution: through the long-term price given the short-term one
    W1 = np.array([Z[0] + a['q1R'] * Z[1], Z[2] + (q[3] / q[2]) * Z[3]])
    ben = st['g0'] * (W1[0] * Dq[0] + W1[1] * Dq[2])
    dil = st['g0'] * (Z[1] * (Dq[1] - (q[1] / q[0]) * Dq[0]) + Z[3] * (Dq[3] - (q[3] / q[2]) * Dq[2]))
    print('  %-20s margin % .2e  = benefit % .6f + dilution % .6f + hedging % .6f'
          % (nm, lhs, ben, dil, m.H0(st, d)))

print()
print('Part 6b. The optimal issue when issues must be nonnegative')
r = minimize(f, [0.02, 0.08, 0.04, 0.12], method='L-BFGS-B', bounds=[(0, None)] * 4,
             options=dict(ftol=1e-15, gtol=1e-12))
r2 = minimize(f, [0.05, 0.05, 0.05, 0.05], method='L-BFGS-B', bounds=[(0, None)] * 4,
              options=dict(ftol=1e-15, gtol=1e-12))
if r2.fun < r.fun:
    r = r2
Z = r.x
st = m.period0(Z, MENU)
q = st['q0']
valR, valN = q[0] * Z[0] + q[1] * Z[1], q[2] * Z[2] + q[3] * Z[3]
print('  optimum Z0 = %s  V0 = %.14f' % (Z, -r.fun))
print('  maturity m^R = %.4f   m^N = %.4f   nominal share of market value %.4f   P1 = %.6f'
      % (Z[1] / (Z[0] + Z[1]), Z[3] / (Z[2] + Z[3]), valN / (valR + valN), st['P1']))
a, b = st['a'], st['b']
for nm, d in swaps(st).items():
    lhs = fd(lambda th: m.period0(Z + th[0] * d, MENU)['V0'], [0.0], [1.0])
    Dq = np.array([fd(lambda th: m.period0(Z + th[0] * d, MENU)['q0'][i], [0.0], [1.0]) for i in range(4)])
    W1 = np.array([Z[0] + a['q1R'] * Z[1], Z[2] + (q[3] / q[2]) * Z[3]])
    ben = st['g0'] * (W1[0] * Dq[0] + W1[1] * Dq[2])
    dil = st['g0'] * (Z[1] * (Dq[1] - (q[1] / q[0]) * Dq[0]) + Z[3] * (Dq[3] - (q[3] / q[2]) * Dq[2]))
    dh = fd(lambda th: m.period1_repay(Z + th[0] * d, MENU)['h'], [0.0], [1.0])
    print('  %-20s margin % .2e  = benefit % .6f + dilution % .6f + hedging % .6f   d h1(repay)/dtheta % .6f'
          % (nm, lhs, ben, dil, m.H0(st, d), dh))
print('  (at a bound the margin along a swap that leaves the bound need not be zero)')
d = swaps(st)['real_lengthening']
Z00 = Z.copy(); Z00[0] += Z00[1] * q[1] / q[0]; Z00[1] = 0.0
st0 = m.period0(Z00, MENU)
d0 = swaps(st0)['real_lengthening']
lhs = fd(lambda th: m.period0(Z00 + th[0] * d0, MENU)['V0'], [0.0], [1.0])
dh = fd(lambda th: m.period1_repay(Z00 + th[0] * d0, MENU)['h'], [0.0], [1.0])
print('  all-short real issue with the same nominal issue: margin of the real lengthening % .3e, d h1(repay) % .6f' % (lhs, dh))
