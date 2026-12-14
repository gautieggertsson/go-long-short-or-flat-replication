"""Three-period model with real (foreign) and nominal debt and a default menu.

Shared code for selective_default_check.py.

Menus
  'selective': the government can default on real debt alone, A in {(), (R,)}.
               After a default on real debt it keeps its nominal debt, inflates,
               and borrows in nominal debt only.
  'cross'    : the government repays both denominations or defaults on both,
               A in {(), (R,N)}, as in Assumption 2(ii) of the paper (main 1929e84).
               After a default it has no debt and no access to credit.

Payoff (the nominal example of the paper):  u(T,h) = -lp/2 (1/h-1)^2 - lt/2 T^2.
A default on the set A gives the value of a government that continues without
the debt of A, plus a draw v_t ~ N(mv_t, sv_t).  With no debt, T=0 and h=1, so
u = 0 and the value of continuing is zero: under 'cross' the value of default is
the draw alone, as in the paper.
Lenders are risk neutral for both denominations (mu = 1).

Securities in the order S^R, L^R, S^N, L^N.
"""
import math
import numpy as np

beta = 0.95
lp, lt = 1.0, 1.0
mv = {1: -0.08, 2: -0.08}   # mean of the default draw in periods 1 and 2
sv = {1: 0.04, 2: 0.04}     # its standard deviation


def u(T, h):
    return -0.5 * lp * (1.0 / h - 1.0) ** 2 - 0.5 * lt * T ** 2


def u_T(T, h):
    return -lt * T


def u_h(T, h):
    return lp * (1.0 / h - 1.0) / h ** 2


def Phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def phi(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def EM(Delta, t):
    """E max(Delta, v) for v ~ N(mv_t, sv_t); its derivative in Delta is Phi(z)."""
    m, s = mv[t], sv[t]
    z = (Delta - m) / s
    return Delta * Phi(z) + m * (1.0 - Phi(z)) + s * phi(z)


# ---------------- period 2 ----------------
def p2_solve(DN, R):
    """Period-2 government owing DN nominal (in goods of period 1) and R real.
    Returns h, V, gamma, dh/dDN, dh/dR."""
    h = 1.0
    for _ in range(100):
        T = h * DN + R
        f = lp * (h ** -3 - h ** -2) - lt * T * DN
        fh = lp * (-3 * h ** -4 + 2 * h ** -3) - lt * DN * DN
        step = f / fh
        h -= step
        if abs(step) < 1e-16:
            break
    T = h * DN + R
    fh = lp * (-3 * h ** -4 + 2 * h ** -3) - lt * DN * DN
    fD = -lt * (2 * h * DN + R)
    fR = -lt * DN
    return dict(h=h, V=u(T, h), g=lt * T, T=T, hD=-fD / fh, hR=-fR / fh)


def period2(D1R, D1N, menu):
    """Prices q1 and continuation W2 = E max over the period-2 default choice, with derivatives."""
    a = p2_solve(D1N, D1R)                      # repay all
    if menu == 'selective':
        b = p2_solve(D1N, 0.0)                  # default on real debt only
        VB, gB, hB, hBD = b['V'], b['g'], b['h'], b['hD']
    else:
        VB, gB, hB, hBD = 0.0, 0.0, 0.0, 0.0     # default on all: no debt, value 0
    Delta = a['V'] - VB
    z = (Delta - mv[2]) / sv[2]
    P = Phi(z)
    dP = phi(z) / sv[2]
    # derivatives of V's (envelope)
    dVa_R, dVa_N = -a['g'], -a['g'] * a['h']
    dVb_N = -gB * hB
    dDel_R, dDel_N = dVa_R, dVa_N - dVb_N
    W2 = VB + EM(Delta, 2)
    dW2_R = P * dVa_R
    dW2_N = (1 - P) * dVb_N + P * dVa_N
    q1R = beta * P
    q1N = beta * (P * a['h'] + (1 - P) * hB)
    dq1R = (beta * dP * dDel_R, beta * dP * dDel_N)
    dq1N_R = beta * (dP * dDel_R * (a['h'] - hB) + P * a['hR'])
    dq1N_N = beta * (dP * dDel_N * (a['h'] - hB) + P * a['hD'] + (1 - P) * hBD)
    return dict(P=P, q1R=q1R, q1N=q1N, dq1R=dq1R, dq1N=(dq1N_R, dq1N_N),
                W2=W2, dW2=(dW2_R, dW2_N), a=a, hB=hB, gB=gB)


def period2_N_only(D1N):
    """After a default on real debt: nominal debt only, no further default."""
    b = p2_solve(D1N, 0.0)
    return dict(q1N=beta * b['h'], dq1N=beta * b['hD'], W2=b['V'], dW2=-b['g'] * b['h'], b=b)


# ---------------- period 1 ----------------
def newton(grad, x0, tol=1e-15, maxit=100):
    x = np.array(x0, dtype=float)
    n = len(x)
    for _ in range(maxit):
        g = grad(x)
        J = np.zeros((n, n))
        for i in range(n):
            e = np.zeros(n); e[i] = 1e-6
            J[:, i] = (grad(x + e) - grad(x - e)) / 2e-6
        step = np.linalg.solve(J, g)
        x = x - step
        if np.max(np.abs(step)) < tol:
            break
    return x, J


def period1_repay(Z0, menu, x0=None):
    """Period-1 government that repays all; chooses (h1, D1R, D1N)."""
    SR, LR, SN, LN = Z0

    def pieces(x):
        h, DR, DN = x
        p2 = period2(DR, DN, menu)
        WN = SN + p2['q1N'] * LN
        WR = SR + p2['q1R'] * LR
        T = h * WN + WR - p2['q1R'] * DR - p2['q1N'] * DN
        return p2, WN, WR, T

    def grad(x):
        h, DR, DN = x
        p2, WN, WR, T = pieces(x)
        uT = u_T(T, h)
        g_h = uT * WN + u_h(T, h)
        out = [g_h]
        for i, (D_own, q_own) in enumerate([(DR, p2['q1R']), (DN, p2['q1N'])]):
            dq1N = p2['dq1N'][i]; dq1R = p2['dq1R'][i]
            dT = (h * LN - DN) * dq1N + (LR - DR) * dq1R - q_own
            out.append(uT * dT + beta * p2['dW2'][i])
        return np.array(out)

    if x0 is None:
        x0 = [0.95, max(SR + LR, 0.0) * 0.5, max(SN + LN, 0.0) * 0.5]
    x, J = newton(grad, x0)
    p2, WN, WR, T = pieces(x)
    V = u(T, x[0]) + beta * p2['W2']
    return dict(x=x, h=x[0], T=T, V=V, g=lt * T, q1R=p2['q1R'], q1N=p2['q1N'], P2=p2['P'],
                WN=WN, WR=WR, J=J)


def period1_defR(SN, LN, x0=None):
    """Period-1 government that has defaulted on real debt; chooses (h1, D1N)."""
    def pieces(x):
        h, DN = x
        p2 = period2_N_only(DN)
        WN = SN + p2['q1N'] * LN
        T = h * WN - p2['q1N'] * DN
        return p2, WN, T

    def grad(x):
        h, DN = x
        p2, WN, T = pieces(x)
        uT = u_T(T, h)
        return np.array([uT * WN + u_h(T, h),
                         uT * ((h * LN - DN) * p2['dq1N'] - p2['q1N']) + beta * p2['dW2']])

    if x0 is None:
        x0 = [0.95, max(SN + LN, 0.0) * 0.5]
    x, J = newton(grad, x0)
    p2, WN, T = pieces(x)
    V = u(T, x[0]) + beta * p2['W2']
    return dict(x=x, h=x[0], T=T, V=V, g=lt * T, q1N=p2['q1N'], WN=WN, J=J)


# ---------------- period 0 ----------------
B = 0.30   # real debt inherited by the period-0 government, due in period 0


def period0(Z0, menu):
    """Prices q0, period-1 branches, and the period-0 value at the issue Z0 (T0 from the budget)."""
    SR, LR, SN, LN = Z0
    a = period1_repay(Z0, menu)
    if menu == 'selective':
        b = period1_defR(SN, LN)
        VB, hB, gB, q1N_B = b['V'], b['h'], b['g'], b['q1N']
    else:
        b = None
        VB, hB, gB, q1N_B = 0.0, 0.0, 0.0, 0.0
    Delta = a['V'] - VB
    P1 = Phi((Delta - mv[1]) / sv[1])
    q0 = np.array([beta * P1,
                   beta * P1 * a['q1R'],
                   beta * (P1 * a['h'] + (1 - P1) * hB),
                   beta * (P1 * a['h'] * a['q1N'] + (1 - P1) * hB * q1N_B)])
    T0 = B - q0 @ np.array(Z0)
    V0 = u(T0, 1.0) + beta * (VB + EM(Delta, 1))
    return dict(q0=q0, T0=T0, V0=V0, g0=lt * T0, P1=P1, a=a, b=b, Delta=Delta,
                pi_a=np.array([1.0, a['q1R'], 1.0, a['q1N']]),
                pi_b=np.array([0.0, 0.0, 1.0, q1N_B]), hB=hB, gB=gB)


def H0(st, d):
    """Hedging term of the proposition: -beta * sum_A P(A) gamma^A sum_j h^{k(j),A} pi^A(j) d(j)."""
    a = st['a']
    hvec_a = np.array([1.0, 1.0, a['h'], a['h']])
    hvec_b = np.array([0.0, 0.0, st['hB'], st['hB']])
    return -beta * (st['P1'] * a['g'] * (hvec_a * st['pi_a']) @ d
                    + (1 - st['P1']) * st['gB'] * (hvec_b * st['pi_b']) @ d)
