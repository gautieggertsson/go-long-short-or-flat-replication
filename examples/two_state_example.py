"""The default and nominal examples with a shock of two values (Section 3.5 and Appendix B.6, Table 4).

The three-period model with one denomination and a shock s_1 in period 1 that is sigma (the high state) or
-sigma (the low state) with equal probability. The payoff of period 1 is u(T_1 - s_1, h_1): the period-1
government has other resources s_1. In the default example the endowment of period 1 is y + s_1. In the
nominal example the tax cost of period 1 is (lambda_T/2)(T_1 - s_1)^2. The code calls the high state G and
the low state B.

The swap d = e_L - qbar_1 e_S adds one long-term bond and removes qbar_1 = q_0^L/q_0^S short-term bonds, so
the proceeds are unchanged at the going prices. Proposition 2 gives the margin along it,

    d Vhat_0/d theta = gamma_0 (S_0 D q_0^S + L_0 D q_0^L) + H_0,
    H_0 = - beta E_0[ p_1 gamma_1 h_1 (q_1 - qbar_1) ],

which is also

    gamma_0 (S_0 + qbar_1 L_0) D q_0^S  +  gamma_0 q_0^S L_0 D qbar_1  +  H_0
          benefit                             dilution                 hedging term.

In the paper the identity above is (36), the hedging term (37), the response in the default example (38),
the margin and the optimal issue of the default example (39) and (40), the three terms of the nominal example
(41), and its margin and optimal maturity (42) and (43).

What the script does.

  Part A (symbolic)  The response of the period-1 government to the swap in the default example, by two
                     routes, for any price function q_1(D_1) and any continuation value. Route 1 substitutes
                     the budget and differentiates the first-order condition for D_1. Route 2 is the
                     comparative statics of Lemma A.1(b), with the bordered Hessian of the problem in
                     (T_1, D_1), which splits the response into a substitution and an income effect.
                     Then the closed forms with uniform default values.
  Part B (numerical) The default example, solved exactly by maximization of each government's objective.
                     It checks the margin and each of its pieces against numerical derivatives, at issues
                     away from the optimum, and the optimal issue against the leading-order formula
                     L_0* = (gamma_1^2/gamma_0) (dc_1/dy_1) log(c_2) sigma^2 as sigma goes to zero.
                     Two versions: the period-1 government repays in both states (p_1 = 1), and
                     0 < p_1 < 1 with uniform default values. It also checks the condition under which
                     the hedging term is positive, gamma_2 < (2 + V_2) gamma_1, in every row of Table 4.
                     The rows of the table stop at a shock of 10 percent of the endowment, where the
                     debt D_1 of the high state is close to zero. The study of convergence also uses a
                     shock of 20 percent, at which D_1 is negative in the high state.
  Part C (symbolic)  The nominal example: a series solution in eta of the exact first-order conditions of
                     the governments of periods 1 and 2, and from it the three terms of the margin at
                     their lowest order, eta^2 per unit of gamma_0 (the hedging term per unit of lambda_pi).
  Part D (numerical) The nominal example, solved exactly by nested minimization of the losses. It checks
                     the identity above, the three terms against Part C as eta goes to zero, and the
                     optimal maturity against
                         m_0* = (1 + beta)(1 + sv) / (3 - beta^2 + (1 - beta^2) sv),
                         sv = sigma^2 / ((1 + beta)^3 eta T_0^4),   T_0 = D_{-1}/(1 + beta + beta^2),
                     where sv is the scaled variance, written sigma-hat^2 in the paper, and T_0 is the
                     period-0 tax of part 1 of Proposition 5, which equals D_1 without the shock.
                     The last lines of Parts B and D compare the solution with the entries of Table 4.

No first-order condition is used to solve the models of Parts B and D. Run time about one minute.
"""
import time

import mpmath as mp
import sympy as sp

T_START = time.time()
CHECKS = []


def record(label, ok):
    CHECKS.append((label, bool(ok)))
    print(('      PASS  ' if ok else '      FAIL  ') + label)


def ns(v, n=10):
    return mp.nstr(v, n)


def close(a, b, tol):
    return abs(a - b) <= tol*max(abs(a), abs(b))


# =====================================================================================================
# Part A: the response of the period-1 government in the default example, by two routes
# =====================================================================================================
def part_a():
    print('=' * 110)
    print('PART A (symbolic). The default example: response of the period-1 government to the swap')
    print('=' * 110)
    S0, L0, D1, y1, qb, T1, lam, th = sp.symbols('S0 L0 D1 y1 qbar T1 lam theta', real=True)
    q = sp.Function('q')(D1)            # q_1(D_1), for any distribution of the default value of period 2
    G = sp.Function('G')(D1)            # beta E max{V_2(D_1), v_2^d}
    qp = sp.diff(q, D1)

    # Route 1: substitute the budget, c_1 = y_1 - S_0 + q_1 (D_1 - L_0), and differentiate the condition for D_1
    c1 = y1 - (S0 - qb*th) + q*(D1 - (L0 + th))
    Phi1 = sp.log(c1) + G
    F = sp.diff(Phi1, D1)
    dD_route1 = (-sp.diff(F, th)/sp.diff(F, D1)).subs(th, 0)
    c10 = c1.subs(th, 0)
    g1 = 1/c10
    MR = q + qp*(D1 - L0)
    curv = -sp.diff(Phi1.subs(th, 0), D1, 2)
    sub_claim = g1*(-qp)/curv
    inc_claim = g1**2*MR*(q - qb)/curv
    record('route 1: D D_1 = (gamma_1/(-Phi_1\'\')) [ -q_1\' + gamma_1 MR (q_1 - qbar_1) ],  MR = q_1 + q_1\' S_1',
           sp.simplify(dD_route1 - sub_claim - inc_claim) == 0)
    record('curvature: -Phi_1\'\' = gamma_1^2 MR^2 - gamma_1 MR\' - G\'\'',
           sp.simplify(curv - (g1**2*MR**2 - g1*sp.diff(MR, D1) - sp.diff(G, D1, 2))) == 0)

    # Route 2: Lemma A.1(b) with z = (T_1, D_1) and G = revenue plus proceeds minus payments
    Phi = sp.log(y1 - T1) + G
    Gc = T1 + q*(D1 - L0) - S0
    z = [T1, D1]
    A = sp.hessian(Phi + lam*Gc, z)
    J = sp.Matrix([[sp.diff(Gc, v) for v in z]])
    B = sp.Matrix(sp.BlockMatrix([[A, J.T], [J, sp.zeros(1, 1)]]))
    Binv = B.inv()
    Sigma, Psi = Binv[:2, :2], Binv[:2, 2]
    Wd = q - qb                                   # the change in the burden along d at a given choice
    G_theta = -Wd                                 # derivative of the budget along d
    at = lambda e: e.doit().subs(lam, 1/(y1 - T1)).subs(T1, S0 - q*(D1 - L0))
    dz_sub = lam*Sigma*sp.Matrix([sp.diff(Wd, v) for v in z])     # gamma_1 Sigma_1 grad W_1(d)
    dz_inc = Psi*Wd                                               # Psi_1 W_1(d)
    lemma = -Sigma*sp.Matrix([sp.diff(lam*G_theta, v) for v in z]) - Psi*G_theta
    record('route 2: Lemma A.1(b) gives dx/dtheta = gamma_1 Sigma_1 grad W_1(d) + Psi_1 W_1(d), the form of Appendix A.6',
           all(sp.simplify(at(lemma[i] - dz_sub[i] - dz_inc[i])) == 0 for i in range(2)))
    record('route 2: the substitution response of D_1 is -gamma_1 q_1\'/(-Phi_1\'\'), the first term of route 1',
           sp.simplify(at(dz_sub[1]) - sub_claim) == 0)
    record('route 2: the income response of D_1 is gamma_1^2 MR (q_1 - qbar_1)/(-Phi_1\'\'), the second term of route 1',
           sp.simplify(at(dz_inc[1]) - inc_claim) == 0)
    record('route 2: Sigma_1 times the budget gradient is zero (Lemma A.1(c))',
           all(sp.simplify(at((Sigma*J.T)[i])) == 0 for i in range(2)))
    record('envelope: the derivative of the Lagrangian along d is -gamma_1 (q_1 - qbar_1)',
           sp.simplify(at(lam*G_theta) + g1*(q - qb)) == 0)

    # responses to the endowment
    dDdy = -sp.diff(F, y1)/sp.diff(F, D1)
    dDdy = dDdy.subs(th, 0)
    record('dD_1/dy_1 = -gamma_1^2 MR/(-Phi_1\'\')', sp.simplify(dDdy + g1**2*MR/curv) == 0)
    record('dc_1/dy_1 = 1 + MR dD_1/dy_1 = 1 - gamma_1^2 MR^2/(-Phi_1\'\')',
           sp.simplify(1 + MR*dDdy - (1 - g1**2*MR**2/curv)) == 0)

    # closed forms with uniform default values, at a point that satisfies the first-order condition.
    # Free symbols: c_1 and D_1. The condition gamma_1 MR = q_1 gamma_2 gives S_1.
    c1s, D1s, y2, b, v2, g0 = sp.symbols('c1 D1 y2 beta vbar2 gamma0', positive=True)
    V2 = sp.log(y2 - D1s)
    gam1, gam2 = 1/c1s, 1/(y2 - D1s)
    q1 = b*V2/v2
    q1p = sp.diff(q1, D1s)
    q1pp = sp.diff(q1, D1s, 2)
    record('uniform default values: dq_1/dD_1 = -beta gamma_2/vbar_2', sp.simplify(q1p + b*gam2/v2) == 0)
    S1 = (q1*gam2/gam1 - q1)/q1p
    MRu = q1 + q1p*S1
    Gpp = -(q1p*gam2 + q1*gam2**2)               # second derivative of beta (V_2^2 + vbar_2^2)/(2 vbar_2)
    record('uniform default values: G\'\' = -(q_1\' gamma_2 + q_1 gamma_2^2)',
           sp.simplify(sp.diff(b*(V2**2 + v2**2)/(2*v2), D1s, 2) - Gpp) == 0)
    curvu = gam1**2*MRu**2 - gam1*(2*q1p + q1pp*S1) - Gpp
    cy = 1 - gam1**2*MRu**2/curvu
    cy_closed = (gam1*(2 + V2) - gam2)/(gam1*(2 + V2) - gam2 + q1*V2*gam2)
    record('uniform: dc_1/dy_1 = [gamma_1 (2 + V_2) - gamma_2] / [gamma_1 (2 + V_2) - gamma_2 + q_1 V_2 gamma_2]',
           sp.simplify(cy - cy_closed) == 0)
    qbs = sp.Symbol('qbar', real=True)
    DD_u = gam1/curvu*(-q1p + gam2*q1*(q1 - qbs))                 # the response of D_1 at the first-order condition
    record('uniform: D q_1 = -(gamma_1 q_1\'^2/(-Phi_1\'\')) [1 + V_2 (q_1 - qbar_1)], so q_1 rises in a state only if V_2 (qbar_1 - q_1) > 1',
           sp.simplify(q1p*DD_u + gam1*q1p**2/curvu*(1 + V2*(q1 - qbs))) == 0)
    Vs = sp.Symbol('V', positive=True)
    bound = Vs*(b - b*Vs/v2)                                     # V_2 (qbar_1 - q_1) is at most this, since qbar_1 <= beta
    Vmax = sp.solve(sp.diff(bound, Vs), Vs)[0]
    record('uniform: V_2 (qbar_1 - q_1) <= V_2 (beta - beta V_2/vbar_2) <= beta vbar_2/4, so q_1 falls in both states when vbar_2 < 4/beta',
           sp.simplify(Vmax - v2/2) == 0 and sp.simplify(bound.subs(Vs, Vmax) - b*v2/4) == 0 and sp.diff(bound, Vs, 2) < 0)
    Dy = -gam1**2*MRu/curvu
    cov_over_s2 = (-gam1**2*cy)*(q1p*Dy)          # (dgamma_1/dy_1)(dq_1/dy_1)
    dil = -gam1*q1p**2/curvu                      # D q_1 at sigma = 0, the dilution per unit of the swap
    record('leading order: Cov_0(gamma_1, q_1)/(gamma_0 E_0 D q_1) = (gamma_1^2/gamma_0) (dc_1/dy_1) V_2 sigma^2',
           sp.simplify(cov_over_s2/(g0*dil) - gam1**2/g0*cy*V2) == 0)
    print('   time so far %.0f s\n' % (time.time() - T_START))


# =====================================================================================================
# Newton steps on central differences
# =====================================================================================================
def newton(f, x0, h, tol, sign, maxit=80):
    """Maximize (sign = 1) or minimize (sign = -1) f. Returns x, f(x), Hessian."""
    x = [mp.mpf(v) for v in x0]
    n = len(x)
    for _ in range(maxit):
        f0 = f(*x)
        fp, fm, g = [], [], []
        H = mp.zeros(n)
        for i in range(n):
            xp, xm = list(x), list(x)
            xp[i] += h
            xm[i] -= h
            fp.append(f(*xp))
            fm.append(f(*xm))
            g.append((fp[i] - fm[i])/(2*h))
            H[i, i] = (fp[i] - 2*f0 + fm[i])/h**2
        for i in range(n):
            for j in range(i + 1, n):
                xpp, xmm = list(x), list(x)
                xpp[i] += h
                xpp[j] += h
                xmm[i] -= h
                xmm[j] -= h
                H[i, j] = H[j, i] = (f(*xpp) - fp[i] - fp[j] + 2*f0 - fm[i] - fm[j] + f(*xmm))/(2*h**2)
        step = mp.lu_solve(H, mp.matrix(g))
        x = [x[i] - step[i] for i in range(n)]
        if max(abs(s) for s in step) < tol:
            return x, f(*x), H
    raise RuntimeError('Newton iteration did not converge')


def definite(H, sign):
    """True if sign*H is negative definite (sign = 1: a maximum, sign = -1: a minimum)."""
    try:
        mp.cholesky(-sign*H)
        return True
    except Exception:
        return False


# =====================================================================================================
# Part B: the default example
# =====================================================================================================
class Default:
    """Default example: payoff log c_t, c_t = y_t - T_t, real debt, risk-neutral foreign lenders, default
    values uniform on [0, vbar_t]. y_1 = y + sigma (G) or y - sigma (B), each with probability one half."""

    H1, TOL1 = mp.mpf('1e-16'), mp.mpf('1e-30')
    H0, TOL0 = mp.mpf('1e-10'), mp.mpf('1e-19')

    def __init__(self, sigma, sure1, beta='0.95', y=3, Dm1='0.5', v1='2.5', v2='1.5'):
        self.b, self.y, self.Dm1, self.v1, self.v2 = [mp.mpf(v) for v in (beta, y, Dm1, v1, v2)]
        self.sig = mp.mpf(sigma)
        self.sure1 = sure1            # True: the period-1 government repays in both states (p_1 = 1)
        self.guess = {}
        self.max1 = True

    def y1(self, s):
        return self.y + self.sig if s == 'G' else self.y - self.sig

    def V2(self, D1):
        return mp.log(self.y - D1)

    def q1(self, D1):
        return self.b*self.V2(D1)/self.v2

    def cont2(self, D1):
        V = self.V2(D1)
        if not 0 < V < self.v2:
            raise ValueError('repayment in period 2 is not uncertain')
        return (V**2 + self.v2**2)/(2*self.v2)

    def phi1(self, D1, S0, L0, s):
        c1 = self.y1(s) - S0 + self.q1(D1)*(D1 - L0)
        if c1 <= 0:
            raise ValueError('consumption is not positive')
        return mp.log(c1) + self.b*self.cont2(D1)

    def period1(self, S0, L0, s):
        x0 = self.guess.get(s, [mp.mpf('0.2')])
        (D1,), V1, H = newton(lambda d: self.phi1(d, S0, L0, s), x0, self.H1, self.TOL1, 1)
        self.guess[s] = [D1]
        self.max1 = self.max1 and H[0, 0] < 0
        q1 = self.q1(D1)
        c1 = self.y1(s) - S0 + q1*(D1 - L0)
        if self.sure1:
            p1, cont = mp.mpf(1), V1
        else:
            if not 0 < V1 < self.v1:
                raise ValueError('repayment in period 1 is not uncertain')
            p1, cont = V1/self.v1, (V1**2 + self.v1**2)/(2*self.v1)
        return dict(D1=D1, V1=V1, q1=q1, c1=c1, g1=1/c1, g2=1/(self.y - D1), p1=p1, cont=cont, curv=-H[0, 0],
                    S1=D1 - L0, V2=self.V2(D1))

    def solve(self, S0, L0):
        r = {s: self.period1(S0, L0, s) for s in 'GB'}
        qS = self.b*(r['G']['p1'] + r['B']['p1'])/2
        qL = self.b*(r['G']['p1']*r['G']['q1'] + r['B']['p1']*r['B']['q1'])/2
        c0 = self.y - self.Dm1 + qS*S0 + qL*L0
        if c0 <= 0:
            raise ValueError('consumption is not positive')
        val = mp.log(c0) + self.b*(r['G']['cont'] + r['B']['cont'])/2
        return dict(r=r, qS=qS, qL=qL, c0=c0, g0=1/c0, val=val, qbar=qL/qS)

    def phi0(self, S0, L0):
        return self.solve(S0, L0)['val']

    def optimum(self, x0):
        (S0, L0), V, H = newton(self.phi0, x0, self.H0, self.TOL0, 1)
        return S0, L0, H


HS = mp.mpf('1e-10')        # step of the central differences along the swap


def default_margin(m, S0, L0, label, tol=mp.mpf('1e-9')):
    """The margin along the swap and its pieces at the issue (S0, L0): numerical derivatives and formulas."""
    b = m.b
    base = m.solve(S0, L0)
    r, qS, qL, qbar, g0 = base['r'], base['qS'], base['qL'], base['qbar'], base['g0']
    keep = dict(m.guess)
    plus = m.solve(S0 - qbar*HS, L0 + HS)
    m.guess = dict(keep)
    minus = m.solve(S0 + qbar*HS, L0 - HS)
    m.guess = dict(keep)
    dnum = lambda f: (f(plus) - f(minus))/(2*HS)
    E = lambda f: (f('G') + f('B'))/2
    Delta = {s: r[s]['q1'] - qbar for s in 'GB'}
    q1p = {s: -b*r[s]['g2']/m.v2 for s in 'GB'}
    MR = {s: r[s]['q1'] + q1p[s]*r[s]['S1'] for s in 'GB'}
    q1pp = {s: -b*r[s]['g2']**2/m.v2 for s in 'GB'}
    curv_f = {s: r[s]['g1']**2*MR[s]**2 - r[s]['g1']*(2*q1p[s] + q1pp[s]*r[s]['S1'])
              + q1p[s]*r[s]['g2'] + r[s]['q1']*r[s]['g2']**2 for s in 'GB'}
    sub = {s: r[s]['g1']*(-q1p[s])/r[s]['curv'] for s in 'GB'}
    inc = {s: r[s]['g1']*r[s]['g2']*r[s]['q1']*Delta[s]/r[s]['curv'] for s in 'GB'}
    DD_f = {s: sub[s] + inc[s] for s in 'GB'}
    Dq1_f = {s: q1p[s]*DD_f[s] for s in 'GB'}
    DD_n = {s: dnum(lambda z, s=s: z['r'][s]['D1']) for s in 'GB'}
    DV_n = {s: dnum(lambda z, s=s: z['r'][s]['V1']) for s in 'GB'}
    DqS_n, DqL_n, M_n = dnum(lambda z: z['qS']), dnum(lambda z: z['qL']), dnum(lambda z: z['val'])
    if m.sure1:
        DqS_f = mp.mpf(0)
        DqL_f = b*E(lambda s: Dq1_f[s])
    else:
        DqS_f = -(b/m.v1)*E(lambda s: r[s]['g1']*Delta[s])
        DqL_f = b*E(lambda s: r[s]['p1']*Dq1_f[s]) - (b/m.v1)*E(lambda s: r[s]['g1']*Delta[s]*r[s]['q1'])
    H0 = -b*E(lambda s: r[s]['p1']*r[s]['g1']*Delta[s])
    wG, wB = r['G']['p1']/(r['G']['p1'] + r['B']['p1']), r['B']['p1']/(r['G']['p1'] + r['B']['p1'])
    H0_two = qS*wG*wB*(r['B']['g1'] - r['G']['g1'])*(r['G']['q1'] - r['B']['q1'])
    benefit = g0*(S0 + qbar*L0)*DqS_f
    dilution = g0*L0*(DqL_f - qbar*DqS_f)
    M_f = benefit + dilution + H0
    print('   %s: S_0 = %s, L_0 = %s, sigma = %s' % (label, ns(S0, 6), ns(L0, 6), ns(m.sig, 4)))
    for s in 'GB':
        print('      %s state: D_1 %s  q_1 %s  gamma_1 %s  p_1 %s  S_1 %s  V_2 %s   D D_1 %s = substitution %s + income %s   D q_1 %s' % (
            {'G': 'high', 'B': 'low '}[s], ns(r[s]['D1'], 8), ns(r[s]['q1'], 8), ns(r[s]['g1'], 8), ns(r[s]['p1'], 6), ns(r[s]['S1'], 6),
            ns(r[s]['V2'], 6), ns(DD_n[s], 8), ns(sub[s], 8), ns(inc[s], 8), ns(Dq1_f[s], 8)))
    print('      qbar_1 %s  q_0^S %s   D q_0^S %s   D q_0^L %s' % (ns(qbar, 8), ns(qS, 8), ns(DqS_n, 8), ns(DqL_n, 8)))
    print('      margin %s = benefit %s + dilution %s + hedging term %s' % (ns(M_n, 10), ns(benefit, 8), ns(dilution, 8), ns(H0, 8)))
    scale = abs(benefit) + abs(dilution) + abs(H0) + mp.mpf('1e-30')
    record('%s: each government is at a maximum, and -Phi_1\'\' equals its formula' % label,
           m.max1 and all(close(r[s]['curv'], curv_f[s], mp.mpf('1e-12')) for s in 'GB'))
    record('%s: first-order condition gamma_1 (q_1 + q_1\' S_1) = q_1 gamma_2 in both states' % label,
           all(close(r[s]['g1']*MR[s], r[s]['q1']*r[s]['g2'], mp.mpf('1e-20')) for s in 'GB'))
    record('%s: envelope, D V_1 = -gamma_1 (q_1 - qbar_1) in both states' % label,
           all(abs(DV_n[s] + r[s]['g1']*Delta[s]) < tol*abs(r[s]['g1']*Delta[s]) + mp.mpf('1e-16') for s in 'GB'))
    record('%s: response D D_1 = substitution + income effect in both states' % label,
           all(close(DD_n[s], DD_f[s], tol) for s in 'GB'))
    Dq1_n = {s: dnum(lambda z, s=s: z['r'][s]['q1']) for s in 'GB'}
    record('%s: D q_1 = -(gamma_1 q_1\'^2/(-Phi_1\'\')) [1 + V_2 (q_1 - qbar_1)] in both states' % label,
           all(close(Dq1_n[s], -r[s]['g1']*q1p[s]**2/r[s]['curv']*(1 + r[s]['V2']*Delta[s]), tol) for s in 'GB'))
    record('%s: D q_0^S and D q_0^L equal their formulas' % label,
           abs(DqS_n - DqS_f) < tol*abs(DqS_f) + mp.mpf('1e-16') and close(DqL_n, DqL_f, tol))
    record('%s: equation (17), margin = gamma_0 (S_0 D q_0^S + L_0 D q_0^L) + H_0 with numerical price responses' % label,
           abs(M_n - g0*(S0*DqS_n + L0*DqL_n) - H0) < tol*scale)
    record('%s: margin = benefit + dilution + hedging term, each from its formula' % label, abs(M_n - M_f) < tol*scale)
    record('%s: hedging term = q_0^S w (1 - w) [gamma_1(-sigma) - gamma_1(sigma)][q_1(sigma) - q_1(-sigma)], w the weight of the high state, proportional to p_1' % label,
           abs(H0 - H0_two) < mp.mpf('1e-25'))
    if m.sure1:
        cov = E(lambda s: r[s]['g1']*r[s]['q1']) - E(lambda s: r[s]['g1'])*E(lambda s: r[s]['q1'])
        record('%s: with p_1 = 1 the hedging term is -beta Cov_0(gamma_1, q_1) and D q_0^S = 0' % label,
               abs(H0 + b*cov) < mp.mpf('1e-25') and abs(DqS_n) < mp.mpf('1e-16'))
    else:
        DqS_two = qS/m.v1*wG*wB*(r['B']['g1']/r['B']['p1'] - r['G']['g1']/r['G']['p1'])*(r['G']['q1'] - r['B']['q1'])
        dil_two = g0*b*L0*(E(lambda s: r[s]['p1']*Dq1_f[s]) - E(lambda s: r[s]['g1']*Delta[s]**2)/m.v1)
        record('%s: D q_0^S = (q_0^S/vbar_1) w (1 - w) [gamma_1/p_1 (-sigma) - gamma_1/p_1 (sigma)][q_1(sigma) - q_1(-sigma)], and the dilution is gamma_0 beta L_0 (E_0[p_1 D q_1] - E_0[gamma_1 (q_1 - qbar_1)^2]/vbar_1)' % label,
               abs(DqS_f - DqS_two) < mp.mpf('1e-25') and abs(dilution - dil_two) < mp.mpf('1e-25'))
    return dict(r=r, base=base, M=M_n, H0=H0, benefit=benefit, dilution=dilution, sub=sub, inc=inc, Dq1=Dq1_f,
                Delta=Delta, DqS=DqS_f, curv=curv_f, MR=MR, q1p=q1p)


def part_b():
    print('=' * 110)
    print('PART B (numerical). The default example with two states: beta = 0.95, y = 3, D_{-1} = 0.5, vbar_2 = 1.5')
    print('=' * 110)
    mp.mp.dps = 60
    out = {}
    for sure1 in (True, False):
        name = 'p_1 = 1' if sure1 else '0 < p_1 < 1 (vbar_1 = 2.5)'
        print(' Version: %s' % name)

        # ---- the margin and its pieces away from the optimum
        for (S0, L0, sig) in (('0.25', '0.15', '0.6'), ('0.35', '-0.10', '0.6'), ('0.30', '0.05', '0.15')):
            m = Default(sig, sure1)
            res = default_margin(m, mp.mpf(S0), mp.mpf(L0), '%s, test issue' % name)
            r = res['r']
            record('%s, test issue: q_1 is higher and gamma_1 lower in the high state, and the hedging term is positive' % name,
                   r['G']['q1'] > r['B']['q1'] and r['B']['g1'] > r['G']['g1'] and res['H0'] > 0)
            record('%s, test issue: the income effect raises D_1 in the high state and lowers it in the low state, and q_1 still falls in both' % name,
                   res['inc']['G'] > 0 > res['inc']['B'] and res['Dq1']['G'] < 0 and res['Dq1']['B'] < 0)
            thr = max(r[s]['V2']*(res['base']['qbar'] - r[s]['q1']) for s in 'GB')
            record('%s, test issue: V_2 (qbar_1 - q_1) is below beta vbar_2/4 = %s < 1 in both states (largest %s), so q_1 falls' % (
                name, ns(m.b*m.v2/4, 4), ns(thr, 4)), thr < m.b*m.v2/4 < 1)
            if not sure1:
                record('%s, test issue: the swap raises q_0^S, and gamma_1/p_1 is higher in the low state' % name,
                       res['DqS'] > 0 and r['B']['g1']/r['B']['p1'] > r['G']['g1']/r['G']['p1'])

        # ---- perfect foresight: Proposition 4
        m = Default(0, sure1)
        res = default_margin(m, mp.mpf('0.25'), mp.mpf('0.15'), '%s, no shock' % name)
        r = res['r']['G']
        prop4 = -res['base']['g0']*r['g1']*res['base']['qS']*res['q1p']['G']**2/r['curv']*mp.mpf('0.15')
        record('%s, no shock: the margin is that of Proposition 4 per unit of the swap, and the other two terms are zero' % name,
               close(res['M'], prop4, mp.mpf('1e-9')) and abs(res['H0']) < mp.mpf('1e-30') and abs(res['benefit']) < mp.mpf('1e-30'))
        S0e, L0e, H = m.optimum([mp.mpf('0.3'), mp.mpf('0.02')])
        record('%s, no shock: the optimal issue is all short (L_0* = %s) and the period-0 Hessian is negative definite' % (name, ns(L0e, 3)),
               abs(L0e) < mp.mpf('1e-15') and definite(H, 1))
        e0 = m.solve(S0e, mp.mpf(0))
        r = e0['r']['G']
        g0, g1, g2, V2, q1, p1 = e0['g0'], r['g1'], r['g2'], r['V2'], r['q1'], r['p1']
        q1p = -m.b*g2/m.v2
        MR = q1 + q1p*r['S1']
        cy = 1 - (g2*q1)**2/r['curv']
        cy_closed = (g1*(2 + V2) - g2)/(g1*(2 + V2) - g2 + q1*V2*g2)
        hh = mp.mpf('1e-8')
        mm = Default(hh, sure1)
        mm.guess = dict(m.guess)
        rr = mm.solve(S0e, mp.mpf(0))['r']
        cy_num = (rr['G']['c1'] - rr['B']['c1'])/(2*hh)
        qy_num = (rr['G']['q1'] - rr['B']['q1'])/(2*hh)
        gy_num = (rr['G']['g1'] - rr['B']['g1'])/(2*hh)
        print('   equilibrium without a shock: S_0 %s  c_0 %s  c_1 %s  c_2 %s  q_1 %s  p_1 %s  D_1 %s  V_2 %s' % (
            ns(S0e, 10), ns(e0['c0'], 8), ns(r['c1'], 8), ns(1/g2, 8), ns(q1, 8), ns(p1, 6), ns(r['D1'], 8), ns(V2, 8)))
        print('   dc_1/dy_1 = %s (numerical %s)   dq_1/dy_1 = %s   dgamma_1/dy_1 = %s' % (ns(cy, 10), ns(cy_num, 10), ns(qy_num, 8), ns(gy_num, 8)))
        record('%s: dc_1/dy_1 = 1 - (gamma_2 q_1)^2/(-Phi_1\'\') equals its closed form and the numerical derivative, and lies in (0, 1)' % name,
               close(cy, cy_closed, mp.mpf('1e-20')) and close(cy, cy_num, mp.mpf('1e-9')) and 0 < cy < 1)
        record('%s: dgamma_1/dy_1 = -gamma_1^2 dc_1/dy_1 < 0 and dq_1/dy_1 = q_1\' dD_1/dy_1 > 0' % name,
               close(gy_num, -g1**2*cy, mp.mpf('1e-9')) and close(qy_num, q1p*(-g1*g2*q1/r['curv']), mp.mpf('1e-9')) and qy_num > 0)
        K = g1*q1p**2/r['curv']
        if sure1:
            Lam = g1**2/g0*cy*V2
            record('%s: without a shock gamma_0 = gamma_1, so the leading-order issue is (dc_1/dy_1) log(c_2) sigma^2/c_1' % name,
                   close(g0, g1, mp.mpf('1e-15')) and close(Lam, cy*mp.log(1/g2)*g1, mp.mpf('1e-14')))
        else:
            gy, qy = -g1**2*cy, q1p*(-g1*g2*q1/r['curv'])
            Lam = -qy*(p1*gy + g0*S0e/m.v1*(gy - g1**2/r['V1']))/(g0*p1*K)
        print('   leading order: L_0*/sigma^2 = %s' % ns(Lam, 12))

        # ---- the optimal issue as the shock becomes small
        print('   sigma      sigma/y     S_0*            L_0*             L_0*/sigma^2     leading order    m_0*')
        errs, rows = [], []
        x0 = [S0e, mp.mpf('0.02')]
        for sig in ('0.6', '0.3', '0.15', '0.075', '0.0375', '0.01875'):
            m = Default(sig, sure1)
            S0s, L0s, H = m.optimum(x0)
            x0 = [S0s, L0s/4]
            ratio = L0s/mp.mpf(sig)**2
            errs.append(ratio - Lam)
            rows.append((sig, S0s, L0s, L0s/(S0s + L0s), m, H))
            print('   %-9s  %-9s  %-14s  %-15s  %-15s  %-15s  %s' % (sig, ns(mp.mpf(sig)/m.y, 4), ns(S0s, 10), ns(L0s, 10),
                                                                     ns(ratio, 10), ns(Lam, 10), ns(L0s/(S0s + L0s), 6)))
        record('%s: at every optimum the period-0 Hessian is negative definite and L_0* > 0' % name,
               all(definite(H, 1) and L0s > 0 for (_, _, L0s, _, _, H) in rows))
        signs = True
        for (_, S0s, L0s, _, mr, _) in rows:
            rs = mr.solve(S0s, L0s)['r']
            for s in 'GB':
                signs = signs and rs[s]['g2'] < (2 + rs[s]['V2'])*rs[s]['g1']
                signs = signs and (rs[s]['S1'] < 0 or rs[s]['g2'] <= rs[s]['g1'])
            signs = signs and rs['B']['g1'] > rs['G']['g1'] and rs['B']['D1'] > rs['G']['D1'] and rs['G']['q1'] > rs['B']['q1']
        record('%s: at every optimum gamma_2 < (2 + V_2) gamma_1 in both states, gamma_2 <= gamma_1 where the period-1 government '
               'sells new debt, and gamma_1 and D_1 are higher and q_1 lower in the low state' % name, signs)
        rat = [errs[i]/errs[i + 1] for i in range(len(errs) - 1)]
        print('   error of the leading order, ratio between successive rows: %s' % ', '.join(ns(v, 5) for v in rat))
        record('%s: L_0*/sigma^2 converges to the leading-order value, with an error of order sigma^2 (ratios near 4)' % name,
               abs(errs[-1]) < mp.mpf('2e-4')*abs(Lam) and all(mp.mpf('3.5') < v < mp.mpf('4.5') for v in rat[1:]))
        # the exact condition at the optimum, and a grid search around it
        sig, S0s, L0s, m0s, m, H = rows[1]
        res = default_margin(m, S0s, L0s, '%s, optimal issue at sigma = %s' % (name, sig))
        scale = abs(res['benefit']) + abs(res['dilution']) + abs(res['H0'])
        record('%s, optimal issue at sigma = %s: the margin is zero, hedging term = -(benefit + dilution)' % (name, sig),
               abs(res['M']) < mp.mpf('1e-9')*scale)
        if sure1:
            r = res['r']
            cov = (r['G']['g1']*r['G']['q1'] + r['B']['g1']*r['B']['q1'])/2 - (r['G']['g1'] + r['B']['g1'])*(r['G']['q1'] + r['B']['q1'])/4
            EDq = (res['Dq1']['G'] + res['Dq1']['B'])/2
            record('%s, optimal issue at sigma = %s: L_0* = Cov_0(gamma_1, q_1)/(gamma_0 E_0 D q_1)' % (name, sig),
                   close(L0s, cov/(res['base']['g0']*EDq), mp.mpf('1e-9')))
        best = m.phi0(S0s, L0s)
        worse, n = True, 0
        for i in range(-6, 7):
            for j in range(-6, 7):
                if i == 0 and j == 0:
                    continue
                try:
                    mg = Default(sig, sure1)
                    v = mg.phi0(S0s + mp.mpf(i)/20, L0s + mp.mpf(j)/20)
                except (ValueError, RuntimeError, ZeroDivisionError):
                    continue
                n += 1
                worse = worse and v < best
        record('%s, optimal issue at sigma = %s: no point of a grid of %d other issues does better' % (name, sig, n), worse and n > 100)
        trows = []
        if sure1:
            # ---- rows of Table 4: shocks up to 10 percent of the endowment
            entries = {'0.075': ('0.0016', '0.0016', '0.005'), '0.15': ('0.0064', '0.0065', '0.022'),
                       '0.225': ('0.0145', '0.0145', '0.049'), '0.3': ('0.0256', '0.0259', '0.088')}
            ok, cond, debt, sells = True, True, True, []
            xt = [S0e, mp.mpf('0.001')]
            print('   rows of Table 4:')
            print('   sigma/y   S_0*          L_0*          leading order  m_0*        D_1 high     D_1 low      S_1 high     S_1 low')
            for sig in ('0.075', '0.15', '0.225', '0.3'):
                mt = Default(sig, True)
                S0t, L0t, Ht = mt.optimum(xt)
                xt = [S0t, L0t]
                rt = mt.solve(S0t, L0t)['r']
                lead, m0t = Lam*mp.mpf(sig)**2, L0t/(S0t + L0t)
                e = [mp.mpf(v) for v in entries[sig]]
                ok = ok and definite(Ht, 1) and abs(L0t - e[0]) <= mp.mpf('5e-5') and abs(lead - e[1]) <= mp.mpf('5e-5') \
                    and abs(m0t - e[2]) <= mp.mpf('5e-4')
                debt = debt and rt['G']['D1'] > 0 and rt['B']['D1'] > 0
                sells.append(rt['G']['S1'] > 0 and rt['B']['S1'] > 0)
                # the condition gamma_2 < (2 + V_2) gamma_1 at 17 endowments from the low to the high state
                prev = None
                for k in range(-8, 9):
                    mk = Default(abs(mp.mpf(sig)*k/8), True)
                    mk.guess = dict(mt.guess)
                    rk = mk.period1(S0t, L0t, 'G' if k >= 0 else 'B')
                    cond = cond and mk.max1 and rk['g2'] < (2 + rk['V2'])*rk['g1']
                    if prev is not None:
                        cond = cond and rk['c1'] > prev['c1'] and rk['D1'] < prev['D1'] and rk['q1'] > prev['q1']
                    prev = rk
                trows.append((sig, S0t, L0t, lead, m0t))
                print('   %-8s  %-12s  %-12s  %-13s  %-10s  %-11s  %-11s  %-11s  %s' % (
                    ns(mp.mpf(sig)/m.y, 4), ns(S0t, 8), ns(L0t, 8), ns(lead, 8), ns(m0t, 6),
                    ns(rt['G']['D1'], 6), ns(rt['B']['D1'], 6), ns(rt['G']['S1'], 6), ns(rt['B']['S1'], 6)))
            record('Table 4, default example: L_0* exact, L_0* to leading order and m_0* exact round to the entries of the table '
                   '(sigma/y = 2.5, 5, 7.5, 10 percent), and every Hessian is negative definite', ok)
            record('Table 4, default example: in every row gamma_2 < (2 + V_2) gamma_1 at 17 endowments from the low to the high state, '
                   'and c_1 rises, D_1 falls and q_1 rises with the endowment', cond)
            record('Table 4, default example: D_1 is positive in both states in every row. The period-1 government sells new debt in both '
                   'states up to 7.5 percent, and at 10 percent it buys back debt in the high state', debt and sells == [True, True, True, False])
            d10 = rt['G']['D1']
            mt = Default('0.36', True)
            S0t, L0t, Ht = mt.optimum(xt)
            d12 = mt.solve(S0t, L0t)['r']['G']['D1']
            record('default example: in the high state D_1 is close to zero at 10 percent (%s) and negative at 12 percent (%s)' % (
                ns(d10, 3), ns(d12, 3)), 0 < d10 < mp.mpf('0.005') and d12 < 0)
        out[sure1] = (trows, Lam)
        print('   time so far %.0f s\n' % (time.time() - T_START))
    return out


# =====================================================================================================
# Part C: the nominal example, series solution in eta
# =====================================================================================================
def part_c():
    print('=' * 110)
    print('PART C (symbolic). The nominal example: series solution in eta of the exact first-order conditions')
    print('=' * 110)
    x, S0, L0, g, b, sg, D = sp.symbols('eta S0 L0 g beta sigma D')

    def tr(e, n):
        p = sp.Poly(sp.expand(e), x)
        return sum(c*x**k[0] for k, c in p.terms() if k[0] <= n)

    # period 2: Pi_2^3 (Pi_2 - 1) = eta D_1^2
    P2 = 1 + x*D**2 - 3*x**2*D**4
    h2 = 1 - x*D**2 + 4*x**2*D**4
    record('period 2: Pi_2 = 1 + eta D_1^2 - 3 eta^2 D_1^4 solves Pi_2^3 (Pi_2 - 1) = eta D_1^2 through eta^2',
           tr(P2**3*(P2 - 1) - x*D**2, 2) == 0 and tr(h2*P2 - 1, 2) == 0)
    q1f = b*h2
    l2p = tr(D*h2*h2, 1)                    # derivative of the period-2 loss over eta, T_2/Pi_2
    # period 1 in the state with need g = -s_1: lambda_pi = 1, loss (Pi_1 - 1)^2/2 + (eta/2)(T_1 + g)^2 + beta loss_2
    d0, d1, p1, p2 = sp.symbols('d0 d1 p1 p2')
    D1 = d0 + x*d1
    P1 = 1 + x*p1 + x**2*p2
    h1 = 1 - x*p1 + x**2*(p1**2 - p2)
    q1 = tr(q1f.subs(D, D1), 2)
    q1p = tr(sp.diff(q1f, D).subs(D, D1), 2)
    T1 = tr(h1*(S0 + q1*L0) - q1*D1, 2)
    focP = tr((P1 - 1)*P1**2 - x*(T1 + g)*(S0 + q1*L0), 2)
    focD = tr((T1 + g)*(q1 + q1p*(D1 - h1*L0)) - b*l2p.subs(D, D1), 1)
    s = {}
    s[d0] = sp.solve(focD.coeff(x, 0), d0)[0]
    s[p1] = sp.factor(sp.solve(focP.coeff(x, 1).subs(s), p1)[0])
    s[d1] = sp.factor(sp.solve(sp.expand(focD.coeff(x, 1).subs(s)), d1)[0])
    s[p2] = sp.factor(sp.solve(sp.expand(focP.coeff(x, 2).subs(s)), p2)[0])
    W = S0 + b*L0
    record('order zero, with g = -s_1: D_1 = T_1 + g = T_2 = (W_1 + g)/(1 + beta), with W_1 = S_0 + beta L_0',
           sp.simplify(s[d0] - (W + g)/(1 + b)) == 0)
    record('order one: Pi_1 - 1 = eta W_1 (W_1 + g)/(1 + beta) and Pi_2 - 1 = eta D_1^2',
           sp.simplify(s[p1] - W*(W + g)/(1 + b)) == 0)

    def state(gv):
        ss = {k: v.subs(g, gv) for k, v in s.items()}
        return dict(h1=h1.subs(ss), q1=q1.subs(ss), T1g=tr(T1.subs(ss), 0) + gv)

    G_, B_ = state(-sg), state(sg)
    qS = tr(b*(G_['h1'] + B_['h1'])/2, 2)
    qL = tr(b*(G_['h1']*G_['q1'] + B_['h1']*B_['q1'])/2, 2)
    u = sp.expand(qS/b - 1)
    qbar = tr(qL/b*(1 - u + u**2), 2)
    Dd = lambda f: sp.diff(f, L0) - qbar*sp.diff(f, S0)
    benefit = tr((S0 + qbar*L0)*Dd(qS), 2)
    dilution = tr(L0*(Dd(qL) - qbar*Dd(qS)), 2)
    hedge = tr(-b*x*(G_['T1g']*G_['h1']*(G_['q1'] - qbar) + B_['T1g']*B_['h1']*(B_['q1'] - qbar))/2, 2)
    record('the three terms of the margin vanish at orders zero and one in eta',
           all(sp.simplify(e.coeff(x, k)) == 0 for e in (benefit, dilution, hedge) for k in (0, 1)))
    for gv, nm in ((-sg, 'high'), (sg, 'low')):
        ss = {k: v.subs(g, gv) for k, v in s.items()}
        resp = tr(Dd((d0 + x*d1).subs(ss)), 1)
        record('%s state: D D_1 = (2 eta/(1 + beta)^3) [(W_1 - s_1)^2 + beta s_1 W_1] at lowest order, positive, so q_1 falls' % nm,
               sp.simplify(resp.coeff(x, 0)) == 0
               and sp.simplify(resp.coeff(x, 1) - 2*((W + gv)**2 - b*gv*W)/(1 + b)**3) == 0)
    record('spreads: q_1(sigma) - q_1(-sigma) = 4 beta eta sigma W_1/(1 + beta)^2 and gamma_1(-sigma) - gamma_1(sigma) = 2 lambda_T sigma/(1 + beta), at lowest order',
           sp.simplify(tr(G_['q1'] - B_['q1'], 1).coeff(x, 1) - 4*b*sg*W/(1 + b)**2) == 0
           and sp.simplify(B_['T1g'] - G_['T1g'] - 2*sg/(1 + b)) == 0)
    record('benefit/gamma_0 = eta^2 2 beta^2 W_1^2 (W_1^2 + 2 sigma^2)/(1 + beta)^3',
           sp.simplify(benefit.coeff(x, 2) - 2*b**2*W**2*(W**2 + 2*sg**2)/(1 + b)**3) == 0)
    record('dilution/gamma_0 = -eta^2 4 beta^2 L_0 W_1 (W_1^2 + (3 - beta) sigma^2)/(1 + beta)^4',
           sp.simplify(dilution.coeff(x, 2) + 4*b**2*L0*W*(W**2 + (3 - b)*sg**2)/(1 + b)**4) == 0)
    record('hedging term/lambda_pi = eta^2 2 beta^2 sigma^2 W_1/(1 + beta)^3',
           sp.simplify(hedge.coeff(x, 2) - 2*b**2*sg**2*W/(1 + b)**3) == 0)
    # without a shock the first two are the two terms of (22) per unit of the swap
    Dbar = W/(1 + b)
    pf = 2*b**2*Dbar**2*W/(1 + b)**2*((1 + b)*W - 2*L0)
    record('sigma = 0: benefit + dilution is the margin (22) of Proposition 5 per unit of the swap, with D_1 = W_1/(1 + beta)',
           sp.simplify((benefit.coeff(x, 2) + dilution.coeff(x, 2)).subs(sg, 0) - pf) == 0)
    # the bracket when sigma^2 is of order eta: T_0 = D_1 = W_1/(1 + beta) at lowest order
    vt = sp.Symbol('sv')
    T0 = Dbar
    hedge_per_g0 = 2*b**2*sg**2*W/((1 + b)**3*x*T0)           # hedging term over gamma_0 = lambda_pi eta T_0, over eta^2
    simple = 2*b**2*Dbar**2*W/(1 + b)**2*((1 + b)*W*(1 + vt) - 2*L0)
    record('the hedging term is sv times the benefit at sigma = 0, with sv = sigma^2/((1 + beta)^3 eta T_0^4) and T_0 = W_1/(1 + beta)',
           sp.simplify(hedge_per_g0/(2*b**2*W**4/(1 + b)**3) - sg**2/((1 + b)**3*x*Dbar**4)) == 0)
    record('sigma^2 of order eta: margin/gamma_0 = eta^2 [2 beta^2 D_1^2 W_1/(1 + beta)^2] [(1 + beta) W_1 (1 + sv) - 2 L_0]',
           sp.simplify(pf + hedge_per_g0 - simple.subs(vt, sg**2/((1 + b)**3*x*Dbar**4))) == 0)
    L0s = (1 + b)*W*(1 + vt)/2
    m0 = L0s/(W + (1 - b)*L0s)
    record('the bracket vanishes at L_0* = (1 + beta) W_1 (1 + sv)/2 = (1 + beta)^2 T_0/2 + sigma^2/(2 (1 + beta) eta T_0^3)',
           sp.simplify(L0s.subs(vt, sg**2/((1 + b)**3*x*Dbar**4)) - (1 + b)**2*Dbar/2 - sg**2/(2*(1 + b)*x*Dbar**3)) == 0)
    record('there m_0* = (1 + beta)(1 + sv)/(3 - beta^2 + (1 - beta^2) sv)',
           sp.simplify(m0 - (1 + b)*(1 + vt)/(3 - b**2 + (1 - b**2)*vt)) == 0)
    record('m_0* exceeds one when sv > (1 - beta)(2 + beta)/(beta (1 + beta))',
           sp.simplify(sp.solve(sp.Eq((1 + b)*(1 + vt), 3 - b**2 + (1 - b**2)*vt), vt)[0] - (1 - b)*(2 + b)/(b*(1 + b))) == 0)
    print('   time so far %.0f s\n' % (time.time() - T_START))


# =====================================================================================================
# Part D: the nominal example, exact
# =====================================================================================================
class Nominal:
    """Nominal example with lambda_pi = 1 and eta = lambda_T/lambda_pi: loss (Pi_t - 1)^2/2 + (eta/2) T_t^2,
    and in period 1 the tax cost is (eta/2)(T_1 - s_1)^2, with s_1 = sigma in the high state (G) and
    s_1 = -sigma in the low state (B)."""

    H_IN, TOL_IN = mp.mpf('1e-18'), mp.mpf('1e-34')
    H_OUT, TOL_OUT = mp.mpf('1e-13'), mp.mpf('1e-22')

    def __init__(self, beta, eta, Dm1, sigma):
        self.b, self.eta, self.Dm1, self.sig = [mp.mpf(v) for v in (beta, eta, Dm1, sigma)]
        self.g1 = {}
        self.min1 = True

    def need(self, s):
        return -self.sig if s == 'G' else self.sig

    def period2(self, D1):
        eta = self.eta
        (P2,), F2, _ = newton(lambda P: (P - 1)**2/2 + eta/2*(D1/P)**2, [1 + eta*D1**2], self.H_IN, self.TOL_IN, -1)
        return P2, F2

    def loss1(self, P1, D1, S0, L0, s):
        P2, F2 = self.period2(D1)
        q1 = self.b/P2
        T1 = (S0 + q1*L0)/P1 - q1*D1
        return (P1 - 1)**2/2 + self.eta/2*(T1 + self.need(s))**2 + self.b*F2

    def period1(self, S0, L0, s):
        b, eta = self.b, self.eta
        W = S0 + b*L0
        x0 = self.g1.get(s) or (1 + eta*W*(W + self.need(s))/(1 + b), (W + self.need(s))/(1 + b))
        (P1, D1), F1, H = newton(lambda P, d: self.loss1(P, d, S0, L0, s), x0, self.H_IN, self.TOL_IN, -1)
        self.g1[s] = (P1, D1)
        self.min1 = self.min1 and definite(H, -1)
        P2, _ = self.period2(D1)
        q1 = b/P2
        T1 = (S0 + q1*L0)/P1 - q1*D1
        return dict(P1=P1, D1=D1, P2=P2, q1=q1, h1=1/P1, T1=T1, g1=eta*(T1 + self.need(s)), F1=F1)

    def solve(self, P0, S0, L0):
        r = {s: self.period1(S0, L0, s) for s in 'GB'}
        qS = self.b*(r['G']['h1'] + r['B']['h1'])/2
        qL = self.b*(r['G']['h1']*r['G']['q1'] + r['B']['h1']*r['B']['q1'])/2
        T0 = self.Dm1/P0 - qS*S0 - qL*L0
        loss = (P0 - 1)**2/2 + self.eta/2*T0**2 + self.b*(r['G']['F1'] + r['B']['F1'])/2
        return dict(r=r, qS=qS, qL=qL, qbar=qL/qS, T0=T0, g0=self.eta*T0, loss=loss)

    def loss0(self, P0, S0, L0):
        return self.solve(P0, S0, L0)['loss']

    def optimum(self, x0):
        x, F, H = newton(self.loss0, x0, self.H_OUT, self.TOL_OUT, -1)
        return x, H


def nominal_margin(m, S0, L0, label):
    """The margin along the swap at the issue (S0, L0), with Pi_0 chosen optimally, and its three terms."""
    b, eta, sg = m.b, m.eta, m.sig
    (P0,), _, _ = newton(lambda P: m.loss0(P, S0, L0), [1 + eta*m.Dm1**2/(1 + b + b*b)], m.H_OUT, m.TOL_OUT, -1)
    base = m.solve(P0, S0, L0)
    r, qS, qL, qbar, g0 = base['r'], base['qS'], base['qL'], base['qbar'], base['g0']
    hs = mp.mpf('1e-11')
    keep = dict(m.g1)
    plus = m.solve(P0, S0 - qbar*hs, L0 + hs)
    m.g1 = dict(keep)
    minus = m.solve(P0, S0 + qbar*hs, L0 - hs)
    m.g1 = dict(keep)
    dnum = lambda f: (f(plus) - f(minus))/(2*hs)
    M = -dnum(lambda z: z['loss'])                      # derivative of the value, at the optimal Pi_0
    DqS, DqL = dnum(lambda z: z['qS']), dnum(lambda z: z['qL'])
    Dq1 = {s: dnum(lambda z, s=s: z['r'][s]['q1']) for s in 'GB'}
    H0 = -b*(r['G']['g1']*r['G']['h1']*(r['G']['q1'] - qbar) + r['B']['g1']*r['B']['h1']*(r['B']['q1'] - qbar))/2
    benefit = g0*(S0 + qbar*L0)*DqS
    dilution = g0*L0*(DqL - qbar*DqS)
    W = S0 + b*L0
    lead = dict(benefit=g0*eta**2*2*b**2*W**2*(W**2 + 2*sg**2)/(1 + b)**3,
                dilution=-g0*eta**2*4*b**2*L0*W*(W**2 + (3 - b)*sg**2)/(1 + b)**4,
                hedge=eta**2*2*b**2*sg**2*W/(1 + b)**3)
    scale = abs(benefit) + abs(dilution) + abs(H0)
    print('   %s: eta = %s, S_0 = %s, L_0 = %s, sigma = %s' % (label, ns(eta, 4), ns(S0, 5), ns(L0, 5), ns(sg, 4)))
    print('      margin %s = benefit %s + dilution %s + hedging term %s' % (ns(M, 10), ns(benefit, 8), ns(dilution, 8), ns(H0, 8)))
    print('      ratio to the lowest order: benefit %s, dilution %s, hedging term %s' % (
        ns(benefit/lead['benefit'], 8), ns(dilution/lead['dilution'], 8), ns(H0/lead['hedge'], 8)))
    record('%s, eta = %s: equation (17), margin = benefit + dilution + hedging term' % (label, ns(eta, 4)),
           abs(M - benefit - dilution - H0) < mp.mpf('1e-8')*scale and m.min1)
    wG = r['G']['h1']/(r['G']['h1'] + r['B']['h1'])
    record('%s, eta = %s: hedging term = q_0^S w (1 - w) [gamma_1(-sigma) - gamma_1(sigma)][q_1(sigma) - q_1(-sigma)], w the weight of the high state, proportional to h_1' % (label, ns(eta, 4)),
           abs(H0 - qS*wG*(1 - wG)*(r['B']['g1'] - r['G']['g1'])*(r['G']['q1'] - r['B']['q1'])) < mp.mpf('1e-30'))
    record('%s, eta = %s: q_1 is higher and gamma_1 lower in the high state, the hedging term is positive, and q_1 falls in both states' % (label, ns(eta, 4)),
           r['G']['q1'] > r['B']['q1'] and r['B']['g1'] > r['G']['g1'] and H0 > 0 and Dq1['G'] < 0 and Dq1['B'] < 0)
    return dict(b=benefit/lead['benefit'] - 1, d=dilution/lead['dilution'] - 1, h=H0/lead['hedge'] - 1)


def part_d():
    print('=' * 110)
    print('PART D (numerical). The nominal example with two states: beta = 0.95, D_{-1} = 0.5, lambda_pi = 1')
    print('=' * 110)
    mp.mp.dps = 70
    b, Dm1 = mp.mpf('0.95'), mp.mpf('0.5')
    S = 1 + b + b*b
    Dbar = Dm1/S                           # D_1 = T_t of part 1 of Proposition 5, at lowest order

    # ---- the three terms at a test issue, as eta goes to zero
    print(' The three terms at a test issue')
    for (S0, L0, sig) in (('0.05', '0.30', '0.02'), ('0.20', '0.10', '0.06')):
        errs = []
        for eta in ('0.04', '0.02', '0.01', '0.005'):
            m = Nominal(b, eta, Dm1, sig)
            errs.append(nominal_margin(m, mp.mpf(S0), mp.mpf(L0), 'test issue'))
        for key, name in (('b', 'benefit'), ('d', 'dilution'), ('h', 'hedging term')):
            rat = [errs[i][key]/errs[i + 1][key] for i in range(3)]
            record('test issue (S_0, L_0, sigma) = (%s, %s, %s): the %s converges to its lowest order, error of order eta (last error %s, ratios %s)' % (
                S0, L0, sig, name, ns(errs[-1][key], 3), ', '.join(ns(v, 4) for v in rat)),
                abs(errs[-1][key]) < mp.mpf('0.02') and all(mp.mpf('1.7') < v < mp.mpf('2.3') for v in rat))
    print('   time so far %.0f s\n' % (time.time() - T_START))

    # ---- the optimal maturity
    print(' The optimal issue. Scaled variance sv = sigma^2/((1 + beta)^3 eta T_0^4), T_0 = D_{-1}/(1 + beta + beta^2)')
    print('   eps        sv        sigma/T_0  S_0*             L_0*            m_0* exact     m_0* formula   difference')
    table = {}
    for vt in ('0', '0.05', '0.2', '0.5'):
        vt_ = mp.mpf(vt)
        mform = (1 + b)*(1 + vt_)/(3 - b*b + (1 - b*b)*vt_)
        errs = []
        for eps in ('0.02', '0.01', '0.005', '0.0025'):
            eta = mp.mpf(eps)/Dm1**2
            sig = mp.sqrt(vt_*(1 + b)**3*eta)*Dbar**2
            m = Nominal(b, eta, Dm1, sig)
            W1 = (1 + b)*Dbar
            L0g = (1 + b)*W1*(1 + vt_)/2
            x, H = m.optimum([1 + eta*Dm1**2/S, W1 - b*L0g, L0g])
            S0s, L0s = x[1], x[2]
            m0 = L0s/(S0s + L0s)
            errs.append(m0 - mform)
            table[(vt, eps)] = (S0s, L0s, m0, definite(H, -1) and m.min1)
            print('   %-9s  %-8s  %-9s  %-15s  %-14s  %-13s  %-13s  %s' % (eps, vt, ns(sig/Dbar, 4), ns(S0s, 10), ns(L0s, 10),
                                                                          ns(m0, 8), ns(mform, 8), ns(m0 - mform, 3)))
        rat = [errs[i]/errs[i + 1] for i in range(3)]
        # The error is a eps + b eps^2, so the ratio between successive rows tends to 2 as eps is halved.
        # The test asks that the error shrinks, that the ratios approach 2 monotonically, and that the last
        # ratio is within 0.1 of 2.
        gap = [abs(v - 2) for v in rat]
        record('sv = %s: the exact m_0* converges to the formula, error of order eps (last error %s, ratios %s tending to 2), and every Hessian is positive definite' % (
            vt, ns(errs[-1], 3), ', '.join(ns(v, 4) for v in rat)),
            abs(errs[-1]) < mp.mpf('2e-3') and all(abs(errs[i + 1]) < abs(errs[i]) for i in range(3))
            and gap[0] > gap[1] > gap[2] and gap[2] < mp.mpf('0.1')
            and all(table[(vt, e)][3] for e in ('0.02', '0.01', '0.005', '0.0025')))
    thr = (1 - b)*(2 + b)/(b*(1 + b))
    record('S_0* is negative (m_0* > 1) exactly for the values of sv above (1 - beta)(2 + beta)/(beta (1 + beta)) = %s' % ns(thr, 4),
           all((table[(vt, '0.0025')][0] < 0) == (mp.mpf(vt) > thr) for vt in ('0', '0.05', '0.2', '0.5')))
    print('   time so far %.0f s\n' % (time.time() - T_START))

    # ---- rows for Table 4: eps = 0.025, the shock in percent of the taxes of part 1 of Proposition 5
    print(' Rows for the table: eps = 0.025, sigma in percent of T_0 = D_{-1}/(1 + beta + beta^2)')
    print('   sigma/T_0  sv            S_0*            L_0*            m_0* exact   m_0* formula')
    eps = mp.mpf('0.025')
    eta = eps/Dm1**2
    rows = []
    for pct in ('0', '1', '2', '5', '10'):
        sig = mp.mpf(pct)/100*Dbar
        vt_ = sig**2/((1 + b)**3*eta*Dbar**4)
        mform = (1 + b)*(1 + vt_)/(3 - b*b + (1 - b*b)*vt_)
        m = Nominal(b, eta, Dm1, sig)
        W1 = (1 + b)*Dbar
        L0g = (1 + b)*W1*(1 + vt_)/2
        x, H = m.optimum([1 + eta*Dm1**2/S, W1 - b*L0g, L0g])
        rows.append((pct, vt_, x[1], x[2], x[2]/(x[1] + x[2]), mform, definite(H, -1)))
        print('   %-9s  %-12s  %-14s  %-14s  %-11s  %s' % (pct + ' pct', ns(vt_, 6), ns(x[1], 8), ns(x[2], 8), ns(x[2]/(x[1] + x[2]), 6), ns(mform, 6)))
    record('table rows: without a shock the exact m_0* is 0.920, the entry of Table 3 at eps = 0.025',
           abs(rows[0][4] - mp.mpf('0.920')) < mp.mpf('5e-4'))
    record('table rows: the exact m_0* rises with the shock and stays within 0.01 of the formula, and every Hessian is positive definite',
           all(rows[i][4] < rows[i + 1][4] for i in range(4)) and all(abs(r[4] - r[5]) < mp.mpf('0.01') and r[6] for r in rows))
    entries = {'0': ('0', '0.920', '0.930'), '1': ('0.004', '0.924', '0.934'), '2': ('0.018', '0.937', '0.945'),
               '5': ('0.110', '1.021', '1.026'), '10': ('0.439', '1.316', '1.311')}
    record('Table 4, nominal example: the scaled variance, m_0* exact and m_0* to leading order round to the entries of the table (sigma/T_0 = 0, 1, 2, 5, 10 percent)',
           all(abs(r[1] - mp.mpf(entries[r[0]][0])) <= mp.mpf('5e-4') and abs(r[4] - mp.mpf(entries[r[0]][1])) <= mp.mpf('5e-4')
               and abs(r[5] - mp.mpf(entries[r[0]][2])) <= mp.mpf('5e-4') for r in rows))
    record('the text: at 5 percent of taxes the hedging term is 11 percent of the benefit (sv = 0.11) and the exact maturity is 0.10 above its value without the shock',
           abs(rows[3][1] - mp.mpf('0.11')) < mp.mpf('5e-3') and abs(rows[3][4] - rows[0][4] - mp.mpf('0.10')) < mp.mpf('5e-3'))
    print('   time so far %.0f s\n' % (time.time() - T_START))
    return rows


def main():
    part_a()
    rows_b = part_b()
    part_c()
    part_d()
    print('=' * 110)
    print('Rows for the table, default example (p_1 = 1): sigma/y, S_0* exact, L_0* exact, L_0* to leading order, m_0* exact')
    rows, Lam = rows_b[True]
    for (sig, S0t, L0t, lead, m0t) in rows:
        print('   %-8s  %-10s  %-11s  %-11s  %s' % (ns(mp.mpf(sig)/3, 4), ns(S0t, 6), ns(L0t, 6), ns(lead, 6), ns(m0t, 5)))
    failed = [lab for lab, ok in CHECKS if not ok]
    print('\n%d of %d checks passed' % (len(CHECKS) - len(failed), len(CHECKS)))
    for lab in failed:
        print('   FAILED: ' + lab)
    print('ALL CHECKS PASSED' if not failed else 'SOME CHECKS FAILED')
    print('run time %.0f s' % (time.time() - T_START))


if __name__ == '__main__':
    main()
