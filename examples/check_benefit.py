"""Checks of Lemma 3: the benefit of nominal debt in terms of the payoff u(T, h).

Setting: debt of one denomination, risk-neutral lenders, no default, a repayment rate h_t that
each government chooses, payoff u(T_t, h_t), three periods (Section 2 of the paper).

Claim (Lemma 3). Along a neutral lengthening,
    dh1/dm0 = [ (q1 + S1 q1')(u_Th + W1 u_TT) + gamma1 L0 q1' ] / (u_hh + 2 W1 u_Th + W1^2 u_TT) * dD1/dm0,
with q1' = dq1/dD1, the derivatives of u at the period-1 optimum, and a negative denominator, and
    q1' = -beta [gamma2 - h2 (u_Th + D1 u_TT)] / [-(u_hh + 2 D1 u_Th + D1^2 u_TT)]   at the period-2 optimum.

Part A  symbolic (sympy): two derivations by different routes, and the special cases.
Part B  numerical (mpmath, 50 digits): exact solutions of the period-2 and period-1 problems,
        finite differences along a neutral lengthening, at L0 = 0, L0 > 0 and L0 < 0.
Part C  numerical: the margin dV0hat/dm0 from the full three-period equilibrium, for the nominal
        example and for the two haircut cases of Appendix B.5.
No derivative of the solution is taken from the formulas under test."""
import sys
import sympy as sp
import mpmath as mp

mp.mp.dps = 50
OK = []          # (label, passed)


def record(label, passed):
    OK.append((label, bool(passed)))
    print(('   PASS  ' if passed else '   FAIL  ') + label)


# =====================================================================================
# Part A: symbolic
# =====================================================================================
print('=' * 100)
print('PART A  symbolic derivations')
print('=' * 100)

uTT, uTh, uhh, gam, q, qp, qpp, v2pp = sp.symbols('u_TT u_Th u_hh gamma q qp qpp v2pp')
S0, L0, h, D, beta = sp.symbols('S0 L0 h D beta')
W = S0 + q * L0                      # burden at the going price
MR = q + qp * (D - h * L0)           # q1 + S1 dq1/dD1, with S1 = D1 - h1 L0
C = uTh + W * uTT
den = uhh + 2 * W * uTh + W**2 * uTT
target = (MR * C + gam * L0 * qp) / den

# --- A1. Route 1: the Slutsky block of the inverse bordered Hessian (Lemma 2 of the paper) ---
# x1 = (h1, T1, D1); Lagrangian u(T,h) + beta V2(D) + gamma g1, g1 = T + q(D)(D - h L0) - h S0.
A = sp.Matrix([[uhh, uTh, -gam * qp * L0],
               [uTh, uTT, 0],
               [-gam * qp * L0, 0, beta * v2pp + gam * (qpp * (D - h * L0) + 2 * qp)]])
J = sp.Matrix([[-W, 1, MR]])
B = sp.Matrix(sp.BlockMatrix([[A, J.T], [J, sp.zeros(1, 1)]]))
Sig = B.inv()[:3, :3]
ratio1 = sp.simplify(Sig[0, 2] / Sig[2, 2])        # (Sigma_1)_hD / (Sigma_1)_DD = dh1/dD1 along the lengthening
print('A1. Route 1 (Slutsky matrix).  (Sigma_1)_hD/(Sigma_1)_DD - formula =', sp.simplify(ratio1 - target))
record('A1 Slutsky-matrix route gives the formula of Lemma 3', sp.simplify(ratio1 - target) == 0)
# sign of (Sigma_1)_DD: equals den / det of the reduced Hessian
PhiDD = A[2, 2] + MR**2 * uTT
PhihD = -MR * C - gam * qp * L0
detH = sp.expand(den * PhiDD - PhihD**2)
record('A1 (Sigma_1)_DD = (u_hh + 2W u_Th + W^2 u_TT)/det of the reduced Hessian',
       sp.simplify(Sig[2, 2] - den / detH) == 0)

# --- A2. Route 2: demand for repayment in the within-period problem, then the chain rule ---
# Within period 1 the government chooses h given the burden W (the price of repayment in taxes)
# and the proceeds P = q1 D1 (its income): max_h u(h W - P, h).  A general quadratic u has an
# arbitrary 2-jet at any point, and the comparative statics depend on the 2-jet only, so the
# closed form for the quadratic proves the identity for every smooth u.
aT, ah, aTT, aTh, ahh, Wv, P = sp.symbols('a_T a_h a_TT a_Th a_hh W P')
Tq = h * Wv - P
uq = aT * Tq + ah * h + aTT * Tq**2 / 2 + aTh * Tq * h + ahh * h**2 / 2
hstar = sp.solve(sp.diff(uq, h), h)[0]                      # demand for repayment h(W, P)
dh_dW, dh_dP = sp.diff(hstar, Wv), sp.diff(hstar, P)
gam_star = -(aT + aTT * (hstar * Wv - P) + aTh * hstar)     # gamma = -u_T at the optimum
# along a neutral lengthening: dW = L0 q1' dD1 (the direct effect is zero), dP = (q1 + q1' D1) dD1
route2 = dh_dW * L0 * qp + dh_dP * (q + qp * D)
target2 = ((q + qp * (D - hstar * L0)) * (aTh + Wv * aTT) + gam_star * L0 * qp) / (ahh + 2 * Wv * aTh + Wv**2 * aTT)
print('A2. Route 2 (demand for repayment).  dh/dD1 - formula =', sp.simplify(route2 - target2))
record('A2 two-stage route gives the same formula', sp.simplify(route2 - target2) == 0)
# income and price effects of the within-period problem
record('A2 income effect dh/dP = (u_Th + W u_TT)/(u_hh + 2W u_Th + W^2 u_TT)',
       sp.simplify(dh_dP - (aTh + Wv * aTT) / (ahh + 2 * Wv * aTh + Wv**2 * aTT)) == 0)

# --- A3. Period 2: the slope of q1 = beta h2(D1) ---
h2 = sp.solve(sp.diff(uq.subs({Wv: D, P: 0}), h), h)[0]     # max_h u(h D, h)
dh2 = sp.diff(h2, D)
uT2 = aT + aTT * h2 * D + aTh * h2
form2 = (uT2 + h2 * (aTh + D * aTT)) / (-(ahh + 2 * D * aTh + D**2 * aTT))
print('A3. Period 2.  dh2/dD1 - formula =', sp.simplify(dh2 - form2))
record('A3 dq1/dD1 = -beta[gamma2 - h2(u_Th + D1 u_TT)]/[-(u_hh + 2 D1 u_Th + D1^2 u_TT)]', sp.simplify(dh2 - form2) == 0)

# --- A4. willingness to pay rho = u_h/(-u_T): u_Th + W u_TT = gamma * d rho/dT at rho = W ---
T = sp.Symbol('T')
uf = sp.Function('u')(T, h)
rho = sp.diff(uf, h) / (-sp.diff(uf, T))
lhs = sp.diff(rho, T) * (-sp.diff(uf, T))
rhs = sp.diff(uf, T, h) + rho * sp.diff(uf, T, 2)
record('A4 u_Th + W u_TT = gamma d(u_h/(-u_T))/dT where W = u_h/(-u_T)', sp.simplify(lhs - rhs) == 0)

# --- A5. special cases ---
lam_pi, lam_T, y, chi = sp.symbols('lambda_pi lambda_T y chi', positive=True)
# (i) separable: u = -f(h) - b(T)
f, b = sp.Function('f'), sp.Function('b')
usep = -f(h) - b(T)
record('A5 separable payoff: u_Th + W u_TT = -W b"(T)',
       sp.simplify(sp.diff(usep, T, h) + Wv * sp.diff(usep, T, 2) + Wv * sp.diff(b(T), T, 2)) == 0)
# (ii) resource cost: u = U(y - T - k(h))
U, k = sp.Function('U'), sp.Function('k')
ures = U(y - T - k(h))
rho_res = sp.simplify(sp.diff(ures, h) / (-sp.diff(ures, T)))
record('A5 resource cost u = U(y - T - k(h)): u_h/(-u_T) = -k\'(h), independent of T', sp.simplify(rho_res + sp.diff(k(h), h)) == 0)
Cres = sp.diff(ures, T, h) + rho_res * sp.diff(ures, T, 2)
record('A5 resource cost: u_Th + W u_TT = 0 at every optimum', sp.simplify(Cres.doit()) == 0)
# (iii) haircut with an output cost, Appendix B.5: u = log(y - T - chi y (1-h)^2)
uB5 = sp.log(y - T - chi * y * (1 - h)**2)
rhoB5 = sp.simplify(sp.diff(uB5, h) / (-sp.diff(uB5, T)))
record('A5 output-cost haircut: u_h/(-u_T) = 2 chi y (1-h)', sp.simplify(rhoB5 - 2 * chi * y * (1 - h)) == 0)
CB5 = sp.simplify(sp.diff(uB5, T, h) + rhoB5 * sp.diff(uB5, T, 2))
denB5 = sp.simplify(sp.diff(uB5, h, 2) + 2 * rhoB5 * sp.diff(uB5, T, h) + rhoB5**2 * sp.diff(uB5, T, 2))
record('A5 output-cost haircut: u_Th + W u_TT = 0', CB5 == 0)
record('A5 output-cost haircut: gamma/[-(u_hh + 2W u_Th + W^2 u_TT)] = 1/(2 chi y)',
       sp.simplify(-sp.diff(uB5, T) / (-denB5) - 1 / (2 * chi * y)) == 0)
# (iv) quadratic loss (21) of the nominal example and the separable haircut
uq21 = -lam_pi * (1 / h - 1)**2 / 2 - lam_T * T**2 / 2
record('A5 quadratic loss (21): u_Th + W u_TT = -lambda_T W',
       sp.simplify(sp.diff(uq21, T, h) + Wv * sp.diff(uq21, T, 2) + lam_T * Wv) == 0)
# (v) inflation cost a(T)(Pi-1)^2
a = sp.Function('a')
ua = -lam_pi * a(T) * (1 / h - 1)**2 / 2 - lam_T * T**2 / 2
rho_a = sp.diff(ua, h) / (-sp.diff(ua, T))
Ca = sp.diff(ua, T, h) + rho_a * sp.diff(ua, T, 2)
ea = T * sp.diff(a(T), T) / a(T)
Ca_claim = rho_a * (lam_T * (ea - 1) + lam_pi * (1 / h - 1)**2 / 2 * (sp.diff(a(T), T)**2 / a(T) - sp.diff(a(T), T, 2)))
record('A5 weight a(T): u_Th + W u_TT = W[lambda_T(e_a - 1) + (lambda_pi/2)(Pi-1)^2(a\'^2/a - a")]',
       sp.simplify((Ca - Ca_claim).doit()) == 0)


# =====================================================================================
# Part B: numerical, exact solutions and finite differences
# =====================================================================================
print()
print('=' * 100)
print('PART B  numerical check of the response of the period-1 government (50 digits, no approximation)')
print('=' * 100)

Ts, hs = sp.symbols('T h')
BETA = mp.mpf('0.95')


class Model:
    """Three-period model with payoff expr(T, h), risk-neutral lenders, no default."""

    def __init__(self, name, expr, hguess='0.98'):
        self.name = name
        d = {'u': expr, 'uT': sp.diff(expr, Ts), 'uh': sp.diff(expr, hs), 'uTT': sp.diff(expr, Ts, 2),
             'uTh': sp.diff(expr, Ts, hs), 'uhh': sp.diff(expr, hs, 2)}
        self.f = {key: sp.lambdify((Ts, hs), val, 'mpmath') for key, val in d.items()}
        self.hguess = mp.mpf(hguess)
        self._c2 = {}

    # ---- period 2: max_h u(h D, h) ----
    def p2(self, D):
        if D in self._c2:
            return self._c2[D]
        f = self.f
        F = lambda x: f['uT'](x * D, x) * D + f['uh'](x * D, x)
        dF = lambda x: D**2 * f['uTT'](x * D, x) + 2 * D * f['uTh'](x * D, x) + f['uhh'](x * D, x)
        x = self.hguess
        for _ in range(200):
            step = F(x) / dF(x)
            x = x - step
            if abs(step) < mp.mpf(10)**(-(mp.mp.dps - 6)):
                break
        else:
            raise RuntimeError('period 2 did not converge')
        assert dF(x) < 0, 'period-2 second-order condition fails'
        out = (x, f['u'](x * D, x))
        self._c2[D] = out
        return out

    def h2(self, D):
        return self.p2(D)[0]

    def V2(self, D):
        return self.p2(D)[1]

    def q1(self, D):
        return BETA * self.h2(D)

    def dq1(self, D, e=mp.mpf('1e-9')):           # numerical slope of q1 (five-point stencil), not the formula
        return (-self.q1(D + 2 * e) + 8 * self.q1(D + e) - 8 * self.q1(D - e) + self.q1(D - 2 * e)) / (12 * e)

    # ---- period 1: max_{h, D} u(h S0 - q1(D)(D - h L0), h) + beta V2(D) ----
    def obj1(self, x, D, S0, L0):
        return self.f['u'](x * S0 - self.q1(D) * (D - x * L0), x) + BETA * self.V2(D)

    def grad1(self, x, D, S0, L0, e=mp.mpf('1e-14')):
        return [(self.obj1(x + e, D, S0, L0) - self.obj1(x - e, D, S0, L0)) / (2 * e),
                (self.obj1(x, D + e, S0, L0) - self.obj1(x, D - e, S0, L0)) / (2 * e)]

    def foc1(self, x, D, S0, L0):
        f = self.f
        q, qd = self.q1(D), self.dq1(D)
        T1 = x * S0 - q * (D - x * L0)
        h2 = self.h2(D)
        return [f['uT'](T1, x) * (S0 + q * L0) + f['uh'](T1, x),
                -f['uT'](T1, x) * (q + qd * (D - x * L0)) + BETA * f['uT'](h2 * D, h2) * h2]

    def p1(self, S0, L0, guess):
        sol = mp.findroot(lambda x, D: self.foc1(x, D, S0, L0), guess, tol=mp.mpf(10)**(-(mp.mp.dps + 10)), maxsteps=100)
        x, D = sol[0], sol[1]
        g = self.grad1(x, D, S0, L0)       # the first-order conditions, from the objective alone
        assert max(abs(g[0]), abs(g[1])) < mp.mpf(10)**(-(mp.mp.dps // 2 - 3)), ('gradient of the period-1 objective', g)
        return x, D

    def V1(self, S0, L0, guess):
        x, D = self.p1(S0, L0, guess)
        return self.obj1(x, D, S0, L0), x, D


def bordered_slutsky(m, x, D, S0, L0):
    """Sigma_1 of Lemma 2, built numerically: rows and columns (h1, T1, D1)."""
    f = m.f
    e = mp.mpf('1e-10')
    q, qd = m.q1(D), m.dq1(D)
    qdd = (m.q1(D + e) - 2 * q + m.q1(D - e)) / e**2
    v2dd = (m.V2(D + e) - 2 * m.V2(D) + m.V2(D - e)) / e**2
    T1 = x * S0 - q * (D - x * L0)
    g = -f['uT'](T1, x)
    Wb = S0 + q * L0
    mr = q + qd * (D - x * L0)
    Am = mp.matrix([[f['uhh'](T1, x), f['uTh'](T1, x), -g * qd * L0],
                    [f['uTh'](T1, x), f['uTT'](T1, x), 0],
                    [-g * qd * L0, 0, BETA * v2dd + g * (qdd * (D - x * L0) + 2 * qd)]])
    Bm = mp.zeros(4, 4)
    Jm = [-Wb, 1, mr]
    for i in range(3):
        for j in range(3):
            Bm[i, j] = Am[i, j]
        Bm[i, 3] = Jm[i]
        Bm[3, i] = Jm[i]
    return mp.inverse(Bm)


def check_response(m, S0, L0, guess, label, tol='1e-9', show=True):
    S0, L0 = mp.mpf(S0), mp.mpf(L0)
    f = m.f
    x, D = m.p1(S0, L0, guess)
    q, qd = m.q1(D), m.dq1(D)
    T1 = x * S0 - q * (D - x * L0)
    Wb = S0 + q * L0
    g1 = -f['uT'](T1, x)
    h2 = m.h2(D)
    g2 = -f['uT'](h2 * D, h2)
    # finite differences along the neutral lengthening, per unit of L0: (dS0, dL0) = (-q1, 1) d
    d = mp.mpf('1e-8')
    xp, Dp = m.p1(S0 - q * d, L0 + d, (x, D))
    xm, Dm = m.p1(S0 + q * d, L0 - d, (x, D))
    dh, dD = (xp - xm) / (2 * d), (Dp - Dm) / (2 * d)
    # the formula of Lemma 3
    Cc = f['uTh'](T1, x) + Wb * f['uTT'](T1, x)
    dn = f['uhh'](T1, x) + 2 * Wb * f['uTh'](T1, x) + Wb**2 * f['uTT'](T1, x)
    mr = q + qd * (D - x * L0)
    pred = (mr * Cc + g1 * L0 * qd) / dn * dD
    # period-2 formula for the slope of q1
    C2 = f['uTh'](h2 * D, h2) + D * f['uTT'](h2 * D, h2)
    dn2 = f['uhh'](h2 * D, h2) + 2 * D * f['uTh'](h2 * D, h2) + D**2 * f['uTT'](h2 * D, h2)
    qd_form = -BETA * (g2 - h2 * C2) / (-dn2)
    # Lemma 2(b): dx1/dL0 = gamma1 h1 Sigma_1 grad q1
    Sg = bordered_slutsky(m, x, D, S0, L0)
    dh_l2, dD_l2 = g1 * x * qd * Sg[0, 2], g1 * x * qd * Sg[2, 2]
    rel = lambda a_, b_: abs(a_ - b_) / max(abs(a_), abs(b_), mp.mpf('1e-40'))
    tolv = mp.mpf(tol)
    zero = mp.mpf('1e-14')            # a central difference with step 1e-8 resolves a zero derivative to about 1e-16
    okf = rel(dh, pred) < tolv if abs(dh) > zero else abs(pred) < zero
    ok2 = rel(qd, qd_form) < tolv
    okl = rel(dD, dD_l2) < mp.mpf('1e-6') and (rel(dh, dh_l2) < mp.mpf('1e-6') if abs(dh) > zero else abs(dh_l2) < zero)
    okm = rel(mr, BETA * g2 * h2 / g1) < mp.mpf('1e-15') and mr > 0
    oks = (dD > 0) == (qd < 0)
    assert dn < 0 and g1 > 0 and g2 > 0
    if show:
        print(f'{label:34s} L0={mp.nstr(L0, 4):>6s} W1={mp.nstr(Wb, 5):>8s} h1={mp.nstr(x, 8):>11s}'
              f'  u_Th+W1u_TT={mp.nstr(Cc, 5):>12s}  q1\'={mp.nstr(qd, 5):>11s}  dD1={mp.nstr(dD, 6):>11s}'
              f'  dh1 num={mp.nstr(dh, 10):>17s}  Lemma 3={mp.nstr(pred, 10):>17s}')
    record(f'{label}, L0={mp.nstr(L0, 4)}: dh1 matches Lemma 3; q1\' matches the period-2 formula; '
           f'Lemma 2(b) matches; q1 + S1 q1\' = beta gamma2 h2/gamma1 > 0; sign dD1 = -sign q1\'',
           okf and ok2 and okl and okm and oks)
    return dict(h=x, D=D, q=q, qd=qd, T=T1, W=Wb, g1=g1, g2=g2, C=Cc, den=dn, mr=mr, dh=dh, dD=dD, pred=pred, h2=h2)


ISSUES = [('0.34', '0'), ('0.10', '0.26'), ('0.60', '-0.27')]      # all short, mostly long, long-term claims held
eta = mp.mpf('0.1')                                                 # epsilon = eta D_{-1}^2 = 0.025 at D_{-1} = 1/2

print('\nB1. Nominal example, quadratic loss (21), eta = 0.1 (the condition holds: u_Th + W1 u_TT = -eta W1 < 0)')
nominal = Model('nominal quadratic', -(1 / hs - 1)**2 / 2 - sp.Rational(1, 10) * Ts**2 / 2)
resB1 = [check_response(nominal, s, l, (mp.mpf('0.99'), mp.mpf('0.17')), 'nominal, loss (21)') for s, l in ISSUES]
record('B1 benefit positive at the all-short issue and at L0 > 0', resB1[0]['dh'] > 0 and resB1[1]['dh'] > 0)
record('B1 u_Th + W1 u_TT = -lambda_T W1 exactly', abs(resB1[0]['C'] + eta * resB1[0]['W']) < mp.mpf('1e-40'))

print('\nB2. Nominal example at eta = 1e-4 against part 2 of Proposition 5 (leading order)')
nom_small = Model('nominal quadratic small', -(1 / hs - 1)**2 / 2 - sp.Rational(1, 10000) * Ts**2 / 2)
for s, l in ISSUES:
    r = check_response(nom_small, s, l, (mp.mpf('0.99999'), mp.mpf('0.17')), 'nominal, eta = 1e-4')
    e4 = mp.mpf('1e-4')
    dPi = -r['dh'] / r['h']**2                         # per unit of L0, so kappa0 = 1
    lead = -2 * BETA * e4**2 * r['W'] * r['D']**2 / (1 + BETA)
    leadD = 2 * e4 * r['D']**2 / (1 + BETA)
    print(f'      dPi1 num {mp.nstr(dPi, 8)}  Prop. 5 {mp.nstr(lead, 8)}   dD1 num {mp.nstr(r["dD"], 8)}  Prop. 5 {mp.nstr(leadD, 8)}')
    record(f'B2 L0={l}: responses equal those of Proposition 5 up to O(eta)',
           abs(dPi / lead - 1) < mp.mpf('2e-3') and abs(r['dD'] / leadD - 1) < mp.mpf('2e-3'))

print('\nB3. Chosen haircut, separable cost: loss (21) with delta = 1 - h in place of Pi - 1 (first case of B.5)')
hair_sep = Model('haircut separable', -(1 - hs)**2 / 2 - sp.Rational(1, 10) * Ts**2 / 2)
resB3 = [check_response(hair_sep, s, l, (mp.mpf('0.99'), mp.mpf('0.17')), 'haircut, separable cost') for s, l in ISSUES]
record('B3 benefit positive at the all-short issue and at L0 > 0', resB3[0]['dh'] > 0 and resB3[1]['dh'] > 0)

print('\nB4. Chosen haircut, output cost: u = log(y - T - chi y delta^2), y = 1, chi = 2 (second case of B.5)')
hair_out = Model('haircut output cost', sp.log(1 - Ts - 2 * (1 - hs)**2), hguess='0.95')
resB4 = [check_response(hair_out, s, l, (mp.mpf('0.92'), mp.mpf('0.17')), 'haircut, output cost') for s, l in ISSUES]
record('B4 u_Th + W1 u_TT = 0 at every issue', all(abs(r['C']) < mp.mpf('1e-30') for r in resB4))
record('B4 benefit zero at the all-short issue', abs(resB4[0]['dh']) < mp.mpf('1e-14') and resB4[0]['pred'] == 0)
for (s, l), r in zip(ISSUES, resB4):
    b5 = -mp.mpf(l) / 4 * r['qd'] * r['dD']            # B.5: d delta1 = L0/(2 chi y) dq1, and dh1 = -d delta1
    record(f'B4 L0={l}: delta1 = W1/(2 chi y) and dh1 = -(L0/(2 chi y)) dq1, as in Appendix B.5',
           abs((1 - r['h']) - r['W'] / 4) < mp.mpf('1e-30') and abs(r['dh'] - b5) < mp.mpf('1e-12'))
record('B4 q1\' = -beta/(2 chi y)', all(abs(r['qd'] + BETA / 4) < mp.mpf('1e-20') for r in resB4))
record('B4 with u_Th + W1 u_TT = 0 the response of h1 has the sign of L0: positive at L0 > 0, negative at L0 < 0 (part 2 of the lemma)',
       resB4[1]['dh'] > 0 and resB4[2]['dh'] < 0)

# Note on B5. The weight a(T) = T^e with e > 0 vanishes at T = 0, so a government could set T = 0 and
# inflate at no cost. The interior solution of the first-order conditions used in B5 is therefore a local
# optimum only. B5 checks the algebra of the lemma and the leading-order sign rule at that solution.
# B6 uses weights that are positive at T = 0, with elasticity below and above one.
print('\nB5. Inflation cost a(T)(Pi-1)^2 with a(T) = T^e, all-short issue, eta = 0.001:')
print('    sign of the benefit against 1 - e (leading order) and against the exact u_Th + W1 u_TT')
print(f'    {"e":>6s} {"u_Th+W1u_TT":>14s} {"q1\'":>12s} {"dD1":>12s} {"dh1 num":>16s} {"Lemma 3":>16s}   benefit')
rows = []
for e_ in ['0', '0.5', '0.9', '0.99', '1', '1.01', '1.1', '1.5', '1.9', '2.1', '2.5']:
    ee = sp.Rational(e_)
    mdl = Model(f'a=T^{e_}', -(Ts**ee) * (1 / hs - 1)**2 / 2 - sp.Rational(1, 1000) * Ts**2 / 2, hguess='0.999')
    try:
        r = check_response(mdl, '0.34', '0', (mp.mpf('0.9995'), mp.mpf('0.17')), f'a(T)=T^{e_}', show=False)
    except Exception as exc:                                  # report, do not hide
        print(f'    {e_:>6s}  no interior solution found: {exc}')
        continue
    rows.append((mp.mpf(e_), r))
    print(f'    {e_:>6s} {mp.nstr(r["C"], 6):>14s} {mp.nstr(r["qd"], 6):>12s} {mp.nstr(r["dD"], 6):>12s}'
          f' {mp.nstr(r["dh"], 9):>16s} {mp.nstr(r["pred"], 9):>16s}   {"positive" if r["dh"] > 0 else "negative"}')
# exact rule: with q1' < 0 the benefit has the sign of -(u_Th + W1 u_TT); in general the sign of (u_Th + W1 u_TT) q1'
record('B5 exact rule: sign of the benefit at L0 = 0 is the sign of (u_Th + W1 u_TT) dq1/dD1',
       all((r['dh'] > 0) == (r['C'] * r['qd'] > 0) for _, r in rows))
record('B5 leading order: with q1\' < 0 the benefit has the sign of 1 - e, for e away from 1 by more than O(eta)',
       all((r['dh'] > 0) == (e < 1) for e, r in rows if r['qd'] < 0 and abs(e - 1) > mp.mpf('0.005')))
record('B5 leading order: q1\' < 0 if and only if e < 2', all((r['qd'] < 0) == (e < 2) for e, r in rows))

print('\nB6. Other weights at eta = 0.1: a = 1 + 3T (elasticity below one) and a = (1 + zT)^2')
for nm, expr in [('a = 1+3T', -(1 + 3 * Ts) * (1 / hs - 1)**2 / 2 - sp.Rational(1, 10) * Ts**2 / 2),
                 ('a = (1+3T)^2', -(1 + 3 * Ts)**2 * (1 / hs - 1)**2 / 2 - sp.Rational(1, 10) * Ts**2 / 2),
                 ('a = (1+20T)^2', -(1 + 20 * Ts)**2 * (1 / hs - 1)**2 / 2 - sp.Rational(1, 10) * Ts**2 / 2)]:
    mdl = Model(nm, expr, hguess='0.995')
    r = check_response(mdl, '0.34', '0', (mp.mpf('0.995'), mp.mpf('0.17')), nm)
    z = {'a = 1+3T': None, 'a = (1+3T)^2': 3, 'a = (1+20T)^2': 20}[nm]
    el = 3 * r['T'] / (1 + 3 * r['T']) if z is None else 2 * z * r['T'] / (1 + z * r['T'])
    print(f'      elasticity of a at T1: {mp.nstr(el, 5)}   benefit {"positive" if r["dh"] > 0 else "negative"}')
    record(f'B6 {nm}: benefit positive iff u_Th + W1 u_TT < 0 (q1\' < 0 here)', (r['dh'] > 0) == (r['C'] < 0) and r['qd'] < 0)


# =====================================================================================
# Part C: the margin from the full three-period equilibrium
# =====================================================================================
print()
print('=' * 100)
print('PART C  the margin dV0hat/dm0 from the full equilibrium (level of debt optimized at each maturity)')
print('=' * 100)
mp.mp.dps = 40
DM1 = mp.mpf('0.5')        # D_{-1}


def period0(m, m0, guess_D0, guess1):
    """V0hat(m0): the period-0 government chooses h0 and D0 at the maturity m0."""
    f = m.f
    state = {'g1': guess1}

    def inner(D0):
        S0_, L0_ = (1 - m0) * D0, m0 * D0
        v1, x, D = m.V1(S0_, L0_, state['g1'])
        state['g1'] = (x, D)
        q = m.q1(D)
        proceeds = BETA * x * (S0_ + q * L0_)
        # h0 from its own first-order condition: d/dh0 u(h0 D_{-1} - proceeds, h0) = 0
        F0 = lambda z: f['uT'](z * DM1 - proceeds, z) * DM1 + f['uh'](z * DM1 - proceeds, z)
        z = mp.findroot(F0, m.hguess, tol=mp.mpf(10)**(-50))
        T0 = z * DM1 - proceeds
        return f['u'](T0, z) + BETA * v1, dict(h0=z, T0=T0, h1=x, D1=D, q1=q, S0=S0_, L0=L0_, W1=S0_ + q * L0_)

    e = mp.mpf('1e-9')
    dobj = lambda D0: (inner(D0 + e)[0] - inner(D0 - e)[0]) / (2 * e)
    D0 = mp.findroot(dobj, (guess_D0, guess_D0 * mp.mpf('1.001')), solver='secant', tol=mp.mpf(10)**(-36), maxsteps=60)
    val, info = inner(D0)
    info['D0'] = D0
    return val, info


def check_margin(m, m0, guess_D0, guess1, label):
    f = m.f
    m0 = mp.mpf(m0)
    val, s = period0(m, m0, guess_D0, guess1)
    dm = mp.mpf('1e-4')
    v = {j: period0(m, m0 + j * dm, s['D0'], (s['h1'], s['D1']))[0] for j in (-2, -1, 1, 2)}
    num = (-v[2] + 8 * v[1] - 8 * v[-1] + v[-2]) / (12 * dm)      # five-point stencil
    # the margin (14): gamma0 [W1 beta dh1/dm0 + q0S L0 dq1/dm0], responses by finite differences
    g0 = -f['uT'](s['T0'], s['h0'])
    kap = s['D0']**2 / s['W1']
    d = mp.mpf('1e-7')
    xp, Dp = m.p1(s['S0'] - s['q1'] * d, s['L0'] + d, (s['h1'], s['D1']))
    xm, Dm = m.p1(s['S0'] + s['q1'] * d, s['L0'] - d, (s['h1'], s['D1']))
    dh, dD = kap * (xp - xm) / (2 * d), kap * (Dp - Dm) / (2 * d)
    dq = kap * (m.q1(Dp) - m.q1(Dm)) / (2 * d)
    benefit, dilution = g0 * s['W1'] * BETA * dh, g0 * BETA * s['h1'] * s['L0'] * dq
    # closed form implied by Lemma 3
    T1 = s['h1'] * s['S0'] - s['q1'] * (s['D1'] - s['h1'] * s['L0'])
    g1 = -f['uT'](T1, s['h1'])
    Cc = f['uTh'](T1, s['h1']) + s['W1'] * f['uTT'](T1, s['h1'])
    dn = f['uhh'](T1, s['h1']) + 2 * s['W1'] * f['uTh'](T1, s['h1']) + s['W1']**2 * f['uTT'](T1, s['h1'])
    qd = m.dq1(s['D1'])
    mr = s['q1'] + qd * (s['D1'] - s['h1'] * s['L0'])
    closed = g0 * BETA * dD * (s['W1'] * mr * Cc / dn + s['L0'] * qd * (s['h1'] + g1 * s['W1'] / dn))
    print(f'{label:26s} m0={mp.nstr(m0, 4):>6s} D0={mp.nstr(s["D0"], 6):>9s} h1={mp.nstr(s["h1"], 7):>10s}'
          f'  dV0hat/dm0 num={mp.nstr(num, 8):>15s}  benefit+dilution={mp.nstr(benefit + dilution, 8):>15s}'
          f' (benefit {mp.nstr(benefit, 6)}, dilution {mp.nstr(dilution, 6)})  closed form={mp.nstr(closed, 8)}')
    scale = max(abs(benefit), abs(dilution), mp.mpf('1e-30'))
    record(f'{label}, m0={mp.nstr(m0, 4)}: finite difference of V0hat = benefit + dilution of (14) = closed form from Lemma 3',
           abs(num - benefit - dilution) < mp.mpf('1e-6') * scale + mp.mpf('1e-15') and abs(closed - benefit - dilution) < mp.mpf('1e-6') * scale + mp.mpf('1e-15'))
    return dict(num=num, benefit=benefit, dilution=dilution, s=s, g0=g0, dq=dq)


print('\nC1. Nominal example, loss (21), eta = 0.1 (epsilon = 0.025): the margin is positive at the all-short issue')
c1 = [check_margin(nominal, mm, mp.mpf('0.36'), (mp.mpf('0.99'), mp.mpf('0.17')), 'nominal, loss (21)') for mm in ['0', '0.5', '0.92', '1.0']]
record('C1 margin positive at m0 = 0 and 0.5, negative at m0 = 1 (optimum interior, table 3 gives 0.920)',
       c1[0]['num'] > 0 and c1[1]['num'] > 0 and c1[3]['num'] < 0)
record('C1 at m0 = 0 the margin is the benefit alone', abs(c1[0]['dilution']) < mp.mpf('1e-25'))

print('\nC2. Chosen haircut, separable cost, eta = 0.1: same verdict as the nominal example')
c2 = [check_margin(hair_sep, mm, mp.mpf('0.36'), (mp.mpf('0.99'), mp.mpf('0.17')), 'haircut, separable cost') for mm in ['0', '0.5', '1.0']]
record('C2 margin positive at m0 = 0 and 0.5, negative at m0 = 1', c2[0]['num'] > 0 and c2[1]['num'] > 0 and c2[2]['num'] < 0)

print('\nC3. Chosen haircut, output cost (y = 1, chi = 2): the margin is gamma0 beta (1 - 2 delta1) L0 dq1/dm0')
c3 = []
for mm in ['-0.5', '0', '0.5', '1.0']:
    r = check_margin(hair_out, mm, mp.mpf('0.40'), (mp.mpf('0.92'), mp.mpf('0.17')), 'haircut, output cost')
    s = r['s']
    form = r['g0'] * BETA * (1 - 2 * (1 - s['h1'])) * s['L0'] * r['dq']
    print(f'      delta1 = {mp.nstr(1 - s["h1"], 6)}   gamma0 beta (1-2 delta1) L0 dq1/dm0 = {mp.nstr(form, 8)}')
    record(f'C3 m0={mm}: margin = gamma0 beta (1 - 2 delta1) L0 dq1/dm0', abs(r['num'] - form) < mp.mpf('1e-6') * abs(form) + mp.mpf('1e-15'))
    c3.append(r)
record('C3 margin positive below m0 = 0, zero at m0 = 0, negative above: the government goes short',
       c3[0]['num'] > 0 and abs(c3[1]['num']) < mp.mpf('1e-15') and c3[2]['num'] < 0 and c3[3]['num'] < 0)

print()
print('=' * 100)
bad = [lab for lab, ok in OK if not ok]
print(f'{len(OK) - len(bad)} of {len(OK)} checks passed')
if bad:
    print('FAILED:')
    for lab in bad:
        print('   ', lab)
    sys.exit(1)
print('ALL CHECKS PASSED')
