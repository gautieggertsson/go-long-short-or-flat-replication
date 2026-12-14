# Appendix B.6, "A shock that lasts": the nominal example with a shock of two values that lasts into period 2.
# The period-2 government has other resources rho*s_1, 0 <= rho <= 1, where s_1 = sigma or -sigma with
# probability one half each. This script solves the exact first-order conditions as a series in eta
# (lambda_pi = 1, eta = lambda_T/lambda_pi) and checks, symbolically,
#   1. the allocation and the prices to lowest order,
#   2. the three terms of the margin (B-two-margin), which are (B-two-terms) at rho = 0,
#   3. the two factors of the paragraph "A shock that lasts" and what the paragraph says about them.
# Run time about one minute.
import sympy as sp

x, S0, L0, b, sg, D, r, s = sp.symbols('eta S0 L0 beta sigma D rho s')
CHECKS = []


def record(label, ok):
    CHECKS.append((label, bool(ok)))
    print(('PASS  ' if ok else 'FAIL  ') + label)


def tr(e, n):
    e = sp.expand(e)
    return sum(e.coeff(x, k)*x**k for k in range(n + 1))


def zero(e):
    return sp.simplify(e) == 0


# ---- period 2: Pi_2^3 (Pi_2 - 1) = eta D_1 (D_1 - rho s Pi_2), the first-order condition of the period-2 government
c2 = sp.Symbol('c2')
P2 = 1 + x*D*(D - r*s) + x**2*c2
eq = tr(P2**3*(P2 - 1) - x*D*(D - r*s*P2), 2)
P2 = P2.subs(c2, sp.solve(eq.coeff(x, 2), c2)[0])
record('period 2: Pi_2 - 1 = eta D_1 (D_1 - rho s_1) to lowest order, the product of the debt and the tax of period 2',
       zero(tr(P2**3*(P2 - 1) - x*D*(D - r*s*P2), 2)))
h2 = tr(sp.series(1/P2, x, 0, 3).removeO(), 2)
q1f = b*h2
l2p = tr((D*h2 - r*s)*h2, 1)                  # (T_2 - rho s)/Pi_2, the derivative of the period-2 loss over eta

# ---- period 1 in the state s
d0, d1, p1, p2 = sp.symbols('d0 d1 p1 p2')
D1 = d0 + x*d1
P1 = 1 + x*p1 + x**2*p2
h1 = 1 - x*p1 + x**2*(p1**2 - p2)
q1 = tr(q1f.subs(D, D1), 2)
q1p = tr(sp.diff(q1f, D).subs(D, D1), 2)
T1 = tr(h1*(S0 + q1*L0) - q1*D1, 2)
focP = tr((P1 - 1)*P1**2 - x*(T1 - s)*(S0 + q1*L0), 2)
focD = tr((T1 - s)*(q1 + q1p*(D1 - h1*L0)) - b*l2p.subs(D, D1), 1)
sol = {}
sol[d0] = sp.solve(focD.coeff(x, 0), d0)[0]
sol[p1] = sp.factor(sp.solve(focP.coeff(x, 1).subs(sol), p1)[0])
sol[d1] = sp.factor(sp.solve(sp.expand(focD.coeff(x, 1).subs(sol)), d1)[0])
sol[p2] = sp.factor(sp.solve(sp.expand(focP.coeff(x, 2).subs(sol)), p2)[0])
W = S0 + b*L0
bb = 1 + b*r                                   # present value of the shock per unit of s_1
kk = 2 - (1 - b)*r
record('order zero: D_1 = (W_1 - (1 - rho) s_1)/(1 + beta) [13]', zero(sol[d0] - (W - (1 - r)*s)/(1 + b)))
record('order zero: T_1 - s_1 = T_2 - rho s_1 = (W_1 - (1 + beta rho) s_1)/(1 + beta) [13]',
       zero(tr(T1.subs(sol), 0) - s - (W - bb*s)/(1 + b)) and zero(sol[d0] - r*s - (W - bb*s)/(1 + b)))
record('rho = 1: D_1 is the same in both states to lowest order', sp.diff(sol[d0].subs(r, 1), s) == 0)
record('order one: Pi_1 - 1 = eta W_1 (W_1 - (1 + beta rho) s_1)/(1 + beta) [14]', zero(sol[p1] - W*(W - bb*s)/(1 + b)))


def state(sv):
    ss = {k: v.subs(s, sv) for k, v in sol.items()}
    return dict(h1=h1.subs(ss).subs(s, sv), q1=q1.subs(ss).subs(s, sv), T1s=(tr(T1.subs(ss), 0) - s).subs(s, sv),
                D1=(d0 + x*d1).subs(ss).subs(s, sv))


G, B = state(sg), state(-sg)                  # high state s_1 = sigma, low state s_1 = -sigma
record('order one: q_1 = beta (1 - eta D_1 (T_2 - rho s_1)) [15]',
       zero(state(s)['q1'].coeff(x, 1) + b*(W - (1 - r)*s)*(W - bb*s)/(1 + b)**2))
spread_q = tr(G['q1'] - B['q1'], 1).coeff(x, 1)
spread_g = B['T1s'] - G['T1s']
record('spread of q_1 across the states: 2 beta eta sigma W_1 (2 - (1 - beta) rho)/(1 + beta)^2 [17]',
       zero(spread_q - 2*b*W*kk*sg/(1 + b)**2))
record('spread of gamma_1/lambda_T across the states: 2 (1 + beta rho) sigma/(1 + beta) [16]',
       zero(spread_g - 2*bb*sg/(1 + b)))

# ---- period-0 prices, the swap, and the three terms of the margin
qS = tr(b*(G['h1'] + B['h1'])/2, 2)
qL = tr(b*(G['h1']*G['q1'] + B['h1']*B['q1'])/2, 2)
u = sp.expand(qS/b - 1)
qbar = tr(qL/b*(1 - u + u**2), 2)             # q_0^L/q_0^S
Dd = lambda f: sp.diff(f, L0) - qbar*sp.diff(f, S0)
for sv, nm in ((sg, 'high'), (-sg, 'low')):
    resp = tr(Dd(state(sv)['D1']), 1)
    record('%s state: response of D_1 to the swap [43]' % nm,
           zero(resp.coeff(x, 0)) and zero(resp.coeff(x, 1) - (b*W*kk*sv + (W - bb*sv)*(2*W - kk*sv))/(1 + b)**3))
ben = tr((S0 + qbar*L0)*Dd(qS), 2)
dil = tr(qS*L0*Dd(qbar), 2)
hed = tr(-b*x*(G['T1s']*G['h1']*(G['q1'] - qbar) + B['T1s']*B['h1']*(B['q1'] - qbar))/2, 2)
record('the three terms vanish at orders zero and one in eta',
       all(zero(e.coeff(x, k)) for e in (ben, dil, hed) for k in (0, 1)))
bk = bb*kk
record('benefit/gamma_0 = eta^2 2 beta^2 W_1^2 (W_1^2 + (1 + beta rho)(2 - (1 - beta) rho) sigma^2)/(1 + beta)^3 [27]',
       zero(ben.coeff(x, 2) - 2*b**2*W**2*(W**2 + bk*sg**2)/(1 + b)**3))
record('dilution/gamma_0 [28]',
       zero(dil.coeff(x, 2) + b**2*L0*W*(4*W**2 + kk*(4*bb + (1 - b)*kk)*sg**2)/(1 + b)**4))
record('hedging term/lambda_pi = eta^2 beta^2 W_1 (1 + beta rho)(2 - (1 - beta) rho) sigma^2/(1 + beta)^3 [29]',
       zero(hed.coeff(x, 2) - b**2*W*bk*sg**2/(1 + b)**3))
record('rho = 0: the three terms are those of (B-two-terms)',
       zero(ben.coeff(x, 2).subs(r, 0) - 2*b**2*W**2*(W**2 + 2*sg**2)/(1 + b)**3)
       and zero(dil.coeff(x, 2).subs(r, 0) + 4*b**2*L0*W*(W**2 + (3 - b)*sg**2)/(1 + b)**4)
       and zero(hed.coeff(x, 2).subs(r, 0) - 2*b**2*sg**2*W/(1 + b)**3))

# ---- the two factors of the paragraph
f_size = hed.coeff(x, 2)/hed.coeff(x, 2).subs(r, 0)                    # at a given sigma
record('at a given sigma the hedging term, and so sigma_hat^2, is multiplied by (1 + beta rho)(2 - (1 - beta) rho)/2',
       zero(f_size - bk/2))
dC = sp.diff(bk/2, r)
record('this factor rises with rho on all of [0, 1] exactly when beta > 1/2: its slope is linear and falling in rho, and it is (2 beta - 1)(1 + beta)/2 at rho = 1 [36]',
       zero(dC - (3*b - 1 - 2*b*(1 - b)*r)/2) and zero(dC.subs(r, 1) - (2*b - 1)*(1 + b)/2) and zero(sp.diff(dC, r) + b*(1 - b)))
f_pv = sp.simplify(f_size/bb**2)                                       # at a given present value (1 + beta rho) sigma
record('at a given present value the factor is (2 - (1 - beta) rho)/(2 (1 + beta rho))', zero(f_pv - kk/(2*bb)))
record('it is one at rho = 0 and one half at rho = 1, for every beta', zero(f_pv.subs(r, 0) - 1) and zero(f_pv.subs(r, 1) - sp.Rational(1, 2)))
record('it falls with rho: its derivative is -(1 + beta)/(2 (1 + beta rho)^2)', zero(sp.diff(kk/(2*bb), r) + (1 + b)/(2*bb**2)))
sq_pv = spread_q.subs(sg, sg/bb)
sg_pv = spread_g.subs(sg, sg/bb)
record('at a given present value the spread of gamma_1 does not depend on rho, and the spread of q_1 at rho = 1 is half that at rho = 0',
       zero(sp.diff(sg_pv, r)) and zero(sq_pv.subs(r, 1)/sq_pv.subs(r, 0) - sp.Rational(1, 2)))

failed = [lab for lab, ok in CHECKS if not ok]
print('\n%d of %d checks passed' % (len(CHECKS) - len(failed), len(CHECKS)))
print('ALL CHECKS PASSED' if not failed else 'SOME CHECKS FAILED')
