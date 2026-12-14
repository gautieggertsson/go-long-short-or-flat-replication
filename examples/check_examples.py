"""Checks of the closed forms in Section 3 (examples), in the paper's notation.
Nominal: period-1 responses along a neutral lengthening vs the leading-order formulas.
Real: margin formula and sign; default: margin formula. Finite differences, mpmath."""
import mpmath as mp
mp.mp.dps = 40
beta = mp.mpf('0.95')

# ---------- Nominal ----------
lp, lT = mp.mpf(1), mp.mpf('1e-4'); eta = lT/lp
def p2(D1):
    # lp(Pi-1) = lT T2 D1/Pi^2, T2 = D1/Pi
    f = lambda P: lp*(P-1) - lT*(D1/P)*D1/P**2
    P = mp.findroot(f, 1+eta*D1**2)
    T2 = D1/P
    return P, T2, -(lp*(P-1)**2 + lT*T2**2)/2
def q1f(D1): return beta/p2(D1)[0]
def p1(S0, L0):
    def obj(P, D1):
        h = 1/P; q1 = q1f(D1); T1 = h*(S0+q1*L0) - q1*D1
        return -(lp*(P-1)**2 + lT*T1**2)/2 + beta*p2(D1)[2]
    def foc(P, D1):
        e = mp.mpf('1e-12')
        return [(obj(P+e,D1)-obj(P-e,D1))/(2*e), (obj(P,D1+e)-obj(P,D1-e))/(2*e)]
    W1g = S0+beta*L0
    P, D1 = mp.findroot(lambda P,D: foc(P,D), (1+eta*W1g**2/(1+beta), W1g/(1+beta)))
    return P, D1
S0, L0 = mp.mpf('0.03'), mp.mpf('0.33')
P, D1 = p1(S0, L0); q1 = q1f(D1); W1 = S0+q1*L0; D0 = S0+L0; m0 = L0/D0
kappa0 = D0**2/W1
d = mp.mpf('1e-6')  # neutral lengthening: dL0 = kappa0 d, dS0 = -q1 kappa0 d
Pp, D1p = p1(S0 - q1*kappa0*d, L0 + kappa0*d); Pm, D1m = p1(S0 + q1*kappa0*d, L0 - kappa0*d)
dP = (Pp-Pm)/(2*d); dD = (D1p-D1m)/(2*d)
print('nominal: dPi1/dm0 num', mp.nstr(dP,8), ' formula', mp.nstr(-2*beta*eta**2*kappa0*W1*D1**2/(1+beta),8))
print('nominal: dD1/dm0  num', mp.nstr(dD,8), ' formula', mp.nstr(2*eta*kappa0*D1**2/(1+beta),8))
dq1 = (q1f(D1p)-q1f(D1m))/(2*d)
first = W1*beta*(-dP/P**2); second = (beta/P)*L0*dq1
pred = 2*beta**2*eta**2*kappa0*D1**2*W1/(1+beta)**2*((1+beta)*W1-2*L0)
print('nominal: margin/gamma0 num', mp.nstr(first+second,8), ' formula', mp.nstr(pred,8))
print('nominal: root m0', mp.nstr((1+beta)/(3-beta**2),8), ' D0/D-1', mp.nstr((1+beta)*(3-beta**2)/(2*(1+beta+beta**2)),6))

# ---------- Real ----------
def real_p1(S0, L0):
    # max log c1 - c1 + beta(log c2 - c2) s.t. (1-c1)+beta(1-c2) = S0/c1 + beta L0/c2
    def foc(c1, c2, lam):
        g = (1-c1)+beta*(1-c2) - S0/c1 - beta*L0/c2
        return [1/c1-1 - lam*(1-S0/c1**2), 1/c2-1 - lam*(1-L0/c2**2), g]
    c1, c2, lam = mp.findroot(foc, (mp.mpf('0.8'), mp.mpf('0.8'), mp.mpf('0.3')))
    return c1, c2
for (S0, L0) in [(mp.mpf('0.18'), mp.mpf('0.10')), (mp.mpf('0.10'), mp.mpf('0.18')), (mp.mpf('0.14'), mp.mpf('0.14'))]:
    c1, c2 = real_p1(S0, L0); q1 = beta*c1/c2; W1 = S0+q1*L0; D0 = S0+L0; kappa0 = D0**2/W1
    c0 = mp.mpf('0.85')
    a = real_p1(S0-q1*kappa0*d, L0+kappa0*d); b = real_p1(S0+q1*kappa0*d, L0-kappa0*d)
    dc1 = (a[0]-b[0])/(2*d); dc2 = (a[1]-b[1])/(2*d)
    rev = lambda c: beta*c0/c[0]*((S0)+beta*c[0]/c[1]*L0)  # placeholder not used
    # margin/gamma0 = W1 dq0S + q0S L0 dq1, q0S = beta c0/c1
    dq0S = -beta*c0/c1**2*dc1; dq1 = beta*(dc1/c2 - c1*dc2/c2**2)
    num = W1*dq0S + beta*c0/c1*L0*dq1
    pred = beta**2*c0*(c1-c2)/(c2*(1-c1))*dc2
    neut = (1/c1-1)*dc1 + beta*(1/c2-1)*dc2
    print('real: m0=%s c1-c2=%s dc2=%s margin num %s formula %s MU-neutral %s' % tuple(mp.nstr(x,6) for x in (L0/D0, c1-c2, dc2, num, pred, neut)))

# ---------- Default ----------
y, v1, v2 = mp.mpf(3), mp.mpf('2.5'), mp.mpf('1.5')
q1d = lambda D1: beta*mp.log(y-D1)/v2
G2 = lambda D1: mp.log(y-D1)**2/(2*v2) + v2/2
def F1(D1, S0, L0): return mp.log(y - S0 + q1d(D1)*(D1-L0)) + beta*G2(D1)
def def_p1(S0, L0):
    return mp.findroot(lambda D: mp.diff(lambda x: F1(x,S0,L0), D), mp.mpf('0.3'))
S0, L0 = mp.mpf('0.2'), mp.mpf('0.15')
D1 = def_p1(S0, L0); q1 = q1d(D1); W1 = S0+q1*L0; D0 = S0+L0; kappa0 = D0**2/W1
Dp = def_p1(S0-q1*kappa0*d, L0+kappa0*d); Dm = def_p1(S0+q1*kappa0*d, L0-kappa0*d)
dq1 = (q1d(Dp)-q1d(Dm))/(2*d)
c1 = y - S0 + q1*(D1-L0); H1 = -mp.diff(lambda x: F1(x,S0,L0), D1, 2); qp = -beta/(v2*(y-D1))
print('default: dq1/dm0 num', mp.nstr(dq1,8), ' formula', mp.nstr(-kappa0*(1/c1)*qp**2/H1,8))
