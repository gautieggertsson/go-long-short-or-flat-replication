"""Lemma 3 at every date: a check in a four-period model (Appendix A.6).

Setting. Nominal debt of one denomination, risk-neutral lenders, no default, perfect foresight,
a repayment rate h_t that each government chooses, payoff u(T_t, h_t). Periods t = 0, 1, 2, 3.
Menu in the notation of Section 2.4:
    S   pays one next period,
    L2  the two-period bond, pays nothing and becomes one S,
    L3  the three-period bond, pays nothing and becomes one L2.
Values of one inherited unit: pi_t = (1, q_t(S), q_t(L2)). Prices q_t(j) = beta h_{t+1} pi_{t+1}(j).
The period-0 government leaves Z_0 = (a0, b0, c0) units of (S, L2, L3), the period-1 government
leaves Z_1 = (a1, b1) units of (S, L2), the period-2 government leaves D2 units of S.
Budgets T_t = h_t W_t - q_t'Z_t with the burden W_t = pi_t'Z_{t-1}.

Claim. Let d be a swap at date t, pi_{t+1}'d = 0 at the going values, and let D denote the derivative
along d. Then, with W = W_{t+1} and the derivatives of u at the next government's choice (T_{t+1}, h_{t+1}),

  (u_hh + 2 W u_Th + W^2 u_TT) D h_{t+1}
      = (u_Th + W u_TT) (beta gamma_{t+2} h_{t+2} / gamma_{t+1}) pi_{t+2}' D Z_{t+1}  +  gamma_{t+1} Z_t' D pi_{t+1}.

It rests on two conditions of the next government,
  (F1)  u_h = gamma_{t+1} W_{t+1},
  (F2)  gamma_{t+1} [ q_{t+1}(i) + sum_l X_{t+1}(l) dq_{t+1}(l)/dZ_{t+1}(i) ] = beta gamma_{t+2} h_{t+2} pi_{t+2}(i),
with X_{t+1} the net issue, and on the envelope step dV/dZ_{t+1}(i) = -gamma_{t+2} h_{t+2} pi_{t+2}(i).

Method. No first-order condition is used to solve the model. Each government's problem is solved by
Newton steps on central differences of its objective, and the objective of each government calls the
solution of the next one (nested maximization, high-precision arithmetic). The derivatives along a
swap are central differences of the solution. The claim, (F1), (F2) and the envelope step are then
compared with these numbers.
  Date 0: the next government is that of period 1. It leaves two securities, and it may inherit two
          long-term securities (L2 and L3).
  Date 1: the next government is that of period 2. It leaves one security.
The four-period equilibrium (the optimal issue of the period-0 government with the menu S, L2) is
computed for two payoffs, and the claim is checked at the equilibrium issue at both dates.

Payoffs: the quadratic loss (21); the same loss with the weights 1 + 3T and (1 + 20T)^2 on the cost
of inflation (elasticity below and above one, both positive at T = 0); and the haircut that costs
output of Appendix B.5, log(y - T - chi y (1 - h)^2), for which u_Th + W u_TT = 0 at every optimum.
Run time about four minutes.
"""
import sys
import time
import mpmath as mp

mp.mp.dps = 110
# steps and tolerances of the nested Newton iterations, innermost first
H3, T3 = mp.mpf('1e-34'), mp.mpf('1e-58')
H2, T2 = mp.mpf('1e-23'), mp.mpf('1e-38')
H1, T1 = mp.mpf('1e-15'), mp.mpf('1e-24')
H0, T0 = mp.mpf('1e-8'), mp.mpf('1e-12')
HS = mp.mpf('1e-8')                 # step of the derivative along a swap
TOL = mp.mpf('1e-9')                # relative tolerance of the identities
ABS = mp.mpf('1e-14')               # absolute tolerance, for the cases in which both sides are zero

CHECKS = []
T_START = time.time()


def record(label, ok):
    CHECKS.append((label, bool(ok)))
    print(('      PASS  ' if ok else '      FAIL  ') + label)
    sys.stdout.flush()


def ns(x, n=10):
    return mp.nstr(x, n)


# =====================================================================================
# Newton maximization on central differences
# =====================================================================================
def grad_hess(f, x, h):
    n = len(x)
    f0 = f(x)
    fp, fm = [], []
    for i in range(n):
        xp = list(x); xp[i] += h
        xm = list(x); xm[i] -= h
        fp.append(f(xp)); fm.append(f(xm))
    if f0 is None or any(v is None for v in fp + fm):
        return None, None, None
    g = mp.matrix([(fp[i] - fm[i])/(2*h) for i in range(n)])
    Hm = mp.zeros(n)
    for i in range(n):
        Hm[i, i] = (fp[i] - 2*f0 + fm[i])/h**2
        for j in range(i + 1, n):
            vals = []
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                y = list(x); y[i] += si*h; y[j] += sj*h
                vals.append(f(y))
            if any(v is None for v in vals):
                return None, None, None
            Hm[i, j] = Hm[j, i] = (vals[0] - vals[1] - vals[2] + vals[3])/(4*h**2)
    return f0, g, Hm


def neg_def(Hm):
    n = Hm.rows
    return all(mp.det(Hm[:k, :k])*(-1)**k > 0 for k in range(1, n + 1))


def newton_max(f, x0, h, tol, maxit=80):
    """Maximize f from x0. Returns (x, f(x), Hessian, converged at a maximum)."""
    x = [mp.mpf(v) for v in x0]
    prev = None
    for it in range(maxit):
        f0, g, Hm = grad_hess(f, x, h)
        if f0 is None:
            raise ValueError('objective undefined at %s' % [ns(v, 8) for v in x])
        step = mp.lu_solve(Hm, -g)
        size = max(abs(s) for s in step)
        lam = mp.mpf(1)
        if size > mp.mpf('1e-6'):          # far from the optimum: backtrack on the value
            if not neg_def(Hm):            # not yet in the concave region: move along the gradient
                step = g*(mp.mpf('0.01')/max(abs(v) for v in g))
            for _ in range(80):
                y = [x[i] + lam*step[i] for i in range(len(x))]
                fy = f(y)
                if fy is not None and fy >= f0:
                    break
                lam /= 2
        x = [x[i] + lam*step[i] for i in range(len(x))]
        if size < tol:
            return x, f(x), Hm, neg_def(Hm)
        if prev is not None and it >= 3 and size > prev/4 and size < tol*mp.mpf('1e8'):
            return x, f(x), Hm, neg_def(Hm)       # at the floor set by the inner solutions
        prev = size
    return x, f(x), Hm, False


# =====================================================================================
# The four-period model
# =====================================================================================
class Game:
    def __init__(self, name, u, beta):
        self.name, self.u, self.beta = name, u, mp.mpf(beta)
        self.g3 = mp.mpf('0.97')
        self.g2 = None
        self.g1 = None

    # ---- period 3: inherits D2 units of S -------------------------------------------
    def period3(self, D2):
        f = lambda x: self.u(x[0]*D2, x[0])
        x, val, Hm, ok = newton_max(f, [self.g3], H3, T3)
        self.g3 = x[0]
        return x[0], val, ok

    # ---- period 2: inherits Z_1 = (a1, b1) ------------------------------------------
    def period2(self, a1, b1, guess=None):
        b = self.beta

        def f(x):
            h2, D2 = x
            try:
                h3, V3, _ = self.period3(D2)
            except ValueError:
                return None
            q2 = b*h3
            val = self.u(h2*(a1 + q2*b1) - q2*D2, h2)
            return None if (val is None or V3 is None) else val + b*V3
        if guess is None:
            guess = self.g2 if self.g2 is not None else [mp.mpf('0.97'), (a1 + b*b1)/(1 + b)]
        x, val, Hm, ok = newton_max(f, guess, H2, T2)
        self.g2 = x
        h2, D2 = x
        h3, V3, ok3 = self.period3(D2)
        q2 = b*h3
        W2 = a1 + q2*b1
        return dict(h2=h2, D2=D2, h3=h3, q2=q2, W2=W2, T2=h2*W2 - q2*D2, T3=h3*D2, V2=val, ok=ok and ok3)

    # ---- period 1: inherits Z_0 = (a0, b0, c0) --------------------------------------
    def period1(self, Z0, guess=None):
        b = self.beta
        a0, b0, c0 = Z0

        def f(x):
            h1, a1, b1 = x
            try:
                s = self.period2(a1, b1)
            except ValueError:
                return None
            q1S = b*s['h2']
            q1L = q1S*s['q2']
            val = self.u(h1*(a0 + q1S*b0 + q1L*c0) - q1S*a1 - q1L*b1, h1)
            return None if (val is None or s['V2'] is None) else val + b*s['V2']
        if guess is None:
            if self.g1 is not None:
                guess = self.g1
            else:
                W = a0 + b*b0 + b*b*c0
                guess = [mp.mpf('0.97'), W*(1 + b)/(1 + b + b*b)/2, W*(1 + b)/(1 + b + b*b)/2]
        x, val, Hm, ok = newton_max(f, guess, H1, T1)
        self.g1 = x
        h1, a1, b1 = x
        s = self.period2(a1, b1)
        q1S = b*s['h2']
        q1L = q1S*s['q2']
        W1 = a0 + q1S*b0 + q1L*c0
        out = dict(s)
        out.update(h1=h1, a1=a1, b1=b1, q1S=q1S, q1L=q1L, W1=W1, T1=h1*W1 - q1S*a1 - q1L*b1, V1=val,
                   ok=ok and s['ok'], x1=x)
        return out

    # ---- period 0: inherits D_{-1} units of S, menu S and L2 ------------------------
    def period0(self, Dm1, guess):
        b = self.beta

        def f(x):
            h0, a0, b0 = x
            try:
                s = self.period1((a0, b0, mp.mpf(0)))
            except ValueError:
                return None
            q0S = b*s['h1']
            val = self.u(h0*Dm1 - q0S*a0 - q0S*s['q1S']*b0, h0)
            return None if (val is None or s['V1'] is None) else val + b*s['V1']
        x, val, Hm, ok = newton_max(f, guess, H0, T0)
        h0, a0, b0 = x
        s = self.period1((a0, b0, mp.mpf(0)))
        out = dict(s)
        out.update(h0=h0, a0=a0, b0=b0, V0=val, ok=ok and s['ok'],
                   T0=h0*Dm1 - b*s['h1']*a0 - b*s['h1']*s['q1S']*b0)
        return out


def grid2(G, a1, b1, s):
    """Period 2: no point of a coarse grid in (h2, D2) does better than the solution."""
    b = G.beta
    keep = G.g3
    worse = True
    n = 0
    for i in range(25):
        h2 = mp.mpf('0.5') + i*mp.mpf('0.025')
        for j in range(33):
            D2 = mp.mpf('-0.2') + j*mp.mpf('0.025')
            try:
                G.g3 = mp.mpf('0.97')
                h3, V3, ok = G.period3(D2)
                val = G.u(h2*(a1 + b*h3*b1) - b*h3*D2, h2)
            except Exception:
                continue
            if not ok or val is None:
                continue
            n += 1
            if val + b*V3 > s['V2'] + mp.mpf('1e-30'):
                worse = False
    G.g3 = keep
    return worse, n


def grid1(G, Z0, s):
    """Period 1: no point of a coarse grid in (h1, a1, b1) does better than the solution."""
    b = G.beta
    a0, b0, c0 = Z0
    keep = (G.g3, G.g2, G.g1)
    worse = True
    n = 0
    for i in range(6):
        h1 = mp.mpf('0.75') + i*mp.mpf('0.06')
        for j in range(7):
            a1 = mp.mpf('-0.2') + j*mp.mpf('0.1')
            for k in range(7):
                b1 = mp.mpf('-0.2') + k*mp.mpf('0.1')
                try:
                    G.g3, G.g2 = mp.mpf('0.97'), None
                    r = G.period2(a1, b1)
                    q1S = b*r['h2']
                    q1L = q1S*r['q2']
                    val = G.u(h1*(a0 + q1S*b0 + q1L*c0) - q1S*a1 - q1L*b1, h1)
                except Exception:
                    continue
                if not r['ok'] or val is None:
                    continue
                n += 1
                if val + b*r['V2'] > s['V1'] + mp.mpf('1e-30'):
                    worse = False
    G.g3, G.g2, G.g1 = keep
    return worse, n


def d2u(u, T, h):
    """First and second derivatives of the payoff at (T, h), by numerical differentiation."""
    uT = mp.diff(u, (T, h), (1, 0))
    uh = mp.diff(u, (T, h), (0, 1))
    uTT = mp.diff(u, (T, h), (2, 0))
    uTh = mp.diff(u, (T, h), (1, 1))
    uhh = mp.diff(u, (T, h), (0, 2))
    return uT, uh, uTT, uTh, uhh


# =====================================================================================
# The checks
# =====================================================================================
def check_date1(G, Z1, label):
    """Swap at date 1 into L2. The next government is that of period 2."""
    b = G.beta
    a1, b1 = [mp.mpf(v) for v in Z1]
    s = G.period2(a1, b1)
    guess = [s['h2'], s['D2']]
    uT, uh, uTT, uTh, uhh = d2u(G.u, s['T2'], s['h2'])
    g2 = -uT
    g3 = -mp.diff(G.u, (s['T3'], s['h3']), (1, 0))
    W2 = s['W2']
    d = (-s['q2'], mp.mpf(1))                       # pi_2'd = 0 with pi_2 = (1, q2)
    sp_ = G.period2(a1 + HS*d[0], b1 + HS*d[1], guess)
    sm_ = G.period2(a1 - HS*d[0], b1 - HS*d[1], guess)
    G.period2(a1, b1, guess)
    Dh2 = (sp_['h2'] - sm_['h2'])/(2*HS)
    DD2 = (sp_['D2'] - sm_['D2'])/(2*HS)
    Dq2 = (sp_['q2'] - sm_['q2'])/(2*HS)
    DV2 = (sp_['V2'] - sm_['V2'])/(2*HS)
    den = uhh + 2*W2*uTh + W2**2*uTT
    C = uTh + W2*uTT
    lhs = den*Dh2
    rhs = C*(b*g3*s['h3']/g2)*DD2 + g2*b1*Dq2
    scale = max(abs(lhs), abs(C*(b*g3*s['h3']/g2)*DD2), abs(g2*b1*Dq2), mp.mpf('1e-30'))
    print('   %s: Z_1 = (%s, %s)   h2 = %s  D2 = %s  W2 = %s' % (label, ns(a1, 6), ns(b1, 6), ns(s['h2'], 10), ns(s['D2'], 10), ns(W2, 10)))
    print('      D h2 = %s   D D2 = %s   D q2 = %s   u_Th + W u_TT = %s' % (ns(Dh2), ns(DD2), ns(Dq2), ns(C)))
    print('      left side %s   right side %s   difference/scale %s' % (ns(lhs, 14), ns(rhs, 14), ns((lhs - rhs)/scale, 3)))
    record('%s, date 1, %s: the formula holds' % (G.name, label), s['ok'] and abs(lhs - rhs) < TOL*scale + ABS)
    record('%s, date 1, %s: (F1) u_h = gamma_2 W_2, the swap leaves V_2 unchanged, and the coefficient on the left is negative' % (G.name, label),
           abs(uh - g2*W2) < TOL*abs(uh) + mp.mpf('1e-40') and abs(DV2) < TOL and den < 0)
    worse, n = grid2(G, a1, b1, s)
    record('%s, date 1, %s: no point of a grid of %d choices of the period-2 government does better than its solution' % (G.name, label, n), worse and n > 300)
    return dict(Dh=Dh2, DZ=DD2, Dpi=Dq2, C=C, stock=b1)


def check_date0(G, Z0, label, swaps=('L2', 'L3')):
    """Swaps at date 0. The next government is that of period 1."""
    b = G.beta
    Z0 = [mp.mpf(v) for v in Z0]
    a0, b0, c0 = Z0
    s = G.period1(Z0)
    guess = list(s['x1'])
    h1, a1, b1 = s['h1'], s['a1'], s['b1']
    uT, uh, uTT, uTh, uhh = d2u(G.u, s['T1'], h1)
    g1 = -uT
    g2 = -mp.diff(G.u, (s['T2'], s['h2']), (1, 0))
    W1 = s['W1']
    den = uhh + 2*W1*uTh + W1**2*uTT
    C = uTh + W1*uTT
    print('   %s: Z_0 = (%s, %s, %s)' % (label, ns(a0, 6), ns(b0, 6), ns(c0, 6)))
    print('      period 1: h1 = %s  Z_1 = (%s, %s)  W1 = %s  T1 = %s   period 2: h2 = %s  D2 = %s' % (
        ns(h1), ns(a1), ns(b1), ns(W1), ns(s['T1']), ns(s['h2']), ns(s['D2'])))
    print('      u_Th + W u_TT = %s   coefficient on the left = %s' % (ns(C), ns(den)))

    # (F1), (F2) and the envelope step, from the solution of period 2 around Z_1
    g2guess = [s['h2'], s['D2']]
    dq = {}
    for name, e in (('a', (1, 0)), ('b', (0, 1))):
        up = G.period2(a1 + HS*e[0], b1 + HS*e[1], g2guess)
        dn = G.period2(a1 - HS*e[0], b1 - HS*e[1], g2guess)
        dq[name] = dict(q1S=b*(up['h2'] - dn['h2'])/(2*HS),
                        q1L=b*(up['h2']*up['q2'] - dn['h2']*dn['q2'])/(2*HS),
                        V2=(up['V2'] - dn['V2'])/(2*HS))
    G.period2(a1, b1, g2guess)
    X1S, X1L = a1 - h1*b0, b1 - h1*c0                 # net issues of the period-1 government
    f2a = g1*(s['q1S'] + X1S*dq['a']['q1S'] + X1L*dq['a']['q1L']) - b*g2*s['h2']
    f2b = g1*(s['q1L'] + X1S*dq['b']['q1S'] + X1L*dq['b']['q1L']) - b*g2*s['h2']*s['q2']
    enva = dq['a']['V2'] + g2*s['h2']
    envb = dq['b']['V2'] + g2*s['h2']*s['q2']
    record('%s, date 0, %s: (F1) u_h = gamma_1 W_1 and (F2) for both securities that period 1 leaves' % (G.name, label),
           s['ok'] and abs(uh - g1*W1) < TOL*abs(uh) + mp.mpf('1e-40') and abs(f2a) < TOL*g1 and abs(f2b) < TOL*g1)
    record('%s, date 0, %s: envelope step dV_2/dZ_1 = -gamma_2 h_2 pi_2, and the coefficient on the left is negative' % (G.name, label),
           abs(enva) < TOL*g2 and abs(envb) < TOL*g2 and den < 0)

    out = {}
    for sw in swaps:
        if sw == 'L2':
            d = (-s['q1S'], mp.mpf(1), mp.mpf(0))          # into the two-period bond
        elif sw == 'L3':
            d = (-s['q1L'], mp.mpf(0), mp.mpf(1))          # into the three-period bond
        else:
            d = (mp.mpf(0), -s['q1L']/s['q1S'], mp.mpf(1))  # from the two-period into the three-period bond
        sp_ = G.period1([Z0[i] + HS*d[i] for i in range(3)], guess)
        sm_ = G.period1([Z0[i] - HS*d[i] for i in range(3)], guess)
        Dh1 = (sp_['h1'] - sm_['h1'])/(2*HS)
        Da1 = (sp_['a1'] - sm_['a1'])/(2*HS)
        Db1 = (sp_['b1'] - sm_['b1'])/(2*HS)
        DqS = (sp_['q1S'] - sm_['q1S'])/(2*HS)
        DqL = (sp_['q1L'] - sm_['q1L'])/(2*HS)
        DV1 = (sp_['V1'] - sm_['V1'])/(2*HS)
        DT1 = (sp_['T1'] - sm_['T1'])/(2*HS)
        borrow = Da1 + s['q2']*Db1                          # pi_2' D Z_1 with pi_2 = (1, q2)
        stock = b0*DqS + c0*DqL                             # Z_0' D pi_1 with pi_1 = (1, q1S, q1L)
        t1 = C*(b*g2*s['h2']/g1)*borrow
        t2 = g1*stock
        lhs = den*Dh1
        scale = max(abs(lhs), abs(t1), abs(t2), mp.mpf('1e-30'))
        proceeds = W1*Dh1 - (b*g2*s['h2']/g1)*borrow - DT1
        print('      swap into %s: D h1 = %s   pi_2\'D Z_1 = %s   D q1(S) = %s   D q1(L2) = %s   Z_0\'D pi_1 = %s' % (
            sw, ns(Dh1), ns(borrow), ns(DqS), ns(DqL), ns(stock)))
        print('         left side %s   right side %s = %s + %s   difference/scale %s' % (
            ns(lhs, 14), ns(t1 + t2, 14), ns(t1, 8), ns(t2, 8), ns((lhs - t1 - t2)/scale, 3)))
        record('%s, date 0, %s, swap into %s: the formula holds' % (G.name, label, sw),
               sp_['ok'] and sm_['ok'] and abs(lhs - t1 - t2) < TOL*scale + ABS)
        record('%s, date 0, %s, swap into %s: the swap leaves V_1 unchanged, and D T_1 = W_1 D h_1 - (beta gamma_2 h_2/gamma_1) pi_2\'D Z_1' % (G.name, label, sw),
               abs(DV1) < TOL and abs(proceeds) < TOL*max(abs(DT1), abs(W1*Dh1), mp.mpf('1e-30')))
        out[sw] = dict(Dh=Dh1, borrow=borrow, DqS=DqS, DqL=DqL, stock=stock, C=C)
    G.period1(Z0, guess)
    return out


# =====================================================================================
# Payoffs
# =====================================================================================
def quadratic(eta):
    eta = mp.mpf(eta)
    return lambda T, h: -(1/h - 1)**2/2 - eta*T**2/2 if h > 0 else None


def weighted(eta, z, power):
    """Inflation cost a(T)(Pi - 1)^2 with the weight a(T) = (1 + z T)^power, positive at T = 0."""
    eta, z = mp.mpf(eta), mp.mpf(z)
    return lambda T, h: -(1 + z*T)**power*(1/h - 1)**2/2 - eta*T**2/2 if (h > 0 and 1 + z*T > 0) else None


def haircut_output(chi, y=1):
    chi, y = mp.mpf(chi), mp.mpf(y)

    def u(T, h):
        c = y - T - chi*y*(1 - h)**2
        return mp.log(c) if c > 0 else None
    return u


def main():
    print('Lemma 3 at every date: four-period check. %d digits. Tolerance of the identities: %s relative plus %s absolute.\n' % (mp.mp.dps, ns(TOL, 2), ns(ABS, 2)))
    beta = '0.95'
    games = [
        ('quadratic loss (21), eta = 0.4', quadratic('0.4')),
        ('inflation cost with weight 1 + 3T (elasticity below one), eta = 0.4', weighted('0.4', '3', 1)),
        ('inflation cost with weight (1 + 20T)^2 (elasticity above one), eta = 0.4', weighted('0.4', '20', 2)),
        ('haircut that costs output, chi = 1', haircut_output('1')),
    ]
    states0 = [('no long-term debt inherited', ('0.33', '0', '0')),
               ('two-period bonds inherited', ('0.18', '0.16', '0')),
               ('two-period claims held', ('0.45', '-0.12', '0')),
               ('two- and three-period bonds inherited', ('0.12', '0.10', '0.13'))]
    states1 = [('no long-term debt inherited', ('0.25', '0')),
               ('two-period bonds inherited', ('0.10', '0.16')),
               ('two-period claims held', ('0.35', '-0.10'))]
    results = {}
    for name, u in games:
        print('=' * 110)
        print('PAYOFF: %s, beta = %s' % (name, beta))
        print('=' * 110)
        G = Game(name, u, beta)
        print(' Date 1 (the next government is that of period 2)')
        for lab, Z1 in states1:
            results[(name, 1, lab)] = check_date1(G, Z1, lab)
        print(' Date 0 (the next government is that of period 1)')
        for lab, Z0 in states0:
            swaps = ('L2', 'L3', 'L2 to L3') if lab.startswith('two- and three') else ('L2',)
            results[(name, 0, lab)] = check_date0(G, Z0, lab, swaps)
        print('   time so far %.0f s\n' % (time.time() - T_START))

    # ---- signs --------------------------------------------------------------------------
    print('=' * 110)
    print('SIGNS (one long-term security, the swap into it)')
    print('=' * 110)
    for name, u in games:
        for lab, _ in states0:
            if lab.startswith('two- and three'):
                continue
            r = results[(name, 0, lab)]['L2']
            b0 = mp.mpf(dict(states0)[lab][1])
            print('   %-46s %-30s  u_Th+W u_TT %s  borrows more %s  D pi_1(L) %s  D h1 %s' % (
                name, lab, ns(r['C'], 4), ns(r['borrow'], 4), ns(r['DqS'], 4), ns(r['Dh'], 4)))
            record('%s, %s: own dilution, D pi_1(L) <= 0' % (name, lab), r['DqS'] <= mp.mpf('1e-30'))
            if r['borrow'] > 0:
                small = abs(r['C']) < mp.mpf('1e-25')
                if b0 == 0:
                    if small:
                        record('%s, %s: the sum is zero and no long-term debt is inherited, so D h1 = 0' % (name, lab), abs(r['Dh']) < mp.mpf('1e-12'))
                    else:
                        record('%s, %s: no long-term debt inherited, D h1 > 0 exactly when the sum is negative' % (name, lab),
                               (r['Dh'] > 0) == (r['C'] < 0))
                elif b0 > 0 and (r['C'] < 0 or small):
                    record('%s, %s: long-term debt inherited and the sum not positive, so D h1 > 0' % (name, lab), r['Dh'] > 0)
        for lab, _ in states1:
            r = results[(name, 1, lab)]
            record('%s, date 1, %s: own dilution, D pi_2(L) <= 0' % (name, lab), r['Dpi'] <= mp.mpf('1e-30'))

    # ---- the four-period equilibrium ------------------------------------------------------
    print('\n' + '=' * 110)
    print('THE FOUR-PERIOD EQUILIBRIUM (menu S and L2 at date 0, D_{-1} = 1/2)')
    print('=' * 110)
    for name, u in games[:2]:
        G = Game(name, u, beta)
        Dm1 = mp.mpf('0.5')
        b = mp.mpf(beta)
        S4 = 1 + b + b*b + b**3
        e = G.period0(Dm1, [mp.mpf('0.95'), Dm1*(b + b*b + b**3)/S4/b/2, Dm1*(b + b*b + b**3)/S4/b/2])
        print(' %s' % name)
        print('   period 0: h0 = %s  Z_0 = (S %s, L2 %s)  maturity L2/(S+L2) = %s  T0 = %s' % (
            ns(e['h0']), ns(e['a0']), ns(e['b0']), ns(e['b0']/(e['a0'] + e['b0'])), ns(e['T0'])))
        print('   period 1: h1 = %s  Z_1 = (S %s, L2 %s)  T1 = %s' % (ns(e['h1']), ns(e['a1']), ns(e['b1']), ns(e['T1'])))
        print('   period 2: h2 = %s  D2 = %s  T2 = %s     period 3: h3 = %s  T3 = %s' % (
            ns(e['h2']), ns(e['D2']), ns(e['T2']), ns(e['h3']), ns(e['T3'])))
        record('%s: the four-period equilibrium is found (each government at a maximum)' % name, e['ok'])
        Z0 = (e['a0'], e['b0'], mp.mpf(0))
        r0 = check_date0(G, Z0, 'equilibrium issue of period 0', ('L2', 'L3'))
        worse, n = grid1(G, Z0, G.period1(Z0))
        record('%s: no point of a grid of %d choices of the period-1 government does better than its solution at the equilibrium issue' % (name, n), worse and n > 150)
        r1 = check_date1(G, (e['a1'], e['b1']), 'equilibrium issue of period 1')
        record('%s: at the equilibrium the period-1 government inflates less along the swap into L2 at date 0 (D h1 > 0)' % name, r0['L2']['Dh'] > 0)
        record('%s: at the equilibrium the period-1 government borrows more along that swap' % name, r0['L2']['borrow'] > 0)
        record('%s: at the equilibrium the period-2 government inflates less along the swap into L2 at date 1 (D h2 > 0)' % name, r1['Dh'] > 0)
        print('   time so far %.0f s\n' % (time.time() - T_START))

    n = sum(ok for _, ok in CHECKS)
    print('\n%d of %d checks passed' % (n, len(CHECKS)))
    print('ALL CHECKS PASSED' if n == len(CHECKS) else 'SOME CHECKS FAILED')


if __name__ == '__main__':
    main()
