"""Welfare magnitudes in the nominal example (Table 3, Appendix B.2).

For each row of the table the script computes three losses, each divided by lambda_pi:
  commitment     the period-0 government commits to the policies of periods 1 and 2 (Pi_1 = Pi_2 = 1),
  all short      the equilibrium without commitment when only short-term debt is issued (L_0 = 0),
                 with the level of debt chosen by the period-0 government,
  optimal        the equilibrium without commitment at the optimal issue (S_0, L_0).
It reports
  gain  = loss(all short) - loss(optimal),
  gap   = loss(all short) - loss(commitment),
  share = gain / gap,
  and the gain per period, gain/(1 + beta + beta^2), in percent. With the loss (21) measured in units
  of consumption per period, this is the rise in consumption in every period that is worth as much.
  The table in the paper reports the share only. The figure in units of consumption is printed here
  for reference: the example has no consumption, and the figure changes when both weights of the
  loss are scaled together, while the policies and the share do not.

Paper notation. D = D_{-1} = 1/2, lambda_pi = 1, eta = lambda_T/lambda_pi, eps = eta D^2.
Prices q_1 = beta/Pi_2 and q_0^S = beta/Pi_1. Budgets
  T_0 = D/Pi_0 - q_0^S (S_0 + q_1 L_0),   T_1 = (S_0 + q_1 L_0)/Pi_1 - q_1 D_1,   T_2 = D_1/Pi_2.

Three routes.
  Route A uses the function R of Appendix B.2, the loss of an equilibrium as a function of the three
          taxes. Optimal issue: the minimum of R. All short: the minimum of R subject to the period-1
          condition for D_1 with L_0 = 0. Commitment: the minimum of R without its last two terms.
  Route B does not use R or any first-order condition. It solves the three governments' problems by
          nested minimization of the losses themselves (Newton steps on finite differences):
          period 2 over Pi_2, period 1 over (Pi_1, D_1), period 0 over (Pi_0, S_0) with L_0 = 0 or
          over (Pi_0, S_0, L_0). Commitment: one minimization over (Pi_0, Pi_1, Pi_2, S_0, D_1).
  Route C is the leading order in eps:
          gain = beta^2 (1+beta)^3 eps^3 / [2 (1+beta+beta^2)^6],
          gap  = beta (1+3 beta+beta^2) eps^2 / [2 (1+beta+beta^2)^4],
          share = beta (1+beta)^3 eps / [(1+beta+beta^2)^2 (1+3 beta+beta^2)].
Routes A and B must agree to many digits. Route C must agree with them as eps goes to zero.
"""
import mpmath as mp

mp.mp.dps = 60
D = mp.mpf('0.5')            # D_{-1}, as in Table 3
ROWS = [('0.95', '0.005'), ('0.95', '0.0125'), ('0.95', '0.025'), ('0.95', '0.1'), ('0.95', '0.25'),
        ('0.5', '0.00025'), ('0.8', '0.00025'), ('0.99', '0.00025')]
TABLE = {  # Table 3 as printed: m0* exact, D0*/D_{-1} exact
    ('0.95', '0.005'): (0.928, 0.716), ('0.95', '0.0125'): (0.925, 0.715), ('0.95', '0.025'): (0.920, 0.713),
    ('0.95', '0.1'): (0.898, 0.702), ('0.95', '0.25'): (0.869, 0.684), ('0.5', '0.00025'): (0.545, 1.178),
    ('0.8', '0.00025'): (0.763, 0.870), ('0.99', '0.00025'): (0.985, 0.677)}
CHECKS = []


def record(label, ok):
    CHECKS.append((label, bool(ok)))
    print(('   PASS  ' if ok else '   FAIL  ') + label)


# =====================================================================================
# Route A: the function R of Appendix B.2
# =====================================================================================
def psi(z): return ((mp.sqrt(1 + 4*z) - 1)/2)**2
def dpsi(z): return 1 - 1/mp.sqrt(1 + 4*z)
def root(z): return (1 + mp.sqrt(1 + 4*z))/2       # Pi >= 1 with Pi (Pi - 1) = z


def R(beta, eta, T0, T1, T2, commit=False):
    P = T0 + beta*T1 + beta**2*T2
    val = (D/P - 1)**2/2 + eta/2*(T0**2 + beta*T1**2 + beta**2*T2**2)
    if not commit:
        val += beta/2*psi(eta*T1*(T1 + beta*T2)) + beta**2/2*psi(eta*T2**2)
    return val


def optimal_A(beta, eta):
    """Minimum of R: the first-order conditions (B-relax-foc), and the issue that attains it."""
    def foc(T0, T1, T2):
        P = T0 + beta*T1 + beta**2*T2
        a, b = dpsi(eta*T1*(T1 + beta*T2)), dpsi(eta*T2**2)
        return [eta*T0*P**3 + D*P - D**2, T0 - T1 - a*(T1 + beta*T2/2), T0 - T2*(1 + b) - a*T1/2]
    S = 1 + beta + beta**2
    T0, T1, T2 = mp.findroot(foc, (D/S, D/S, D/S))
    Pi2, Pi1 = root(eta*T2**2), root(eta*T1*(T1 + beta*T2))
    D1, q1 = Pi2*T2, beta/Pi2
    dq1 = -beta*(2*eta*D1/(4*Pi2**3 - 3*Pi2**2))/Pi2**2
    L0 = Pi1*(D1 - (q1/dq1)*(T2/T1 - 1))            # period-1 condition for D_1
    W1 = Pi1*(T1 + beta*T2)
    S0 = W1 - q1*L0
    return R(beta, eta, T0, T1, T2), dict(S0=S0, L0=L0, m0=L0/(S0 + L0), D0=S0 + L0)


def short_A(beta, eta):
    """Minimum of R over (T0, T2) with T1 tied to T2 by the period-1 condition for D_1 at L_0 = 0."""
    def T1_of(T2):
        Pi2 = root(eta*T2**2)
        D1 = Pi2*T2
        dPi2 = 2*eta*D1/(4*Pi2**3 - 3*Pi2**2)       # from Pi2^3 (Pi2 - 1) = eta D1^2
        return T2/(1 - D1*dPi2/Pi2)                 # T2/T1 - 1 = D1 q1'/q1 = -D1 Pi2'/Pi2
    f = lambda T0, T2: R(beta, eta, T0, T1_of(T2), T2)
    g = lambda a, b: [mp.diff(lambda x: f(x, b), a), mp.diff(lambda y: f(a, y), b)]
    S = 1 + beta + beta**2
    T0, T2 = mp.findroot(g, (D/S, D/S))
    T1 = T1_of(T2)
    S0 = root(eta*T1*(T1 + beta*T2))*(T1 + beta*T2)   # W_1 = Pi_1 (T_1 + beta T_2), and S_0 = W_1
    return f(T0, T2), dict(S0=S0, D0=S0)


def commit_A(beta, eta):
    """Commitment: Pi_1 = Pi_2 = 1, equal taxes T, and eta T P^3 = D (D - P) with P = (1+beta+beta^2) T."""
    S = 1 + beta + beta**2
    T = mp.findroot(lambda t: eta*t*(S*t)**3 - D*(D - S*t), D/S)
    return R(beta, eta, T, T, T, commit=True), D/(S*T)


# =====================================================================================
# Route B: nested minimization of the losses themselves
# =====================================================================================
def newton_min(f, x0, h, tol, maxit=60):
    """Minimize f by Newton's method with central-difference gradient and Hessian. Returns x, f(x), H."""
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
    raise RuntimeError('newton_min did not converge')


def is_posdef(H):
    try:
        mp.cholesky(H)
        return True
    except Exception:
        return False


H_IN, TOL_IN = mp.mpf('1e-15'), mp.mpf('1e-26')    # inner problems (periods 1 and 2)
H_OUT, TOL_OUT = mp.mpf('1e-12'), mp.mpf('1e-20')  # period 0


def loss2(eta, D1, Pi2):
    return (Pi2 - 1)**2/2 + eta/2*(D1/Pi2)**2


def period2_B(eta, D1):
    (Pi2,), F2, _ = newton_min(lambda P: loss2(eta, D1, P), [1 + eta*D1**2], H_IN, TOL_IN)
    return Pi2, F2


def loss1(beta, eta, S0, L0, Pi1, D1):
    Pi2, F2 = period2_B(eta, D1)
    q1 = beta/Pi2
    T1 = (S0 + q1*L0)/Pi1 - q1*D1
    return (Pi1 - 1)**2/2 + eta/2*T1**2 + beta*F2


class Game:
    """Three-period game without commitment, solved by nested minimization."""

    def __init__(self, beta, eta):
        self.beta, self.eta = beta, eta
        self.start1 = None
        self.pd1 = True

    def period1(self, S0, L0):
        beta, eta = self.beta, self.eta
        W = S0 + beta*L0
        x0 = self.start1 or (1 + eta*W**2/(1 + beta), W/(1 + beta))
        (Pi1, D1), F1, H = newton_min(lambda P, d: loss1(beta, eta, S0, L0, P, d), x0, H_IN, TOL_IN)
        self.start1 = (Pi1, D1)
        self.pd1 = self.pd1 and is_posdef(H)
        return Pi1, D1, F1

    def loss0(self, Pi0, S0, L0):
        beta, eta = self.beta, self.eta
        Pi1, D1, F1 = self.period1(S0, L0)
        Pi2, _ = period2_B(eta, D1)
        T0 = D/Pi0 - beta/Pi1*(S0 + beta/Pi2*L0)
        return (Pi0 - 1)**2/2 + eta/2*T0**2 + beta*F1

    def all_short(self):
        beta, eta = self.beta, self.eta
        S = 1 + beta + beta**2
        self.start1 = None
        x, V, H = newton_min(lambda P, s: self.loss0(P, s, mp.mpf(0)), (1 + eta*D**2/S, (1 + beta)*D/S), H_OUT, TOL_OUT)
        return V, dict(Pi0=x[0], S0=x[1], D0=x[1]), is_posdef(H)

    def optimal(self):
        beta, eta = self.beta, self.eta
        S = 1 + beta + beta**2
        m = (1 + beta)/(3 - beta**2)                       # leading-order maturity and debt, eq. (23)
        D0 = D*(1 + beta)*(3 - beta**2)/(2*S)
        self.start1 = None
        x, V, H = newton_min(self.loss0, (1 + eta*D**2/S, (1 - m)*D0, m*D0), H_OUT, TOL_OUT)
        S0, L0 = x[1], x[2]
        return V, dict(Pi0=x[0], S0=S0, L0=L0, D0=S0 + L0, m0=L0/(S0 + L0)), is_posdef(H)


def commit_B(beta, eta):
    """Commitment by direct minimization over (Pi_0, Pi_1, Pi_2, S_0, D_1), with L_0 = 0.
    Under commitment maturity does not matter (Lemma 1), so short-term debt is without loss."""
    S = 1 + beta + beta**2

    def loss(Pi0, Pi1, Pi2, S0, D1):
        T0 = D/Pi0 - beta/Pi1*S0
        T1 = S0/Pi1 - beta/Pi2*D1
        T2 = D1/Pi2
        return ((Pi0 - 1)**2/2 + eta/2*T0**2 + beta*((Pi1 - 1)**2/2 + eta/2*T1**2)
                + beta**2*((Pi2 - 1)**2/2 + eta/2*T2**2))
    x, V, H = newton_min(loss, (1 + eta*D**2/S, 1, 1, (1 + beta)*D/S, D/S), H_OUT, TOL_OUT)
    return V, x, is_posdef(H)


# =====================================================================================
# Route C: leading order
# =====================================================================================
def leading(beta, eps):
    S = 1 + beta + beta**2
    gain = beta**2*(1 + beta)**3*eps**3/(2*S**6)
    gap = beta*(1 + 3*beta + beta**2)*eps**2/(2*S**4)
    return gain, gap, gain/gap


def main():
    print('Nominal example: welfare magnitudes. D_{-1} = 1/2, lambda_pi = 1, eps = eta D_{-1}^2. Losses divided by lambda_pi.\n')
    out = {}
    print('ROUTE A (function R of Appendix B.2) and ROUTE B (nested minimization of the losses)')
    for bs, es in ROWS:
        beta, eps = mp.mpf(bs), mp.mpf(es)
        eta = eps/D**2
        S = 1 + beta + beta**2
        # Route A
        Ro, io = optimal_A(beta, eta)
        Rs, is_ = short_A(beta, eta)
        Rc, Pi0c = commit_A(beta, eta)
        # Route B
        gme = Game(beta, eta)
        Vs, js, pds = gme.all_short()
        Vo, jo, pdo = gme.optimal()
        Vc, xc, pdc = commit_B(beta, eta)
        gainA, gapA = Rs - Ro, Rs - Rc
        gainB, gapB = Vs - Vo, Vs - Vc
        print('\nbeta = %s, eps = %s' % (bs, es))
        print('   loss           commitment              all short               optimal maturity')
        print('   Route A   %s  %s  %s' % (mp.nstr(Rc, 20), mp.nstr(Rs, 20), mp.nstr(Ro, 20)))
        print('   Route B   %s  %s  %s' % (mp.nstr(Vc, 20), mp.nstr(Vs, 20), mp.nstr(Vo, 20)))
        print('   gain  A %s   B %s' % (mp.nstr(gainA, 15), mp.nstr(gainB, 15)))
        print('   gap   A %s   B %s' % (mp.nstr(gapA, 15), mp.nstr(gapB, 15)))
        print('   share A %s   B %s' % (mp.nstr(gainA/gapA, 15), mp.nstr(gainB/gapB, 15)))
        print('   optimal issue: m0* A %s  B %s;  D0*/D A %s  B %s;  all short: D0/D A %s  B %s' % (
            mp.nstr(io['m0'], 12), mp.nstr(jo['m0'], 12), mp.nstr(io['D0']/D, 12), mp.nstr(jo['D0']/D, 12),
            mp.nstr(is_['D0']/D, 12), mp.nstr(js['D0']/D, 12)))
        tol = mp.mpf('1e-25')
        record('%s, %s: the three losses agree between routes A and B to 1e-25' % (bs, es),
               abs(Rc - Vc) < tol and abs(Rs - Vs) < tol and abs(Ro - Vo) < tol)
        record('%s, %s: gain and gap agree between the routes to 12 significant digits' % (bs, es),
               abs(gainA - gainB) < mp.mpf('1e-12')*gainA and abs(gapA - gapB) < mp.mpf('1e-12')*gapA)
        record('%s, %s: the issues agree (m0*, D0*, and the all-short D0), and Route B is at a minimum in every problem' % (bs, es),
               abs(io['m0'] - jo['m0']) < mp.mpf('1e-9') and abs(io['D0'] - jo['D0']) < mp.mpf('1e-9')
               and abs(is_['D0'] - js['D0']) < mp.mpf('1e-12') and pds and pdo and pdc and gme.pd1)
        record('%s, %s: commitment has Pi_1 = Pi_2 = 1 in Route B, and the same Pi_0 as Route A' % (bs, es),
               abs(xc[1] - 1) < mp.mpf('1e-15') and abs(xc[2] - 1) < mp.mpf('1e-15') and abs(xc[0] - Pi0c) < mp.mpf('1e-15'))
        tm, td = TABLE[(bs, es)]
        record('%s, %s: m0* and D0*/D_{-1} are those of Table 3' % (bs, es),
               abs(float(jo['m0']) - tm) < 6e-4 and abs(float(jo['D0']/D) - td) < 6e-4)
        record('%s, %s: loss(optimal) < loss(all short), and loss(commitment) < loss(optimal)' % (bs, es),
               Rc < Ro < Rs)
        out[(bs, es)] = (beta, eps, Rc, Rs, Ro, gainA, gapA)

    print('\n\nTABLE 3, new columns (from Route A, confirmed by Route B)')
    print('%5s %8s %14s %14s %14s %12s %18s %18s' % ('beta', 'eps', 'gain', 'gap', 'share, pct', 'lead. order', 'gain/period, pct', 'gain/commit., pct'))
    for (bs, es), (beta, eps, Rc, Rs, Ro, gain, gap) in out.items():
        S = 1 + beta + beta**2
        gl, pl, sl = leading(beta, eps)
        print('%5s %8s %14s %14s %14s %12s %18s %18s' % (
            bs, es, mp.nstr(gain, 6), mp.nstr(gap, 6), mp.nstr(100*gain/gap, 6), mp.nstr(100*sl, 6),
            mp.nstr(100*gain/S, 6), mp.nstr(100*gain/Rc, 6)))

    print('\n\nROUTE C (leading order) against Route A as eps falls')
    print('%5s %8s %16s %16s %16s' % ('beta', 'eps', 'gain/leading', 'gap/leading', 'share/leading'))
    for bs in ['0.95', '0.5']:
        beta = mp.mpf(bs)
        prev = None
        for es in ['1e-2', '1e-3', '1e-4', '1e-5']:
            eps = mp.mpf(es)
            eta = eps/D**2
            Ro, _ = optimal_A(beta, eta)
            Rs, _ = short_A(beta, eta)
            Rc, _ = commit_A(beta, eta)
            gl, pl, sl = leading(beta, eps)
            r = ((Rs - Ro)/gl, (Rs - Rc)/pl, (Rs - Ro)/(Rs - Rc)/sl)
            print('%5s %8s %16s %16s %16s' % (bs, es, mp.nstr(r[0], 10), mp.nstr(r[1], 10), mp.nstr(r[2], 10)))
            prev = (eps, r)
        eps, r = prev
        record('beta = %s: at eps = 1e-5 the exact gain, gap and share equal the leading-order formulas within 1e-3' % bs,
               all(abs(v - 1) < mp.mpf('1e-3') for v in r))

    n = sum(ok for _, ok in CHECKS)
    print('\n%d of %d checks passed' % (n, len(CHECKS)))
    print('ALL CHECKS PASSED' if n == len(CHECKS) else 'SOME CHECKS FAILED')


if __name__ == '__main__':
    main()
