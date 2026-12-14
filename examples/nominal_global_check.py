"""Global optimality of the nominal example at small tax cost (Proposition 5(3), Appendix B.2).

Paper notation. Loss divided by lambda_pi, so eta = lambda_T/lambda_pi. D = D_{-1}.
Prices q_1 = beta/Pi_2, q_0^S = beta/Pi_1. Burden W_1 = S_0 + q_1 L_0. Debt left D_1 = h_1 L_0 + S_1.

Step 2 of the proof: every equilibrium after an issue with W_1^0 = S_0 + beta L_0 > 0 has loss
  R(T0,T1,T2) = 1/2 (D/P - 1)^2 + eta/2 (T0^2 + beta T1^2 + beta^2 T2^2)
              + beta/2 psi(eta T1 (T1 + beta T2)) + beta^2/2 psi(eta T2^2),
with P = T0 + beta T1 + beta^2 T2 and psi(z) = ((sqrt(1+4z)-1)/2)^2 = (Pi-1)^2 for Pi(Pi-1) = z.
R is strictly convex on K = {T0,T1,T2 >= 0, 0 < P <= D}. Step 3 recovers (S_0, L_0) from the
period-1 conditions and checks that the period-1 government's choice there is its global optimum.

The script
  1. solves the first-order conditions of R and recovers the issue, row by row of Table B.1;
  2. checks that the recovered issue is an equilibrium: Newton on the period-1 conditions returns
     the same choice, and the total loss is stationary in (Pi_0, S_0, L_0);
  3. checks the period-1 step of the proof: the Hessian of the period-1 loss in (Pi_1, T_2) is
     positive definite on the rectangle of the proof, and a grid search over a wide box finds no
     better choice;
  4. searches a grid of issues (D_0 >= 0, S_0 and L_0 of either sign), solving each period-1 problem by
     grid search, and finds no issue below min R;
  5. reports the limit of m_0* as eps -> 0 and the first correction in eps.
"""
import numpy as np
import mpmath as mp

mp.mp.dps = 30
D = mp.mpf('0.5')            # D_{-1}, as in Table B.1
ROWS = [('0.95', '0.005'), ('0.95', '0.0125'), ('0.95', '0.025'), ('0.95', '0.1'), ('0.95', '0.25'),
        ('0.5', '0.00025'), ('0.8', '0.00025'), ('0.99', '0.00025')]
TABLE = {  # Table B.1: m0* exact, D0*/D_{-1} exact
    ('0.95', '0.005'): (0.928, 0.716), ('0.95', '0.0125'): (0.925, 0.715), ('0.95', '0.025'): (0.920, 0.713),
    ('0.95', '0.1'): (0.898, 0.702), ('0.95', '0.25'): (0.869, 0.684), ('0.5', '0.00025'): (0.545, 1.178),
    ('0.8', '0.00025'): (0.763, 0.870), ('0.99', '0.00025'): (0.985, 0.677)}


def psi(z): return ((mp.sqrt(1 + 4*z) - 1)/2)**2
def dpsi(z): return 1 - 1/mp.sqrt(1 + 4*z)
def root(z): return (1 + mp.sqrt(1 + 4*z))/2       # Pi >= 1 with Pi(Pi-1) = z, z >= 0


def relaxed(beta, eta):
    """Minimizer of R: first-order conditions in (T0, T1, T2)."""
    def foc(T0, T1, T2):
        P = T0 + beta*T1 + beta**2*T2
        a, b = dpsi(eta*T1*(T1 + beta*T2)), dpsi(eta*T2**2)
        return [eta*T0*P**3 + D*P - D**2, T0 - T1 - a*(T1 + beta*T2/2), T0 - T2*(1 + b) - a*T1/2]
    S = 1 + beta + beta**2
    return mp.findroot(foc, (D/S, D/S, D/S))


def R(beta, eta, T0, T1, T2):
    P = T0 + beta*T1 + beta**2*T2
    return ((D/P - 1)**2/2 + eta/2*(T0**2 + beta*T1**2 + beta**2*T2**2)
            + beta/2*psi(eta*T1*(T1 + beta*T2)) + beta**2/2*psi(eta*T2**2))


def recover(beta, eta, T0, T1, T2):
    """Issue (S0, L0) and inflation implied by the relaxed allocation (Step 3)."""
    Pi2, Pi1 = root(eta*T2**2), root(eta*T1*(T1 + beta*T2))
    D1, q1 = Pi2*T2, beta/Pi2
    dPi2 = 2*eta*D1/(4*Pi2**3 - 3*Pi2**2)           # from Pi2^3 (Pi2 - 1) = eta D1^2
    dq1 = -beta*dPi2/Pi2**2
    h1L0 = D1 - (q1/dq1)*(T2/T1 - 1)                  # period-1 condition for D1
    L0 = Pi1*h1L0
    W1 = Pi1*(T1 + beta*T2)                           # period-1 budget
    S0 = W1 - q1*L0
    Pi0 = D/(T0 + beta*T1 + beta**2*T2)
    return dict(S0=S0, L0=L0, D0=S0 + L0, m0=L0/(S0 + L0), W1=W1, D1=D1, Pi0=Pi0, Pi1=Pi1, Pi2=Pi2)


# ---------- period-2 and period-1 problems (exact) ----------
def period2(beta, eta, D1):
    Pi2 = mp.findroot(lambda P: P**3*(P - 1) - eta*D1**2, 1 + eta*D1**2)
    T2 = D1/Pi2
    return Pi2, T2, (Pi2 - 1)**2/2 + eta/2*T2**2


def loss1(beta, eta, S0, L0, Pi1, D1):
    Pi2, T2, F2 = period2(beta, eta, D1)
    q1 = beta/Pi2
    T1 = (S0 + q1*L0)/Pi1 - q1*D1
    return (Pi1 - 1)**2/2 + eta/2*T1**2 + beta*F2


def period1_newton(beta, eta, S0, L0, start):
    f = lambda P, D1: loss1(beta, eta, S0, L0, P, D1)
    g = lambda P, D1: [mp.diff(lambda x: f(x, D1), P), mp.diff(lambda y: f(P, y), D1)]
    return mp.findroot(g, start)


def total_loss(beta, eta, S0, L0, Pi0, start):
    Pi1, D1 = period1_newton(beta, eta, S0, L0, start)
    Pi2, T2, F2 = period2(beta, eta, D1)
    W1 = S0 + beta/Pi2*L0
    T0 = D/Pi0 - beta/Pi1*W1
    return (Pi0 - 1)**2/2 + eta/2*T0**2 + beta*loss1(beta, eta, S0, L0, Pi1, D1)


# ---------- the period-1 step on the rectangle (numpy, analytic derivatives) ----------
def period1_np(beta, eta, S0, L0, Pi1, t):
    """Loss, gradient and Hessian of the period-1 loss in (Pi1, t), t = T2, D1 = Pi2(t) t."""
    s = np.sqrt(1 + 4*eta*t**2)
    Pi2 = (1 + s)/2
    dPi2 = 2*eta*t/s
    d2Pi2 = 2*eta/s - 8*eta**2*t**2/s**3
    B = S0 + beta*L0/Pi2
    dB = -beta*L0*dPi2/Pi2**2
    d2B = -beta*L0*(d2Pi2/Pi2**2 - 2*dPi2**2/Pi2**3)
    T1 = B/Pi1 - beta*t
    T1P, T1PP, T1t, T1tt, T1Pt = -B/Pi1**2, 2*B/Pi1**3, dB/Pi1 - beta, d2B/Pi1, -dB/Pi1**2
    ps = ((s - 1)/2)**2
    dps = 2*eta*t*(s - 1)/s
    d2ps = 2*eta*(s - 1)/s + 8*eta**2*t**2/s**3
    L = (Pi1 - 1)**2/2 + eta/2*T1**2 + beta*(ps/2 + eta/2*t**2)
    G = ((Pi1 - 1) + eta*T1*T1P, eta*T1*T1t + beta*(dps/2 + eta*t))
    HPP = 1 + eta*(T1P**2 + T1*T1PP)
    HPt = eta*(T1P*T1t + T1*T1Pt)
    Htt = eta*(T1t**2 + T1*T1tt) + beta*(d2ps/2 + eta)
    return L, G, (HPP, HPt, Htt)


def period1_grid_min(beta, eta, S0, L0, tmax, n=1500):
    """Global minimum of the period-1 loss by grid search over t, with Pi1 optimized for each t."""
    t = np.linspace(0, tmax, n)
    s = np.sqrt(1 + 4*eta*t**2)
    Pi2 = (1 + s)/2
    B = S0 + beta*L0/Pi2
    Pi1 = np.ones_like(t)
    for _ in range(60):                                  # Newton on the Pi1 condition, t fixed
        T1 = B/Pi1 - beta*t
        g = (Pi1 - 1) - eta*T1*B/Pi1**2
        dg = 1 + eta*(B/Pi1**2)**2 + 2*eta*T1*B/Pi1**3
        Pi1 = np.clip(Pi1 - g/dg, 0.05, 50)
    T1 = B/Pi1 - beta*t
    L = (Pi1 - 1)**2/2 + eta/2*T1**2 + beta*(((s - 1)/2)**2/2 + eta/2*t**2)
    i = np.argmin(L, axis=-1)
    return L, Pi1, t, i


def main():
    print('Nominal example: global argument of Appendix B.2. D_{-1} = 1/2, lambda_pi = 1, eps = eta D_{-1}^2.\n')
    hdr = ('beta', 'eps', 'm0* (relax)', 'table', 'D0*/D (relax)', 'table', 'min R', 'period-1 FOC', 'period-0 grad')
    print('%5s %8s %16s %6s %16s %6s %14s %12s %12s' % hdr)
    results = {}
    for bs, es in ROWS:
        beta, eps = mp.mpf(bs), mp.mpf(es)
        eta = eps/D**2
        T0, T1, T2 = relaxed(beta, eta)
        P = T0 + beta*T1 + beta**2*T2
        assert T0 > 0 and T1 > 0 and T2 > 0 and P < D, 'minimizer not interior'
        r = recover(beta, eta, T0, T1, T2)
        Rmin = R(beta, eta, T0, T1, T2)
        # period-1 Newton from a neutral start returns the recovered choice
        Pi1n, D1n = period1_newton(beta, eta, r['S0'], r['L0'], (1 + eta*r['W1']**2/(1 + beta), r['W1']/(1 + beta)))
        err1 = max(abs(Pi1n - r['Pi1']), abs(D1n - r['D1']))
        # total loss stationary in (Pi0, S0, L0); its value equals min R
        st = (r['Pi1'], r['D1'])
        V = lambda Pi0, S0, L0: total_loss(beta, eta, S0, L0, Pi0, st)
        grad = [mp.diff(lambda x: V(x, r['S0'], r['L0']), r['Pi0']),
                mp.diff(lambda x: V(r['Pi0'], x, r['L0']), r['S0']),
                mp.diff(lambda x: V(r['Pi0'], r['S0'], x), r['L0'])]
        gap = abs(V(r['Pi0'], r['S0'], r['L0']) - Rmin)
        assert gap < mp.mpf('1e-20'), 'equilibrium loss differs from min R'
        tm, td = TABLE[(bs, es)]
        print('%5s %8s %16s %6.3f %16s %6.3f %14s %12s %12s' % (
            bs, es, mp.nstr(r['m0'], 12), tm, mp.nstr(r['D0']/D, 12), td, mp.nstr(Rmin, 10),
            mp.nstr(err1, 2), mp.nstr(max(abs(x) for x in grad), 2)))
        assert abs(float(r['m0']) - tm) < 6e-4 and abs(float(r['D0']/D) - td) < 6e-4, 'table mismatch'
        results[(bs, es)] = (beta, eta, r, Rmin)

    print('\nStep 3: Hessian of the period-1 loss in (Pi1, T2) on the rectangle')
    print('  |Pi1 - 1| <= sqrt(2F*), 0 <= T2 <= sqrt(2F*/(beta eta)), F* = candidate period-1 loss.')
    print('%5s %8s %12s %14s %14s %16s %14s' % ('beta', 'eps', 'F*', 'min H_PP', 'min det H', 'eta beta(1+beta)', 'grid min - F*'))
    for key, (beta, eta, r, Rmin) in results.items():
        b, e = float(beta), float(eta)
        S0, L0 = float(r['S0']), float(r['L0'])
        T2c = float(r['D1']/r['Pi2'])
        Fs = float(loss1(beta, eta, r['S0'], r['L0'], r['Pi1'], r['D1']))
        L, G, _ = period1_np(b, e, S0, L0, float(r['Pi1']), T2c)
        assert abs(G[0]) < 1e-12 and abs(G[1]) < 1e-12, 'candidate not stationary'
        P = np.linspace(1 - np.sqrt(2*Fs), 1 + np.sqrt(2*Fs), 401)[:, None]
        t = np.linspace(0, np.sqrt(2*Fs/(b*e)), 401)[None, :]
        _, _, (HPP, HPt, Htt) = period1_np(b, e, S0, L0, P, t)
        det = HPP*Htt - HPt**2
        assert HPP.min() > 0 and det.min() > 0, 'Hessian not positive definite on the rectangle'
        # wide grid search: no choice beats the candidate
        Lg, _, _, i = period1_grid_min(b, e, S0, L0, tmax=20*np.sqrt(2*Fs/(b*e)) + 5, n=20001)
        print('%5s %8s %12.4e %14.6f %14.4e %16.4e %14.2e' % (
            key[0], key[1], Fs, HPP.min(), det.min(), e*b*(1 + b), Lg[i] - Fs))
        assert Lg[i] - Fs > -1e-12, 'grid search found a better period-1 choice'

    print('\nIssues: grid over D0 in [0, 2 D_{-1}] and m0 in [-2, 4] (S0 and L0 of either sign),')
    print('each period-1 problem solved by grid search, Pi0 optimized. Smallest loss found vs min R:')
    for key in [('0.95', '0.025'), ('0.95', '0.25'), ('0.5', '0.00025')]:
        beta, eta, r, Rmin = results[key]
        b, e, d = float(beta), float(eta), float(D)
        D0g = np.linspace(0, 2*d, 121)
        m0g = np.linspace(-2, 4, 121)
        best = (np.inf, None)
        tmax = 3*d
        for D0 in D0g:
            L0 = m0g*D0
            S0 = D0 - L0
            Lg, Pi1g, tg, i = period1_grid_min(b, e, S0[:, None], L0[:, None], tmax=tmax, n=1200)
            k = np.arange(len(m0g))
            F1, Pi1, t = Lg[k, i], Pi1g[k, i], tg[i]
            Pi2 = (1 + np.sqrt(1 + 4*e*t**2))/2
            W1 = S0 + b/Pi2*L0
            rev = b/Pi1*W1
            Pi0 = np.ones_like(rev)
            for _ in range(60):                          # Newton on the Pi0 condition
                T0 = d/Pi0 - rev
                g = (Pi0 - 1) - e*T0*d/Pi0**2
                dg = 1 + e*(d/Pi0**2)**2 + 2*e*T0*d/Pi0**3
                Pi0 = np.clip(Pi0 - g/dg, 0.05, 50)
            T0 = d/Pi0 - rev
            V = (Pi0 - 1)**2/2 + e/2*T0**2 + b*F1
            j = np.argmin(V)
            if V[j] < best[0]:
                best = (V[j], (D0, m0g[j]))
        print('  beta %s eps %s: grid min %.10f at D0/D = %.3f, m0 = %.3f; min R %.10f; gap %.2e' % (
            key[0], key[1], best[0], best[1][0]/d, best[1][1], float(Rmin), best[0] - float(Rmin)))
        assert best[0] - float(Rmin) > -1e-10, 'an issue beats the lower bound'

    print('\nLimit and first correction at beta = 0.95:')
    beta = mp.mpf('0.95')
    lim = (1 + beta)/(3 - beta**2)
    for es in ['1e-6', '1e-5', '1e-4']:
        eps = mp.mpf(es)
        T0, T1, T2 = relaxed(beta, eps/D**2)
        m0 = recover(beta, eps/D**2, T0, T1, T2)['m0']
        print('  eps %s: m0* = %s, (1+beta)/(3-beta^2) = %s, (m0* - limit)/eps = %s' % (
            es, mp.nstr(m0, 14), mp.nstr(lim, 14), mp.nstr((m0 - lim)/eps, 10)))
    print('\nAll checks passed.')


if __name__ == '__main__':
    main()
