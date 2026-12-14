"""The rigid-price example with the zero lower bound (Appendix B.6): the solver used by zlb_one_shock.py.

Model as in the paper:
beta=0.95, kappa_Y=0.33, lambda_Y=lambda_T=0.01, D_-1=1, Ybar=1, static Phillips curve
Pi_t-1 = kappa_Y (Y_t-1) in periods 0 and 1, Y_2 = 1.
Payoff in t=0,1: -(1/2)[a_pi (Pi_t-1)^2 + lambda_T T_t^2], a_pi = 1+lambda_Y/kappa_Y^2.
Payoff in t=2:   -(1/2)[a_2 (Pi_2-1)^2 + lambda_T T_2^2].
Prices: q0S = beta*rho*Y0/(Y1*Pi1) with rho = xi1/xi0,  q1 = beta*xi21*Y1/Pi2 with xi21 = xi2/xi1.
Zero bound q0S <= 1.

Cases:
  (a) a_2 = 1,    xi21 = 1      : the specification the printed numbers use (period-2 output gap is zero).
  (b) a_2 = 1,    xi21 = 1/1.12 : a transitory demand shock (xi2 = xi0).
  (c) a_2 = a_pi, xi21 = 1      : the payoff of periods 0 and 1 used in period 2 as well.
For each case and each rho in {1, 1.12}: the optimum m0*, D0, nu0, gamma0*W1, the two terms of the margin,
and a grid of Vhat0(m0) on [-6, 6] to check that Vhat0 has a single peak there (A8).
Also the period-1 bond price q1 at the optimum and the points of the grid at which q1 exceeds one
(the example imposes the zero bound in period 0 only)."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np
from scipy.optimize import fsolve, brentq, minimize_scalar

beta, kappa, lam_y, lam_T, Dm1 = 0.95, 0.33, 0.01, 0.01, 1.0
a_pi = 1 + lam_y / kappa**2

class Model:
    def __init__(self, a2, xi21, rho):
        self.a2, self.xi21, self.rho = a2, xi21, rho
        self.g1 = np.array([1.02, 0.5])
    @staticmethod
    def Y(Pi): return 1 + (Pi - 1) / kappa
    def Pi2(self, D1):
        # a2 (P-1) = lam_T D1^2 / P^3  <=>  a2 P^4 - a2 P^3 - lam_T D1^2 = 0, root P >= 1
        f = lambda P: self.a2 * P**4 - self.a2 * P**3 - lam_T * D1**2
        hi = 3.0
        while f(hi) < 0: hi *= 2
        return brentq(f, 1.0, hi, xtol=1e-15)
    def dPi2(self, D1):
        P = self.Pi2(D1)
        return 2 * lam_T * D1 / (self.a2 * (4 * P**3 - 3 * P**2))
    def V2(self, D1):
        P = self.Pi2(D1)
        return -self.a2 * (P - 1)**2 / 2 - lam_T * (D1 / P)**2 / 2
    def q1(self, Pi1, D1): return beta * self.xi21 * self.Y(Pi1) / self.Pi2(D1)
    def T1(self, Pi1, D1, S0, L0):
        q = self.q1(Pi1, D1); return (S0 + q * L0) / Pi1 - q * D1
    def foc1(self, x, S0, L0):
        Pi1, D1 = x
        P2 = self.Pi2(D1); q = self.q1(Pi1, D1); T1 = (S0 + q * L0) / Pi1 - q * D1
        dq_dPi = beta * self.xi21 / (kappa * P2)
        dq_dD = -beta * self.xi21 * self.Y(Pi1) * self.dPi2(D1) / P2**2
        dT_dPi = -(S0 + q * L0) / Pi1**2 + (L0 / Pi1 - D1) * dq_dPi
        dT_dD = -q + (L0 / Pi1 - D1) * dq_dD
        dV2 = -lam_T * D1 / P2**2       # envelope: V2'(D1) = -lam_T T2 / Pi2
        return [-a_pi * (Pi1 - 1) - lam_T * T1 * dT_dPi, -lam_T * T1 * dT_dD + beta * dV2]
    def period1(self, S0, L0):
        x = fsolve(self.foc1, self.g1, args=(S0, L0), xtol=1e-14)
        x = fsolve(self.foc1, x, args=(S0, L0), xtol=1e-15)
        self.g1 = x
        Pi1, D1 = x
        T1 = self.T1(Pi1, D1, S0, L0)
        V1 = -a_pi * (Pi1 - 1)**2 / 2 - lam_T * T1**2 / 2 + beta * self.V2(D1)
        return dict(Pi1=Pi1, D1=D1, q1=self.q1(Pi1, D1), T1=T1, V1=V1, Y1=self.Y(Pi1),
                    res=float(np.max(np.abs(self.foc1(x, S0, L0)))))
    def period0(self, Pi0, D0, m0):
        S0, L0 = (1 - m0) * D0, m0 * D0
        s = self.period1(S0, L0)
        q0S = beta * self.rho * self.Y(Pi0) / (s['Y1'] * s['Pi1'])
        W1 = S0 + s['q1'] * L0
        T0 = Dm1 / Pi0 - q0S * W1
        u0 = -a_pi * (Pi0 - 1)**2 / 2 - lam_T * T0**2 / 2
        return dict(s, q0S=q0S, W1=W1, T0=T0, u0=u0, V0=u0 + beta * s['V1'], S0=S0, L0=L0)
    def zlb_Pi0(self, D0, m0):
        s = self.period1((1 - m0) * D0, m0 * D0)
        return 1 + kappa * (s['Y1'] * s['Pi1'] / (beta * self.rho) - 1)
    def Vhat0(self, m0, x0=(1.0, 0.7)):
        g = lambda f, x, h=1e-6: (f(x + h) - f(x - h)) / (2 * h)
        def foc(x):
            Pi0, D0 = x
            return [g(lambda p: self.period0(p, D0, m0)['V0'], Pi0),
                    g(lambda d: self.period0(Pi0, d, m0)['V0'], D0)]
        x = fsolve(foc, x0, xtol=1e-12)
        r = self.period0(x[0], x[1], m0)
        if r['q0S'] <= 1:
            return r['V0'], x[0], x[1], False
        VD = lambda d: self.period0(self.zlb_Pi0(d, m0), d, m0)['V0']
        D0 = fsolve(lambda d: g(VD, d[0]), [x[1]], xtol=1e-12)[0]
        return VD(D0), self.zlb_Pi0(D0, m0), D0, True

def margin_terms(M, m0):
    V, Pi0, D0, bind = M.Vhat0(m0)
    r = M.period0(Pi0, D0, m0)
    gamma0 = lam_T * r['T0']
    g = lambda f, x, h=1e-6: (f(x + h) - f(x - h)) / (2 * h)
    nu0 = g(lambda p: M.period0(p, D0, m0)['u0'], Pi0) / g(lambda p: M.period0(p, D0, m0)['q0S'], Pi0) if bind else 0.0
    q1s = r['q1']
    def at(t):
        s = M.period1(r['S0'] - q1s * t, r['L0'] + t)
        return np.array([beta * M.rho * M.Y(Pi0) / (s['Y1'] * s['Pi1']), s['q1'], s['V1']])
    h = 1e-5
    dm_dt = (D0 - r['L0'] * (1 - q1s)) / D0**2
    d = (at(h) - at(-h)) / (2 * h) / dm_dt
    first = (gamma0 * r['W1'] - nu0) * d[0]
    second = gamma0 * r['q0S'] * r['L0'] * d[1]
    return dict(D0=D0, Pi0=Pi0, q0S=r['q0S'], bind=bind, gamma0W1=gamma0 * r['W1'], nu0=nu0,
                first=first, second=second, dV1=d[2], q1=q1s)

def optimum(M, lo, hi):
    res = minimize_scalar(lambda m: -M.Vhat0(m)[0], bounds=(lo, hi), method='bounded',
                          options=dict(xatol=1e-9))
    return res.x

if __name__ == '__main__':
    cases = [('(a) a2=1, xi2/xi1=1 (printed numbers)', 1.0, 1.0),
             ('(b) a2=1, xi2/xi1=1/1.12 (transitory shock)', 1.0, 1 / 1.12),
             ('(c) a2=a_pi, xi2/xi1=1 (payoff as displayed for every t)', a_pi, 1.0)]
    grid = np.round(np.arange(-6.0, 6.0001, 0.25), 4)
    for name, a2, xi21 in cases:
        print('=' * 78); print(name)
        for rho in (1.0, 1.12):
            M = Model(a2, xi21, rho)
            vals, q1s = {}, {}
            for half in (grid[grid >= 0], grid[grid < 0][::-1]):   # continuation outward from m0 = 0
                M.g1, x0 = np.array([1.02, 0.5]), (1.0, 0.7)
                for m in half:
                    V, Pi0, D0, _ = M.Vhat0(m, x0)
                    vals[m] = V; x0 = (Pi0, D0)
                    keep = M.g1.copy()
                    q1s[m] = M.period0(Pi0, D0, m)['q1']
                    M.g1 = keep
            above = [m for m in grid if q1s[m] > 1]
            vals = np.array([vals[m] for m in grid])
            k = int(np.nanargmax(vals))
            diffs = np.sign(np.diff(vals))
            changes = int(np.sum(diffs[1:] != diffs[:-1]))
            lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
            M = Model(a2, xi21, rho)
            m_star = optimum(M, lo, hi)
            t = margin_terms(M, m_star)
            print(f'  xi1/xi0={rho}: grid peak at m0={grid[k]:+.2f}, slope sign changes on grid: {changes}; '
                  f'm0*={m_star:+.6f}  D0={t["D0"]:.6f}  q0S={t["q0S"]:.6f}  bound binds={t["bind"]}')
            print(f'      gamma0*W1={t["gamma0W1"]:.7f}  nu0={t["nu0"]:.7f}  first term={t["first"]:+.4e}  '
                  f'second term={t["second"]:+.4e}  dV1/dm0={t["dV1"]:+.1e}')
            if above and len(above) < len(grid) and above == [m for m in grid if m <= max(above)]:
                where = (f'q1 > 1 on the grid exactly for m0 <= {max(above):+.2f} '
                         f'(q1={q1s[max(above)]:.5f} there, q1={q1s[grid[len(above)]]:.5f} at m0={grid[len(above)]:+.2f})')
            elif above:
                where = 'q1 > 1 on the grid at m0 = ' + ', '.join(f'{m:+.2f}' for m in above)
            else:
                where = 'q1 <= 1 at every point of the grid'
            print(f'      q1 at m0*={t["q1"]:.5f}  {where}')
    # A8: at the bound, check nu0 > gamma0 W1 and dq0S/dm0 > 0 at every issue with L0 >= 0 on a grid
    print('=' * 78)
    print('A8: printed specification, xi1/xi0 = 1.12, issues with L0 >= 0 (m0 in [0, 6])')
    M = Model(1.0, 1.0, 1.12)
    ok = True
    for m in np.round(np.arange(0.0, 6.0001, 0.5), 4):
        t = margin_terms(M, m)
        dq0S = t['first'] / (t['gamma0W1'] - t['nu0'])
        cond = t['bind'] and t['nu0'] > t['gamma0W1'] and dq0S > 0
        ok = ok and cond
        print(f'  m0={m:+.2f} bound binds={t["bind"]!s:5} nu0={t["nu0"]:.5f} gamma0*W1={t["gamma0W1"]:.5f} '
              f'dq0S/dm0={dq0S:+.5f} margin={t["first"] + t["second"]:+.4e}  conditions hold: {cond}')
    print('  all conditions hold on the grid:', ok)
