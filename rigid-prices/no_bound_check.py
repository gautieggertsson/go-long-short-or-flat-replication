"""Rigid prices without a lower bound: check of the closed form (Proposition in Section 4.4,
proof in Appendix A.12) against the exact three-period model.

Model (Appendix A.11): beta, kappa_Y (Phillips-curve slope), lam_Y, lam_T, D_-1 = 1.
Payoff u_t = -1/2[a (Pi_t-1)^2 + lam_T T_t^2], a = 1 + lam_Y/kappa^2, t = 0,1; period 2 a = 1.
Prices q0S = beta Y0/(Y1 Pi1) * x10, q1 = beta Y1/Pi2 * x21, x10 = xi1/xi0, x21 = xi2/xi1.
No bound on the nominal interest rate. eta = lam_T/a.

Claims checked, at leading order in eta:
 (1) dPi1/dm0 = -eta beta kappa0 T1/kappa
 (2) dD1/dm0  = eta kappa0 T1/(1+beta) [2 a T1 + beta W1/kappa - beta((1-beta)T1 + beta L0)/kappa^2]
 (3) dVhat0/dm0 = gamma0 beta^2 eta T1 kappa0/kappa^2 [(1+kappa)W1 - beta L0]   (with q1(0) for beta when x21 != 1)
 (4) m0* = (1+kappa)/(1+(1-q1(0)) kappa),  q1(0) = beta x21
Each is solved exactly here (first-order conditions of each government, no approximation)."""
import numpy as np
from scipy.optimize import fsolve, brentq
import warnings; warnings.filterwarnings('ignore')

beta, kappa, lam_y, Dm1 = 0.95, 0.33, 0.01, 1.0
a = 1 + lam_y / kappa**2


class Model:
    def __init__(s, lam_T, x10=1.0, x21=1.0):
        s.lT, s.x10, s.x21 = lam_T, x10, x21
        s.g = np.array([1.0, 0.5])

    def Pi2(s, D1):
        P = 1.0 + s.lT * D1**2
        for _ in range(80):
            P -= (P**4 - P**3 - s.lT * D1**2) / (4 * P**3 - 3 * P**2)
        return P

    def p1(s, x, S0, L0):
        Pi1, D1 = x
        P2 = s.Pi2(D1); Y1 = 1 + (Pi1 - 1) / kappa
        q1 = beta * Y1 / P2 * s.x21
        T1 = (S0 + q1 * L0) / Pi1 - q1 * D1
        return P2, Y1, q1, T1

    def foc1(s, x, S0, L0):
        Pi1, D1 = x
        P2, Y1, q1, T1 = s.p1(x, S0, L0)
        dP2 = 2 * s.lT * D1 / (4 * P2**3 - 3 * P2**2)
        dq_dPi = q1 / (kappa * Y1)
        dq_dD = -q1 / P2 * dP2
        dT_dPi = -(S0 + q1 * L0) / Pi1**2 + (L0 / Pi1 - D1) * dq_dPi
        dT_dD = -q1 + (L0 / Pi1 - D1) * dq_dD
        # period-2 value derivative in D1: -lam_T T2 / Pi2 (envelope)
        return [-a * (Pi1 - 1) - s.lT * T1 * dT_dPi,
                -s.lT * T1 * dT_dD - beta * s.lT * (D1 / P2) / P2]

    def period1(s, S0, L0):
        x = s.g
        for _ in range(4):
            x = fsolve(s.foc1, x, args=(S0, L0), xtol=1e-15)
        s.g = x
        P2, Y1, q1, T1 = s.p1(x, S0, L0)
        T2 = x[1] / P2
        V1 = -a * (x[0] - 1)**2 / 2 - s.lT * T1**2 / 2 + beta * (-(P2 - 1)**2 / 2 - s.lT * T2**2 / 2)
        return dict(Pi1=x[0], D1=x[1], q1=q1, T1=T1, Y1=Y1, V1=V1)

    def V0(s, Pi0, D0, m0):
        S0, L0 = (1 - m0) * D0, m0 * D0
        r = s.period1(S0, L0)
        Y0 = 1 + (Pi0 - 1) / kappa
        q0S = beta * Y0 / (r['Y1'] * r['Pi1']) * s.x10
        W1 = S0 + r['q1'] * L0
        T0 = Dm1 / Pi0 - q0S * W1
        return -a * (Pi0 - 1)**2 / 2 - s.lT * T0**2 / 2 + beta * r['V1'], dict(r, q0S=q0S, W1=W1, T0=T0, S0=S0, L0=L0)

    def Vhat(s, m0, x0=(1.0, 0.7)):
        h = 1e-6
        def foc(x):
            return [(s.V0(x[0] + h, x[1], m0)[0] - s.V0(x[0] - h, x[1], m0)[0]) / (2 * h),
                    (s.V0(x[0], x[1] + h, m0)[0] - s.V0(x[0], x[1] - h, m0)[0]) / (2 * h)]
        x = fsolve(foc, x0, xtol=1e-14)
        V, r = s.V0(x[0], x[1], m0)
        return V, x, r

    def margin_fd(s, m0, dm=1e-4):
        V, x, r = s.Vhat(m0)
        return (s.Vhat(m0 + dm, x)[0] - s.Vhat(m0 - dm, x)[0]) / (2 * dm), x, r

    def responses(s, r, t=1e-6):
        """Derivatives of Pi1, D1 along the neutral lengthening, per unit of m0."""
        q1, S0, L0, D0, W1 = r['q1'], r['S0'], r['L0'], r['S0'] + r['L0'], r['W1']
        up = s.period1(S0 - q1 * t, L0 + t); dn = s.period1(S0 + q1 * t, L0 - t)
        dm_dt = W1 / D0**2
        return {k: (up[k] - dn[k]) / (2 * t) / dm_dt for k in ('Pi1', 'D1', 'q1')}, D0**2 / W1


def mstar_formula(x21=1.0):
    q = beta * x21
    return (1 + kappa) / (1 + (1 - q) * kappa)


print(f"beta={beta}, kappa={kappa}, lam_Y={lam_y}; closed form m0* = {mstar_formula():.4f}")
print("\n(1)-(3) responses and margin at m0 = 0.5, exact vs leading order")
for lT in (0.01, 0.001):
    M = Model(lT); eta = lT / a
    fd, x, r = M.margin_fd(0.5)
    d, k0 = M.responses(r)
    T1, W1, L0 = r['T1'], r['W1'], r['L0']
    dPi = -eta * beta * k0 * T1 / kappa
    dD = eta * k0 * T1 / (1 + beta) * (2 * a * T1 + beta * W1 / kappa - beta * ((1 - beta) * T1 + beta * L0) / kappa**2)
    gamma0 = lT * r['T0']
    mg = gamma0 * beta**2 * eta * T1 * k0 / kappa**2 * ((1 + kappa) * W1 - beta * L0)
    print(f"lam_T={lT}: eta={eta:.5f}")
    print(f"   dPi1/dm0 exact {d['Pi1']: .6e}  formula {dPi: .6e}  ratio {d['Pi1']/dPi:.4f}")
    print(f"   dD1/dm0  exact {d['D1']: .6e}  formula {dD: .6e}  ratio {d['D1']/dD:.4f}")
    print(f"   margin   exact {fd: .6e}  formula {mg: .6e}  ratio {fd/mg:.5f}")

print("\n(4) optimal maturity, exact vs closed form")
for x21 in (1.0, 0.97, 1.03):
    for lT in (0.01, 0.003, 0.002, 0.001):
        if x21 != 1.0 and lT not in (0.01, 0.002):
            continue
        M = Model(lT, x21=x21)
        m = brentq(lambda m: M.margin_fd(m)[0], 1.0, 1.6, xtol=1e-7)
        V, x, r = M.Vhat(m)
        print(f"xi2/xi1={x21:.2f} lam_T={lT:<6}: exact m0* = {m:.4f}, D0* = {x[1]:.4f}, S0* = {r['S0']: .4f}; closed form {mstar_formula(x21):.4f}")
M = Model(0.01, x10=1.12)
m = brentq(lambda m: M.margin_fd(m)[0], 1.0, 1.6, xtol=1e-7)
print(f"xi1/xi0=1.12, no bound, lam_T=0.01: exact m0* = {m:.4f}")
