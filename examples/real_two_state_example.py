"""Real debt with a shock of two values (Section 4.4 and Appendix B.6, last part).

The analytical economy of Debortoli, Nunes and Yared (2017): three periods, real debt held by households, no
default, labor n and tax rate tau fixed, after-tax income y = n(1 - tau), consumption c_t, public spending
n - c_t, payoff (1 - psi) log c_t + psi omega_t (n - c_t), beta = 1 and psi -> 1. The government's payoff is
then -omega_t c_t, and bond prices keep the households' marginal rates of substitution:

    q_1 = c_1/c_2,   q_0^S = c_0 E_0[1/c_1],   q_0^L = c_0 E_0[1/c_2].

Budgets: c_0 = y - q_0^S S_0 - q_0^L L_0,  c_1 = y + S_0 - q_1 (D_1 - L_0),  c_2 = y + D_1.
Shock: omega_1 = 1 + sigma, omega_2 = 1 + rho sigma (high state), omega_1 = 1 - sigma, omega_2 = 1 - rho sigma
(low state), probability one half each; rho measures persistence, as in the nominal example.
omega_0 > 1 + sigma is known. Write b_1 = y + S_0, b_2 = y + L_0, K = sqrt(omega_1 b_1) + sqrt(omega_2 b_2).

Claims checked (paper's statements in Appendix B.6):
  (R1) period-1 solution c_1 = (K/2) sqrt(b_1/omega_1), c_2 = (K/2) sqrt(b_2/omega_2),
       q_1 = sqrt(b_1 omega_2/(b_2 omega_1)), V_1 = -K^2/2, gamma_1 = omega_1 c_1/b_1,
       against a direct maximization over D_1 that uses no first-order condition;
  (R2) the margin along d = e_L - qbar_1 e_S equals benefit + dilution + H_0, with
       benefit + dilution = gamma_0 y (S_0 - L_0)/b_2 * D q_0^S, gamma_0 = omega_0 c_0/y, and
       H_0 = -E_0[gamma_1 (q_1 - qbar_1)] = (q_0^S/(2 c_0)) what (1 - what) (V_1L - V_1H)(q_1L - q_1H),
       what = weight of the high state, proportional to 1/c_1 (V_1 = -K^2/2);
  (R3) on a grid, D q_0^S > 0 and H_0 > 0, so the margin is positive whenever S_0 >= L_0;
  (R4) without the shock the optimum is S_0 = L_0 = B = y (sqrt(omega_0) - 1)/3, c_1 = c_2 = z = y + B;
  (R4b) at (B, B): c_0 = z/sqrt(omega_0), D q_0^S = c_0/(2 z^2), incentive (S_0 - L_0)/(2z),
       H_0 = (1 - rho^2) sigma^2/4 + o(sigma^2);
  (R5) with the shock L_0* > S_0* and L_0* - S_0* = z (1 - rho^2) sigma^2/2 + o(sigma^2);
  (R6) at rho = 1 the hedging term is zero at every issue; with the present value (1 + rho) sigma held
       fixed the tilt is multiplied by (1 - rho)/(1 + rho);
  (R7) the numbers quoted in the text (m_0* at sigma = 0.1 and 0.2).

This script also checks the note "Real Debt with Fiscal Uncertainty: A Three-Period Example"
(17 November 2026), whose alpha is (1 + rho)/2.
"""
import mpmath as mp

mp.mp.dps = 30
ok_count = 0
fail_count = 0


def check(name, cond, detail=""):
    global ok_count, fail_count
    if cond:
        ok_count += 1
        print(f"  ok    {name} {detail}")
    else:
        fail_count += 1
        print(f"  FAIL  {name} {detail}")


def states(sigma, rho):
    return [(1 + sigma, 1 + rho * sigma), (1 - sigma, 1 - rho * sigma)]


def period1_closed(S0, L0, w1, w2, y):
    b1, b2 = y + S0, y + L0
    K = mp.sqrt(w1 * b1) + mp.sqrt(w2 * b2)
    c1 = K / 2 * mp.sqrt(b1 / w1)
    c2 = K / 2 * mp.sqrt(b2 / w2)
    return dict(c1=c1, c2=c2, q1=c1 / c2, V1=-K**2 / 2, K=K, gamma1=w1 * c1 / b1)


def period1_direct(S0, L0, w1, w2, y):
    """Maximize -w1 c1 - w2 c2 over D1, with c2 = y + D1 and c1 from c1 = b1 - (c1/c2)(D1 - L0)."""
    b1 = y + S0

    def c_of(D1):
        c2 = y + D1
        c1 = b1 * c2 / (c2 + D1 - L0)
        return c1, c2

    def obj(D1):
        c1, c2 = c_of(D1)
        return -w1 * c1 - w2 * c2

    D1 = mp.findroot(lambda D: mp.diff(obj, D), L0)
    c1, c2 = c_of(D1)
    return dict(c1=c1, c2=c2, q1=c1 / c2, V1=obj(D1), D1=D1)


def prices(S0, L0, sigma, rho, y, c0=None):
    r = [period1_closed(S0, L0, w1, w2, y) for (w1, w2) in states(sigma, rho)]
    E1 = sum(1 / s["c1"] for s in r) / 2
    E2 = sum(1 / s["c2"] for s in r) / 2
    if c0 is None:
        c0 = y / (1 + S0 * E1 + L0 * E2)
    return c0 * E1, c0 * E2, c0, r


def V0(S0, L0, sigma, rho, y, w0):
    _, _, c0, r = prices(S0, L0, sigma, rho, y)
    return -w0 * c0 + sum(s["V1"] for s in r) / 2


def margin_terms(S0, L0, sigma, rho, y, w0):
    qS, qL, c0, r = prices(S0, L0, sigma, rho, y)
    qbar = qL / qS

    def D(F):  # derivative along d = e_L - qbar e_S
        return -qbar * mp.diff(lambda u: F(u, L0), S0) + mp.diff(lambda u: F(S0, u), L0)

    DqS = D(lambda s, l: prices(s, l, sigma, rho, y, c0)[0])
    DqL = D(lambda s, l: prices(s, l, sigma, rho, y, c0)[1])
    Dqbar = D(lambda s, l: prices(s, l, sigma, rho, y, c0)[1] / prices(s, l, sigma, rho, y, c0)[0])
    gamma0 = w0 * c0 / y
    benefit = gamma0 * (S0 + qbar * L0) * DqS
    dilution = gamma0 * qS * L0 * Dqbar
    incentive_closed = gamma0 * y * (S0 - L0) / (y + L0) * DqS
    H0 = -sum(s["gamma1"] * (s["q1"] - qbar) for s in r) / 2
    wH = (1 / r[0]["c1"]) / (1 / r[0]["c1"] + 1 / r[1]["c1"])
    H0_closed = qS / (4 * c0) * wH * (1 - wH) * (r[0]["K"] ** 2 - r[1]["K"] ** 2) * (r[1]["q1"] - r[0]["q1"])
    total = D(lambda s, l: V0(s, l, sigma, rho, y, w0))
    return dict(DqS=DqS, DqL=DqL, benefit=benefit, dilution=dilution, incentive_closed=incentive_closed,
                H0=H0, H0_closed=H0_closed, total=total, qbar=qbar)


def optimum(sigma, rho, y, w0):
    B = y * (mp.sqrt(w0) - 1) / 3
    g = lambda s, l: [mp.diff(lambda u: V0(u, l, sigma, rho, y, w0), s),
                      mp.diff(lambda u: V0(s, u, sigma, rho, y, w0), l)]
    sol = mp.findroot(g, (B, B))
    return sol[0], sol[1]


y = mp.mpf(1)

print("(R1) period-1 closed form against direct maximization over D_1")
for (S0, L0, w1, w2) in [(0.2, 0.1, 1.3, 1.1), (0.1, 0.3, 0.8, 0.9), (-0.1, 0.2, 1.1, 1.05), (0.15, 0.15, 1.0, 1.0)]:
    S0, L0, w1, w2 = map(mp.mpf, (S0, L0, w1, w2))
    a = period1_closed(S0, L0, w1, w2, y)
    b = period1_direct(S0, L0, w1, w2, y)
    err = max(abs(a[k] - b[k]) for k in ("c1", "c2", "q1", "V1"))
    gam = -mp.diff(lambda u: period1_closed(u, L0, w1, w2, y)["V1"], S0)
    gamL = -mp.diff(lambda u: period1_closed(S0, u, w1, w2, y)["V1"], L0)
    check(f"S0={float(S0)}, L0={float(L0)}, omega=({float(w1)},{float(w2)})", err < 1e-20, f"max error {mp.nstr(err, 3)}")
    check("   gamma_1 = omega_1 c_1/b_1 = -dV1/dS0 and -dV1/dL0 = gamma_1 q_1",
          abs(gam - a["gamma1"]) < 1e-20 and abs(gamL - a["gamma1"] * a["q1"]) < 1e-20)

print("(R2) margin = benefit + dilution + hedging term, at issues away from the optimum")
for (S0, L0, sigma, rho, w0) in [(0.2, 0.1, 0.3, 0.4, 2), (0.05, 0.25, 0.2, 0.0, 2), (0.3, 0.3, 0.4, 0.8, 3),
                                 (0.1, 0.15, 0.1, 0.5, 1.5)]:
    S0, L0, sigma, rho, w0 = map(mp.mpf, (S0, L0, sigma, rho, w0))
    m = margin_terms(S0, L0, sigma, rho, y, w0)
    e1 = abs(m["total"] - (m["benefit"] + m["dilution"] + m["H0"]))
    e2 = abs(m["benefit"] + m["dilution"] - m["incentive_closed"])
    e3 = abs(m["H0"] - m["H0_closed"])
    check(f"S0={float(S0)}, L0={float(L0)}, sigma={float(sigma)}, rho={float(rho)}",
          max(e1, e2, e3) < 1e-18, f"errors {mp.nstr(e1, 2)}, {mp.nstr(e2, 2)}, {mp.nstr(e3, 2)}")

print("(R3) signs on a grid: D q_0^S > 0, H_0 > 0, margin > 0 when S_0 >= L_0")
bad = 0
n = 0
for w0 in [1.5, 2, 4]:
    for sigma in [0.05, 0.2, 0.4]:
        for rho in [0, 0.5, 0.9]:
            for S0 in [-0.2, 0, 0.2, 0.5]:
                for L0 in [-0.2, 0, 0.2, 0.5]:
                    m = margin_terms(*map(mp.mpf, (S0, L0, sigma, rho)), y, mp.mpf(w0))
                    n += 1
                    if not (m["DqS"] > 0 and m["H0"] > 0 and (S0 < L0 or m["total"] > 0)):
                        bad += 1
check(f"{n} grid points", bad == 0, f"({bad} violations)")

print("(R4) no shock: S_0 = L_0 = B, c_1 = c_2 = z = y + B")
for w0 in [1.5, 2, 4]:
    w0 = mp.mpf(w0)
    S0, L0 = optimum(mp.mpf(0), mp.mpf(0), y, w0)
    B = y * (mp.sqrt(w0) - 1) / 3
    r = period1_closed(S0, L0, 1, 1, y)
    check(f"omega_0={float(w0)}", abs(S0 - B) < 1e-20 and abs(L0 - B) < 1e-20 and abs(r["c1"] - y - B) < 1e-20,
          f"B={mp.nstr(B, 6)}")

print("(R4b) at the flat issue (B, B): c_0 = z/sqrt(omega_0), D q_0^S = c_0/(2 z^2), incentive = (S_0 - L_0)/(2z),")
print("      H_0/sigma^2 -> (1 - rho^2)/4, and gamma_1 higher, q_1 lower in the high state")
w0 = mp.mpf(2)
B = y * (mp.sqrt(w0) - 1) / 3
z = y + B
m = margin_terms(B, B, mp.mpf(0), mp.mpf(0), y, w0)
_, _, c0, _ = prices(B, B, mp.mpf(0), mp.mpf(0), y)
check("c_0 and D q_0^S at sigma = 0", abs(c0 - z / mp.sqrt(w0)) < 1e-20 and abs(m["DqS"] - c0 / (2 * z**2)) < 1e-18)
gam0 = w0 * c0 / y
check("coefficient of S_0 - L_0 is 1/(2z)", abs(gam0 * y / (y + B) * m["DqS"] - 1 / (2 * z)) < 1e-18)
for rho in [0, 0.5, 0.9]:
    sig = mp.mpf("0.001")
    m = margin_terms(B, B, sig, mp.mpf(rho), y, w0)
    _, _, _, r = prices(B, B, sig, mp.mpf(rho), y)
    check(f"rho={rho}: H_0/sigma^2 = {mp.nstr(m['H0'] / sig**2, 8)} vs {(1 - rho**2) / 4}",
          abs(m["H0"] / sig**2 - (1 - mp.mpf(rho)**2) / 4) < 1e-5)
    check(f"rho={rho}: gamma_1 higher and q_1 lower in the high state",
          r[0]["gamma1"] > r[1]["gamma1"] and r[0]["q1"] < r[1]["q1"])

print("(R5) with the shock: L_0* > S_0* and L_0* - S_0* = z (1 - rho^2) sigma^2 / 2 + o(sigma^2)")
for rho in [0, 0.4, 0.8, 0.98]:
    ratios = []
    for sigma in [0.2, 0.1, 0.05, 0.025]:
        S0, L0 = optimum(mp.mpf(sigma), mp.mpf(rho), y, w0)
        pred = z * (1 - mp.mpf(rho) ** 2) * mp.mpf(sigma) ** 2 / 2
        ratios.append((L0 - S0) / pred)
        check(f"rho={rho}, sigma={sigma}: L0 > S0", L0 > S0,
              f"L0-S0={mp.nstr(L0 - S0, 4)}, formula {mp.nstr(pred, 4)}, ratio {mp.nstr((L0 - S0) / pred, 5)}")
    check(f"rho={rho}: ratio -> 1 as sigma -> 0", abs(ratios[-1] - 1) < 0.01 and
          abs(ratios[-1] - 1) < abs(ratios[0] - 1))

print("(R6) rho = 1: hedging term zero at every issue; fixed present value factor (1 - rho)/(1 + rho)")
for (S0, L0, sigma) in [(0.2, 0.1, 0.3), (0.05, 0.25, 0.2)]:
    m = margin_terms(*map(mp.mpf, (S0, L0, sigma, 1)), y, w0)
    check(f"S0={S0}, L0={L0}, sigma={sigma}", abs(m["H0"]) < 1e-25, f"H0={mp.nstr(m['H0'], 3)}")
sig0 = mp.mpf("0.05")
S0, L0 = optimum(sig0, mp.mpf(0), y, w0)
base = L0 - S0
for rho in [0.25, 0.5, 0.75]:
    rho = mp.mpf(rho)
    S0, L0 = optimum(sig0 / (1 + rho), rho, y, w0)
    check(f"rho={float(rho)}: tilt ratio vs (1-rho)/(1+rho)", abs((L0 - S0) / base / ((1 - rho) / (1 + rho)) - 1) < 0.01,
          f"{mp.nstr((L0 - S0) / base, 5)} vs {mp.nstr((1 - rho) / (1 + rho), 5)}")

print("(R7) numbers in the text: omega_0 = 2, y = 1, rho = 0")
for sigma, quoted in [(0, "0.50"), (0.1, "0.51"), (0.2, "0.54")]:
    S0, L0 = optimum(mp.mpf(sigma), mp.mpf(0), y, w0)
    m0 = L0 / (S0 + L0)
    check(f"sigma={sigma}: m0* = {mp.nstr(m0, 5)}", f"{float(m0):.2f}" == quoted, f"(quoted {quoted})")

print(f"\n{ok_count} passed, {fail_count} failed")
