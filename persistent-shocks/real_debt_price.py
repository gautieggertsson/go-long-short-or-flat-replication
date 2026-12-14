# Section 4.4, the sentences on Debortoli, Nunes and Yared (2017, Section III, three-period example).
# Their example: real debt held by households with utility log c, taxes tau and labor n fixed, c_t + g_t = n,
# discount factor one, and a government without commitment that values spending theta_t g_t (the limit psi -> 1).
# The shock: theta_1 = 1 + delta or 1 - delta, and theta_2 = 1 + rho delta or 1 - rho delta, where rho = 2 alpha - 1
# in their notation. Write A = n (1 - tau), S0 for the short-term and L0 for the long-term debt issued in period 0.
# In period 1 the price of the bond due in period 2 is q_1 = c_1/c_2, and the households' budgets give
#     2 c_1 - c_1 (A + L0)/c_2 = A + S0.
# The period-1 government minimizes theta_1 c_1 + theta_2 c_2 subject to this constraint.
# The script checks their formula for the price, that the price differs less across the two states the more
# persistent the shock, and that it does not differ in the limit rho = 1.
import sympy as sp

A, S0, L0, t1, t2, c2 = sp.symbols('A S0 L0 theta1 theta2 c2', positive=True)
d, r = sp.symbols('delta rho', positive=True)
CHECKS = []


def record(label, ok):
    CHECKS.append(bool(ok))
    print(('PASS  ' if ok else 'FAIL  ') + label)


c1 = (A + S0)/(2 - (A + L0)/c2)                      # the constraint solved for c_1
loss = t1*c1 + t2*c2
q1 = sp.sqrt((A + S0)*t2/((A + L0)*t1))              # their formula for c_1/c_2
c2s = (A + S0 + q1*(A + L0))/(2*q1)                  # then c_2 from q_1 = c_1/c_2 and the constraint
record('first-order condition of the period-1 government holds at c_1/c_2 = [(A + S0)/(A + L0)]^(1/2) (theta_2/theta_1)^(1/2)',
       sp.simplify(sp.diff(loss, c2).subs(c2, c2s)) == 0 and sp.simplify(c1.subs(c2, c2s)/c2s - q1) == 0)
record('second-order condition holds there', sp.simplify(sp.diff(loss, c2, 2).subs(c2, c2s)).is_positive)
ratio = sp.sqrt((1 + r*d)*(1 - d)/((1 - r*d)*(1 + d)))   # q_1 in the high state over q_1 in the low state
record('the price is lower in the high state, and the ratio of the two prices rises toward one as rho rises',
       sp.simplify(sp.diff(ratio**2, r) - 2*d*(1 - d)/((1 + d)*(1 - r*d)**2)) == 0)
record('rho = 1: the price is the same in both states at every issue (S0, L0)', sp.simplify(ratio.subs(r, 1) - 1) == 0)
print('\n%d of %d checks passed' % (sum(CHECKS), len(CHECKS)))
print('ALL CHECKS PASSED' if all(CHECKS) else 'SOME CHECKS FAILED')
