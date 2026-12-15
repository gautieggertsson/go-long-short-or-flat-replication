# Go Long, Short, or Flat: replication code

Code for the numerical checks in

> Saroj Bhattarai, Gauti B. Eggertsson and Bulat Gafarov, "Go Long, Short, or Flat: Optimal Government Debt Maturity without Commitment."

The paper's results are analytical. These scripts check the formulas numerically and compute the numbers in the appendices and tables. Each script prints what it checks, and the matching `*_out.txt` file holds the output we obtained.

## Requirements

Python 3.10 or later with `numpy`, `scipy`, `sympy` and `mpmath`:

```
pip install numpy scipy sympy mpmath
```

Run each script from any folder, for example `python3 examples/check_examples.py`. Most finish in seconds. A few take several minutes, as noted at the top of the script.

## Where each check appears in the paper

Comments inside some scripts use the section and equation numbers of earlier drafts. The table below gives the current location.

| Script | What it checks | Paper |
|---|---|---|
| `examples/real_unequal_surpluses.py` | Real debt with unequal commitment surpluses | Appendix A.5 |
| `examples/check_benefit.py` | The benefit of nominal debt (Lemma 3), symbolically and numerically | Appendix A.5 |
| `examples/check_benefit_dates.py` | Lemma 3 at every date, in a four-period model | Appendix A.6 |
| `selective-default/selective_default.py` | Solver for the selective-default example | Appendix A.9 |
| `selective-default/selective_default_check.py` | Proposition 2 and the margin in that example, and its optimal issue | Appendix A.9 |
| `selective-default/selective_default_global.py` | Global search over the period-1 problems | Appendix A.9 |
| `selective-default/selective_default_period0_search.py` | Search for a better period-0 issue than the reported optimum, from many starting points and with two global searches | Appendix A.9 |
| `selective-default/shadow_value_check.py` | Shadow value of revenue after a default | Appendix A.9 |
| `examples/nominal_global_check.py` | Global optimum of the nominal example | Appendix B.2, Table 4 |
| `examples/nominal_welfare.py` | Welfare column of Table 4, by two routes | Table 4, Appendix B.7 |
| `rigid-prices/no_bound_check.py` | Rigid prices without the zero bound | Appendix B.4 |
| `rigid-prices/rigid_prices_check.py` | Solver for the rigid-price example | Appendix B.6 |
| `rigid-prices/zlb_one_shock.py` | The zero-bound example with one demand shock | Appendix B.6 |
| `examples/check_examples.py` | Closed forms of the default, nominal and real examples | Appendix B.7 |
| `examples/two_state_example.py` | Default and nominal examples with a shock of two values | Appendix B.9, Table 5 |
| `persistent-shocks/*.py` | The same with a shock that lasts | Appendix B.9 |
| `examples/real_two_state_example.py` | Real debt with a shock of two values | Appendix B.9 |

## License

The code is released under the MIT License. See `LICENSE`.
