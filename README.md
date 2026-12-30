# XVA: Monte Carlo Exposure and CVA for an Interest-Rate Swap Netting Set

Ahmed Khubaib — MS in Quantitative Risk Analysis and Management, Georgia State University (expected May 2027); BSc (Hons) Management Science, LUMS.

## Abstract
Counterparty credit risk is priced, not just measured: a derivatives book's value depends on who owes it, what collateral backs it, and whether default becomes more likely exactly when exposure is largest. This project implements the full XVA chain for a three-trade interest-rate-swap netting set — Hull-White rate simulation, closed-form trade revaluation on every simulated curve, netting, CSA collateral, expected-exposure and potential-future-exposure profiles, CVA/DVA, and wrong-way-risk CVA with a rate-dependent default intensity. Every number below comes from `reproduce.py` (40,000 paths, seed 42) and is stored in `results/results.json`.

## Contribution
- Exact Hull-White transition simulation with pathwise discounting; simulated 10-year discount factor 0.70458 vs curve value 0.70469.
- Analytic revaluation (no nested simulation): each swap is priced from Hull-White zero-coupon bond prices on each path, so exposure profiles carry no inner-loop noise.
- Netting, collateral and wrong-way risk quantified on the same book, with Monte Carlo standard errors and a convergence study — the three effects practitioners most often assert without measuring.

## Methods
One-factor Hull-White (a=0.10, sigma=1.0%, flat 3.5% initial curve; illustrative parameters, not a market calibration). Book: 10y payer $100m at 3.50%, 7y receiver $60m at 3.20%, forward-starting 2y-into-10y payer $40m at 3.80%. Quarterly exposure grid to 10y. CVA/DVA use the discrete approximation LGD x sum of discounted EE x marginal default probability (hazard 2.0% counterparty, 1.0% own, 40% recovery). Wrong-way risk: intensity lambda(t)=lambda0 exp(beta (r(t)-r0)/sigma_r), integrated pathwise so default and exposure are dependent.

## Results (verified run)
| Quantity | Value |
|---|---|
| Peak expected exposure, netted | $2,283,784 |
| Peak expected exposure, gross (no netting) | $4,067,876 |
| Netting benefit | 43.9% |
| Expected positive exposure (time-averaged) | $1,652,967 |
| Peak PFE 95% / 99% | $12,433,368 / $17,106,958 |
| CVA uncollateralized | $180,791 |
| DVA | $146,948 |
| CVA with CSA (threshold $1m, MTA $0.5m) | $39,148 (−78%) |
| CVA wrong-way (beta=+1) | $465,249 (2.6x base) |
| CVA right-way (beta=−1) | $83,613 |

Convergence: peak EE $2,303,500 (5k paths, SE $45,869) → $2,292,759 (20k, SE $23,078) → $2,288,871 (80k, SE $11,609); standard error halves as paths quadruple, as theory requires.

## Reproduction
```bash
pip install -r requirements.txt
python -m pytest tests -q   # 7 tests
python reproduce.py          # writes results/results.json
```

## Limitations
Illustrative flat curve and parameters — no calibration to swaption volatilities or CDS spreads, so levels are demonstrative while relativities (netting, collateral, wrong-way multipliers) are the findings. One-factor rates cannot produce curve-shape-driven exposure. Collateral is modeled without margin period of risk, segregation or rehypothecation; funding (FVA), capital (KVA) and initial margin are out of scope. Hazard rates are constant except in the wrong-way extension.

## References
- Hull, J. & White, A. (1990). Pricing interest-rate-derivative securities. *Review of Financial Studies* 3(4).
- Gregory, J. (2015). *xVA: Credit, Funding and Capital Valuation Adjustments*. Wiley.
- Brigo, D. & Mercurio, F. (2006). *Interest Rate Models — Theory and Practice*. Springer.
- Pykhtin, M. & Rosen, D. (2010). Pricing counterparty risk. *Journal of Credit Risk* 6(1).

## Citation
See `CITATION.cff`.

## License

Code: MIT — see `LICENSE`.
