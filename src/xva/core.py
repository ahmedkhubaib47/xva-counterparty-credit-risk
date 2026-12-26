"""XVA: Monte Carlo exposure and credit valuation adjustment for an IRS netting set.

Model: one-factor Hull-White short rate with an analytic initial curve.
Exposure is simulated on a time grid; each trade is revalued in closed form
on every simulated curve (zero-coupon bond prices under Hull-White), netted,
collateralised under a simple CSA, and discounted. CVA/DVA follow the
standard discrete approximation with constant hazard rates. Wrong-way risk is
introduced by correlating the counterparty default intensity with the rate
factor.

All parameters are illustrative and labeled as such in the README; no market
data vendor feed is used.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class HullWhite:
    a: float = 0.10          # mean reversion
    sigma: float = 0.010     # short-rate volatility
    r0: float = 0.035        # initial short rate / flat initial curve level

    def B(self, t: float, T: float) -> float:
        return (1.0 - np.exp(-self.a * (T - t))) / self.a

    def logA(self, t: float, T: float) -> float:
        # Flat initial forward curve f(0,t)=r0, so theta(t) is chosen to fit it.
        a, s, r0 = self.a, self.sigma, self.r0
        B = self.B(t, T)
        return (B * r0
                - (s**2 / (4 * a)) * B**2 * (1.0 - np.exp(-2 * a * t))
                - r0 * (T - t) + 0.0)  # P(0,T)=exp(-r0*T) when r=r0, t=0

    def bond(self, t: float, T: float, r: np.ndarray) -> np.ndarray:
        """Zero-coupon bond price P(t,T) given short rate r at t."""
        if T <= t:
            return np.ones_like(r)
        return np.exp(self.logA(t, T) - self.B(t, T) * r)


@dataclass(frozen=True)
class Swap:
    notional: float
    fixed_rate: float
    start: float
    end: float
    payer: bool = True       # pay fixed / receive floating
    freq: float = 0.5

    def payment_dates(self) -> np.ndarray:
        n = int(round((self.end - self.start) / self.freq))
        return self.start + self.freq * np.arange(1, n + 1)

    def value(self, hw: HullWhite, t: float, r: np.ndarray) -> np.ndarray:
        dates = self.payment_dates()
        dates = dates[dates > t + 1e-12]
        if len(dates) == 0:
            return np.zeros_like(r)
        prev = np.concatenate([[max(t, self.start)], dates[:-1]])
        # Remaining fixed leg and floating leg (par at next reset approx:
        # floating leg = 1 - P(t, T_last) for a swap already started, using
        # the standard telescoping identity on payment dates).
        fixed = sum(self.freq * hw.bond(t, d, r) for d in dates)
        float_leg = 1.0 - hw.bond(t, dates[-1], r)
        v = self.notional * (float_leg - self.fixed_rate * fixed)
        return v if self.payer else -v


@dataclass(frozen=True)
class CSA:
    threshold: float = 0.0        # uncollateralized threshold (currency)
    mta: float = 0.0              # minimum transfer amount
    haircut: float = 0.0

    def collateral(self, mtm: np.ndarray) -> np.ndarray:
        excess = np.maximum(mtm - self.threshold, 0.0)
        excess = np.where(excess >= self.mta, excess, 0.0)
        return excess * (1.0 - self.haircut)


def simulate(hw: HullWhite, grid: np.ndarray, n_paths: int, seed: int = 42):
    """Exact Hull-White transition + pathwise discount factors."""
    rng = np.random.default_rng(seed)
    r = np.full(n_paths, hw.r0)
    rates = [r.copy()]
    dfs = [np.ones(n_paths)]
    log_df = np.zeros(n_paths)
    for t0, t1 in zip(grid[:-1], grid[1:]):
        dt = t1 - t0
        # theta for flat curve: E[r] stays at r0 in the risk-neutral measure
        # up to the convexity term; use exact OU transition around alpha(t).
        alpha = lambda t: hw.r0 + (hw.sigma**2 / (2 * hw.a**2)) * (1 - np.exp(-hw.a * t))**2
        m = alpha(t1) + (r - alpha(t0)) * np.exp(-hw.a * dt)
        var = hw.sigma**2 / (2 * hw.a) * (1 - np.exp(-2 * hw.a * dt))
        r_new = m + np.sqrt(var) * rng.standard_normal(n_paths)
        # trapezoid integral of r for discounting
        log_df = log_df - 0.5 * (r + r_new) * dt
        r = r_new
        rates.append(r.copy())
        dfs.append(np.exp(log_df))
    return np.array(rates), np.array(dfs)


def exposure_profile(hw, trades, csa, grid, n_paths=20000, seed=42):
    rates, dfs = simulate(hw, grid, n_paths, seed)
    mtm = np.zeros((len(grid), n_paths))
    for i, t in enumerate(grid):
        for tr in trades:
            mtm[i] += tr.value(hw, t, rates[i])
    coll = csa.collateral(mtm)
    exposure = np.maximum(mtm - coll, 0.0)
    neg_exposure = np.maximum(-mtm - csa.collateral(-mtm), 0.0)
    disc_exp = exposure * dfs
    disc_neg = neg_exposure * dfs
    ee = disc_exp.mean(axis=1)
    ene = disc_neg.mean(axis=1)
    ee_se = disc_exp.std(axis=1, ddof=1) / np.sqrt(n_paths)
    pfe95 = np.quantile(exposure, 0.95, axis=1)
    pfe99 = np.quantile(exposure, 0.99, axis=1)
    return dict(grid=grid, mtm=mtm, rates=rates, dfs=dfs, ee=ee, ene=ene,
                ee_se=ee_se, pfe95=pfe95, pfe99=pfe99,
                epe=float(np.trapezoid(ee, grid) / grid[-1]))


def cva_dva(profile, hazard_cp: float, hazard_own: float, recovery: float = 0.4):
    """Discrete CVA/DVA: LGD * sum EE(t) * PD(t-1,t), EE already discounted."""
    grid, ee, ene = profile["grid"], profile["ee"], profile["ene"]
    dt = np.diff(grid)
    pd_cp = np.exp(-hazard_cp * grid[:-1]) - np.exp(-hazard_cp * grid[1:])
    pd_own = np.exp(-hazard_own * grid[:-1]) - np.exp(-hazard_own * grid[1:])
    lgd = 1.0 - recovery
    cva = lgd * float(np.sum(0.5 * (ee[:-1] + ee[1:]) * pd_cp))
    dva = lgd * float(np.sum(0.5 * (ene[:-1] + ene[1:]) * pd_own))
    return cva, dva


def cva_wrong_way(hw, trades, csa, grid, hazard0, beta, n_paths=20000, seed=42):
    """Wrong-way CVA: hazard lambda(t)=lambda0*exp(beta*(r(t)-r0)/sigma_r).

    Pathwise default-probability increments use each path's own intensity,
    so exposure and default are dependent. beta>0 with a payer-swap book
    (value rising in rates) is wrong-way; beta<0 is right-way.
    """
    rates, dfs = simulate(hw, grid, n_paths, seed)
    mtm = np.zeros((len(grid), n_paths))
    for i, t in enumerate(grid):
        for tr in trades:
            mtm[i] += tr.value(hw, t, rates[i])
    exposure = np.maximum(mtm - csa.collateral(mtm), 0.0) * dfs
    sigma_r = hw.sigma / np.sqrt(2 * hw.a)
    lam = hazard0 * np.exp(beta * (rates - hw.r0) / sigma_r)
    dt = np.diff(grid)[:, None]
    surv = np.exp(-np.cumsum(np.vstack([np.zeros((1, n_paths)),
                                         0.5 * (lam[:-1] + lam[1:]) * dt]), axis=0))
    pd_inc = surv[:-1] - surv[1:]
    ee_mid = 0.5 * (exposure[:-1] + exposure[1:])
    return float(0.6 * np.sum((ee_mid * pd_inc).mean(axis=1)))
