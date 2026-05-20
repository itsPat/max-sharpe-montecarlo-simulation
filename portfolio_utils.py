"""Shared utilities for the perfect-portfolio iterations.

Each notebook (v2+) imports from here. New utilities are introduced
inline in the notebook that first uses them, then folded back here so
later versions can re-use them without redefinition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

def portfolio_metrics(daily_returns, weights, rf_annual=0.04, periods_per_year=252):
    """Sharpe, Sortino, max drawdown, Calmar for a static-weight portfolio.

    daily_returns: 2D array-like (T, N) of daily simple returns
    weights: 1D array-like of length N
    """
    daily_returns = np.asarray(daily_returns)
    weights = np.asarray(weights)
    port_daily = daily_returns @ weights
    return _series_metrics(port_daily, rf_annual, periods_per_year)


def series_metrics(port_daily, rf_annual=0.04, periods_per_year=252):
    """Same as portfolio_metrics but for an already-computed return series."""
    return _series_metrics(np.asarray(port_daily), rf_annual, periods_per_year)


def _series_metrics(port_daily, rf_annual, periods_per_year):
    rf_daily = rf_annual / periods_per_year
    excess = port_daily - rf_daily

    ann_return = port_daily.mean() * periods_per_year
    ann_vol = port_daily.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = (ann_return - rf_annual) / ann_vol if ann_vol > 0 else np.nan

    downside = np.minimum(excess, 0)
    downside_dev = np.sqrt(np.mean(downside ** 2)) * np.sqrt(periods_per_year)
    sortino = (ann_return - rf_annual) / downside_dev if downside_dev > 0 else np.nan

    cum = np.cumprod(1 + port_daily)
    running_max = np.maximum.accumulate(cum)
    drawdown = (cum - running_max) / running_max
    max_dd = drawdown.min()
    calmar = ann_return / abs(max_dd) if max_dd < 0 else np.nan

    return {
        'ann_return':   ann_return,
        'ann_vol':      ann_vol,
        'sharpe':       sharpe,
        'sortino':      sortino,
        'max_drawdown': max_dd,
        'calmar':       calmar,
    }


# ---------------------------------------------------------------------------
# Fitters — each returns a weight vector aligned with returns.columns
# ---------------------------------------------------------------------------

def fit_max_sharpe(returns_window, rf_annual=0.04, periods_per_year=252):
    """Long-only max-Sharpe via SLSQP. Returns a weight vector."""
    mu = returns_window.mean().values * periods_per_year
    cov = returns_window.cov().values * periods_per_year
    return _max_sharpe_from_moments(mu, cov, rf_annual)


def _max_sharpe_from_moments(mu, cov, rf):
    n = len(mu)

    def neg_sharpe(w):
        port_vol = np.sqrt(w @ cov @ w)
        if port_vol == 0:
            return 0.0
        return -(w @ mu - rf) / port_vol

    result = minimize(
        neg_sharpe,
        np.ones(n) / n,
        method='SLSQP',
        bounds=[(0.0, 1.0)] * n,
        constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1.0}],
    )
    return result.x


def fit_equal_weight(returns_window, **kwargs):
    """Trivial baseline: 1/N. Useful in walk-forward comparisons."""
    n = returns_window.shape[1]
    return np.ones(n) / n


def fit_max_sortino(returns_window, rf_annual=0.04, periods_per_year=252):
    """Long-only max-Sortino via SLSQP.

    Replaces the variance denominator in Sharpe with downside deviation —
    only periods where return < rf contribute to "risk."
    """
    rf_daily = rf_annual / periods_per_year
    R = returns_window.values
    n = R.shape[1]

    def neg_sortino(w):
        port_daily = R @ w
        excess = port_daily - rf_daily
        downside = np.minimum(excess, 0)
        downside_dev = np.sqrt(np.mean(downside ** 2)) * np.sqrt(periods_per_year)
        if downside_dev == 0:
            return 0.0
        ann_return = port_daily.mean() * periods_per_year
        return -(ann_return - rf_annual) / downside_dev

    result = minimize(
        neg_sortino,
        np.ones(n) / n,
        method='SLSQP',
        bounds=[(0.0, 1.0)] * n,
        constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1.0}],
    )
    return result.x


def fit_min_cvar(returns_window, alpha=0.05, **kwargs):
    """Long-only minimum-CVaR portfolio via Rockafellar-Uryasev LP.

    CVaR_alpha = expected loss given that loss exceeds VaR_alpha.
    Equivalently: average of the worst alpha-fraction of period losses.

    The Rockafellar-Uryasev trick turns the (non-smooth) sort-based
    definition into a linear program by introducing the VaR as a
    decision variable. Solved with cvxpy.
    """
    import cvxpy as cp

    R = returns_window.values
    T, n = R.shape

    w = cp.Variable(n, nonneg=True)
    var = cp.Variable()
    # Daily losses (positive = loss): -returns
    losses = -R @ w
    excess_loss = cp.pos(losses - var)
    cvar = var + cp.sum(excess_loss) / (alpha * T)

    problem = cp.Problem(cp.Minimize(cvar), [cp.sum(w) == 1])
    problem.solve(solver=cp.CLARABEL)

    if w.value is None:
        # Fall back to equal-weight if solver failed
        return np.ones(n) / n
    weights = np.maximum(w.value, 0)
    weights /= weights.sum()
    return weights


# ---------------------------------------------------------------------------
# Walk-forward harness
# ---------------------------------------------------------------------------

def walk_forward(returns, fit_fn, train_window_days=504, rebalance_freq='QS', **fit_kwargs):
    """Refit weights on a trailing window, hold to next rebalance date.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily simple returns, columns = tickers.
    fit_fn : callable(returns_window, **fit_kwargs) -> weight vector
    train_window_days : int
        Number of trailing trading days used for each fit.
    rebalance_freq : str
        Pandas frequency string for rebalance dates ('QS'=quarter start,
        'MS'=month start, 'AS'=year start).

    Returns
    -------
    oos_returns : pd.Series of realized daily returns of the walk-forward
                  portfolio (only over the period after the first fit).
    weights_history : list of (date, ticker -> weight) dicts.
    """
    if len(returns) <= train_window_days:
        raise ValueError(
            f"Need more than {train_window_days} days of data; got {len(returns)}."
        )

    first_fit_date = returns.index[train_window_days]
    rebalance_dates = pd.date_range(
        start=first_fit_date, end=returns.index[-1], freq=rebalance_freq
    )

    oos = pd.Series(np.nan, index=returns.index, dtype=float)
    weights_history = []

    for i, date in enumerate(rebalance_dates):
        train = returns[returns.index < date].tail(train_window_days)
        if len(train) < train_window_days:
            continue
        w = fit_fn(train, **fit_kwargs)
        weights_history.append({
            'date': date,
            **dict(zip(returns.columns, w)),
        })

        next_date = (rebalance_dates[i + 1]
                     if i + 1 < len(rebalance_dates)
                     else returns.index[-1] + pd.Timedelta(days=1))
        hold = returns[(returns.index >= date) & (returns.index < next_date)]
        if len(hold):
            oos.loc[hold.index] = hold.values @ w

    return oos.dropna(), pd.DataFrame(weights_history).set_index('date')
