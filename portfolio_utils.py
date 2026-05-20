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


# ---------------------------------------------------------------------------
# Better estimators (v4)
# ---------------------------------------------------------------------------

def ledoit_wolf_cov(returns_window, periods_per_year=252):
    """Ledoit-Wolf shrinkage of the daily sample covariance, annualized.

    Pulls noisy off-diagonals of the sample covariance toward a scaled
    identity matrix, with the shrinkage intensity chosen analytically to
    minimize expected mean-squared error. Stabilizes the covariance
    estimate dramatically when T is not >> N.
    """
    from sklearn.covariance import LedoitWolf
    lw = LedoitWolf().fit(returns_window.values)
    return lw.covariance_ * periods_per_year


def black_litterman_mu(returns_window, market_caps,
                        views_P=None, views_Q=None, view_omega=None,
                        tau=0.05, delta=2.5,
                        cov=None, periods_per_year=252):
    """Black-Litterman posterior expected returns (annualized).

    Combines a market-cap-implied equilibrium prior with optional
    investor views via the standard Black-Litterman Bayesian update.

    Parameters
    ----------
    market_caps : array of length N
        Relative market caps of each asset. Will be normalized to sum to 1.
    views_P : K x N matrix or None
        Each row is a portfolio of assets that the view applies to.
    views_Q : length-K vector or None
        Expected annual return under each view.
    view_omega : K x K matrix or None
        View covariance (uncertainty). If None, uses a default
        proportional to P (tau Σ) Pᵀ — He & Litterman's choice.
    tau : float
        Prior precision scalar. Smaller = stronger trust in the
        equilibrium prior (Idzorek's default ~0.025-0.05).
    delta : float
        Market risk-aversion coefficient (~2.5 is the He-Litterman
        canonical value, derived from the equity premium).
    """
    cov = cov if cov is not None else returns_window.cov().values * periods_per_year
    w_mkt = np.asarray(market_caps, dtype=float)
    w_mkt = w_mkt / w_mkt.sum()

    # Reverse-optimization: which returns would make market weights optimal?
    pi = delta * cov @ w_mkt

    if views_P is None or views_Q is None:
        return pi

    P = np.asarray(views_P, dtype=float)
    Q = np.asarray(views_Q, dtype=float)
    if view_omega is None:
        view_omega = np.diag(np.diag(P @ (tau * cov) @ P.T))
    omega = np.asarray(view_omega, dtype=float)

    tau_sigma_inv = np.linalg.inv(tau * cov)
    omega_inv = np.linalg.inv(omega)
    M = tau_sigma_inv + P.T @ omega_inv @ P
    rhs = tau_sigma_inv @ pi + P.T @ omega_inv @ Q
    return np.linalg.solve(M, rhs)


def fit_max_sharpe_lw(returns_window, rf_annual=0.04, periods_per_year=252):
    """max-Sharpe with Ledoit-Wolf shrunken covariance, sample mean."""
    mu = returns_window.mean().values * periods_per_year
    cov = ledoit_wolf_cov(returns_window, periods_per_year)
    return _max_sharpe_from_moments(mu, cov, rf_annual)


def fit_max_sharpe_bl(returns_window, market_caps,
                      views_P=None, views_Q=None, view_omega=None,
                      tau=0.05, delta=2.5,
                      rf_annual=0.04, periods_per_year=252,
                      use_lw_cov=True):
    """max-Sharpe with Black-Litterman mean and (default) LW covariance."""
    cov = (ledoit_wolf_cov(returns_window, periods_per_year)
           if use_lw_cov
           else returns_window.cov().values * periods_per_year)
    mu = black_litterman_mu(
        returns_window, market_caps,
        views_P=views_P, views_Q=views_Q, view_omega=view_omega,
        tau=tau, delta=delta, cov=cov, periods_per_year=periods_per_year,
    )
    return _max_sharpe_from_moments(mu, cov, rf_annual)


# ---------------------------------------------------------------------------
# Alternative philosophies — don't use expected returns at all (v5)
# ---------------------------------------------------------------------------

def fit_risk_parity(returns_window, periods_per_year=252, **kwargs):
    """Equal-risk-contribution (ERC) portfolio via the Maillard log-barrier.

    Each asset contributes the same amount to total portfolio variance.
    Doesn't use expected returns at all.
    """
    import cvxpy as cp
    cov = returns_window.cov().values * periods_per_year
    n = cov.shape[0]
    w = cp.Variable(n, pos=True)
    obj = cp.Minimize(
        0.5 * cp.quad_form(w, cp.psd_wrap(cov)) - (1.0 / n) * cp.sum(cp.log(w))
    )
    cp.Problem(obj).solve(solver=cp.CLARABEL)
    if w.value is None:
        return np.ones(n) / n
    weights = np.maximum(w.value, 0)
    return weights / weights.sum()


def fit_max_diversification(returns_window, periods_per_year=252, **kwargs):
    """Choueifaty's maximum diversification portfolio.

    Maximize the diversification ratio (wᵀσ) / sqrt(wᵀΣw), i.e. the
    ratio of weighted average single-asset vol to portfolio vol.
    Doesn't use expected returns.
    """
    cov = returns_window.cov().values * periods_per_year
    sigma = np.sqrt(np.diag(cov))
    n = len(sigma)

    def neg_dr(w):
        port_vol = np.sqrt(w @ cov @ w)
        if port_vol == 0:
            return 0.0
        return -(w @ sigma) / port_vol

    result = minimize(
        neg_dr,
        np.ones(n) / n,
        method='SLSQP',
        bounds=[(0.0, 1.0)] * n,
        constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1.0}],
    )
    return result.x


def fit_hrp(returns_window, periods_per_year=252, **kwargs):
    """Hierarchical Risk Parity (López de Prado, 2016).

    Cluster assets by correlation distance, then allocate top-down via
    recursive bisection using inverse-variance within each split.
    Avoids inverting Σ entirely.
    """
    from scipy.spatial.distance import squareform
    from scipy.cluster.hierarchy import linkage

    cov = returns_window.cov().values
    corr = returns_window.corr().values
    n = cov.shape[0]

    # 1. Correlation distance
    dist = np.sqrt(np.clip(0.5 * (1 - corr), 0, None))

    # 2. Hierarchical clustering (single linkage)
    link = linkage(squareform(dist, checks=False), method='single')

    # 3. Quasi-diagonalization: leaf order from linkage
    sort_idx = _hrp_quasi_diag(link, n)

    # 4. Recursive bisection
    weights = _hrp_recursive_bisection(cov, sort_idx)
    return weights


def _hrp_quasi_diag(link, n_items):
    link = link.astype(int)
    sort = pd.Series([link[-1, 0], link[-1, 1]])
    while sort.max() >= n_items:
        sort.index = range(0, sort.shape[0] * 2, 2)
        big = sort[sort >= n_items]
        i = big.index
        j = big.values - n_items
        sort[i] = link[j, 0]
        df = pd.Series(link[j, 1], index=i + 1)
        sort = pd.concat([sort, df]).sort_index()
        sort.index = range(sort.shape[0])
    return sort.tolist()


def _hrp_cluster_var(cov, cluster):
    sub = cov[np.ix_(cluster, cluster)]
    inv_var = 1.0 / np.diag(sub)
    w = inv_var / inv_var.sum()
    return float(w @ sub @ w)


def _hrp_recursive_bisection(cov, sort_idx):
    n = cov.shape[0]
    w = np.ones(n)
    clusters = [list(range(n))]  # work in *sorted* index space
    sorted_assets = sort_idx     # original-index in sorted order
    while clusters:
        new_clusters = []
        for c in clusters:
            if len(c) <= 1:
                continue
            mid = len(c) // 2
            c1, c2 = c[:mid], c[mid:]
            real_c1 = [sorted_assets[i] for i in c1]
            real_c2 = [sorted_assets[i] for i in c2]
            v1 = _hrp_cluster_var(cov, real_c1)
            v2 = _hrp_cluster_var(cov, real_c2)
            alpha = 1 - v1 / (v1 + v2)
            for i in c1:
                w[sorted_assets[i]] *= alpha
            for i in c2:
                w[sorted_assets[i]] *= (1 - alpha)
            new_clusters.append(c1)
            new_clusters.append(c2)
        clusters = new_clusters
    return w / w.sum()


def risk_contributions(weights, cov):
    """Per-asset contribution to total portfolio variance.

    Useful for diagnosing risk parity solutions and comparing how
    other portfolios distribute risk.
    """
    weights = np.asarray(weights)
    port_var = weights @ cov @ weights
    marginal = cov @ weights
    return weights * marginal / port_var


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

def _apply_cap(weights, cap):
    """Cap individual weights at `cap` and renormalize.

    Iterative redistribution: when a weight is capped, the excess is
    re-distributed proportionally among non-capped weights. If that
    pushes another weight over the cap, iterate.
    """
    w = np.asarray(weights, dtype=float).copy()
    for _ in range(50):
        over = w > cap
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        non_capped = ~over
        if not non_capped.any():
            break
        denom = w[non_capped].sum()
        if denom <= 0:
            w[non_capped] = excess / non_capped.sum()
        else:
            w[non_capped] += excess * (w[non_capped] / denom)
    s = w.sum()
    return w / s if s > 0 else w


def walk_forward_realistic(returns, fit_fn,
                            train_window_days=504, rebalance_freq='QS',
                            cost_bps_per_side=0.0, rebalance_threshold=None,
                            weight_cap=None, **fit_kwargs):
    """Walk-forward with drift tracking, transaction costs, threshold rebalancing,
    and per-asset weight caps.

    Differences from `walk_forward`:
    - Weights *drift* between rebalances (portfolio returns reflect drifted
      weights, not target weights)
    - At each scheduled rebalance, may skip the trade if max-drift < threshold
    - Charges turnover * cost on the first day of each executed rebalance
    - Applies a per-asset cap via iterative redistribution before trading

    Returns
    -------
    oos_returns : pd.Series of daily portfolio returns, net of costs
    weights_history : pd.DataFrame of post-rebalance weights at each scheduled date
    cost_log : pd.DataFrame with turnover, cost, and rebalanced flag per scheduled date
    """
    if len(returns) <= train_window_days:
        raise ValueError(f"Need >{train_window_days} days; got {len(returns)}.")

    first_fit_date = returns.index[train_window_days]
    rebalance_dates = pd.date_range(
        start=first_fit_date, end=returns.index[-1], freq=rebalance_freq
    )

    n = returns.shape[1]
    oos = pd.Series(np.nan, index=returns.index, dtype=float)
    weights_history = []
    cost_log = []
    current_weights = None
    cost_per_side = cost_bps_per_side / 10_000.0

    for i, date in enumerate(rebalance_dates):
        train = returns[returns.index < date].tail(train_window_days)
        if len(train) < train_window_days:
            continue

        target = fit_fn(train, **fit_kwargs)
        if weight_cap is not None:
            target = _apply_cap(target, weight_cap)

        if current_weights is None:
            rebalanced = True
            turnover = float(target.sum())  # entering from cash
        elif rebalance_threshold is not None:
            drift = float(np.max(np.abs(current_weights - target)))
            rebalanced = drift >= rebalance_threshold
            turnover = float(np.sum(np.abs(current_weights - target))) if rebalanced else 0.0
        else:
            rebalanced = True
            turnover = float(np.sum(np.abs(current_weights - target)))

        if rebalanced:
            current_weights = target.copy()
            cost = turnover * cost_per_side
        else:
            cost = 0.0  # current_weights remains drifted

        cost_log.append({
            'date': date, 'turnover': turnover, 'cost': cost, 'rebalanced': rebalanced,
        })
        weights_history.append({'date': date, **dict(zip(returns.columns, current_weights))})

        next_date = (rebalance_dates[i + 1] if i + 1 < len(rebalance_dates)
                     else returns.index[-1] + pd.Timedelta(days=1))
        hold = returns[(returns.index >= date) & (returns.index < next_date)]
        if len(hold) == 0:
            continue

        # Track drift day-by-day during the hold period
        w_now = current_weights.copy()
        port_daily = np.zeros(len(hold))
        hold_vals = hold.values
        for t in range(len(hold)):
            r_t = hold_vals[t]
            port_ret = float(w_now @ r_t)
            port_daily[t] = port_ret
            # Drift: each asset's weight grows by (1 + r_i) / (1 + r_p)
            growth = 1.0 + port_ret
            if growth > 0:
                w_now = w_now * (1.0 + r_t) / growth

        if cost > 0:
            port_daily[0] -= cost

        oos.loc[hold.index] = port_daily
        current_weights = w_now  # carry drifted weights into next period

    return (
        oos.dropna(),
        pd.DataFrame(weights_history).set_index('date'),
        pd.DataFrame(cost_log).set_index('date'),
    )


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
