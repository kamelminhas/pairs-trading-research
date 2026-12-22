"""Educational statistical-arbitrage research prototype.

Uses a fixed-parameter walk-forward backtest: parameters are estimated on
training windows, signals are formed from information at the current close,
and positions are executed on the next bar. Results are not trading advice.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint


@dataclass(frozen=True)
class Config:
    formation: int = 252          # approx. 1 trading year
    holdout: int = 63             # approx. one quarter
    z_window: int = 30
    entry_z: float = 1.75
    exit_z: float = 0.35
    stop_z: float = 4.0
    cost_bps: float = 10.0        # cost per $1 traded
    require_cointegration: bool = False
    max_cointegration_p: float = 0.05


def synthetic_prices(n: int = 820, seed: int = 17) -> pd.DataFrame:
    """Reproducible SIMULATED data for QA, not historical equity prices."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=n)
    latent = 4.6 + np.cumsum(rng.normal(0.0002, 0.009, n))
    residual = np.zeros(n)
    for t in range(1, n):
        residual[t] = 0.88 * residual[t-1] + rng.normal(0, 0.018)
    # Two related, positive price processes with a stationary log spread.
    return pd.DataFrame({
        "PEP": np.exp(5.1 + 0.83 * (latent - 4.6) + residual),
        "KO": np.exp(latent),
    }, index=idx)


def read_prices(csv_path: str, y: str, x: str) -> pd.DataFrame:
    prices = pd.read_csv(csv_path, parse_dates=["Date"]).set_index("Date").sort_index()
    for name in (y, x):
        if name not in prices.columns:
            raise ValueError(f"Required column {name!r} not found; expected Date, {y}, {x}.")
    return prices[[y, x]].astype(float).dropna()


def fit_formation(train: pd.DataFrame, y: str, x: str) -> dict:
    """Fit log-price hedge and run Engle-Granger and ADF tests on training ONLY."""
    if (train[[y, x]] <= 0).any().any():
        raise ValueError("Prices must be positive")
    ly = np.log(train[y].to_numpy())
    lx = np.log(train[x].to_numpy())
    design = np.column_stack([np.ones(len(lx)), lx])
    intercept, beta = np.linalg.lstsq(design, ly, rcond=None)[0]
    spread = ly - (intercept + beta * lx)
    coint_p = float(coint(ly, lx, trend='c', autolag='aic')[1])
    adf_p = float(adfuller(spread, regression='c', autolag='aic',result_object=True).pvalue)

    # Discretization of Ornstein-Uhlenbeck-style mean reversion:
    # delta_s = alpha + gamma * s_{t-1} + error; half-life = -log(2)/log(1+gamma) for positive AR(1) persistence.
    delta = np.diff(spread)
    gamma = np.linalg.lstsq(
        np.column_stack([np.ones(len(spread) - 1), spread[:-1]]), delta, rcond=None
    )[0][1]
    half_life = float(-np.log(2) / np.log1p(gamma)) if -1 < gamma < 0 else float('inf')
    return dict(intercept=float(intercept), beta=float(beta),
                coint_p=coint_p, adf_p=adf_p, half_life=half_life)


def position_from_z(z: float, previous: int, cfg: Config) -> int:
    """-1: short spread, +1: long spread, 0: flat."""
    if not np.isfinite(z):
        return 0
    if abs(z) >= cfg.stop_z:
        return 0
    if previous == 0:
        if z <= -cfg.entry_z:
            return 1
        if z >= cfg.entry_z:
            return -1
        return 0
    if abs(z) <= cfg.exit_z:
        return 0
    return previous


def rolling_backtest(prices: pd.DataFrame, y: str, x: str,
                     cfg: Config = Config()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward OOS research with one-day-lagged positions and friction.

    For each fold, OLS and stationarity tests use trailing formation prices.
    Each trading-day signal sees ONLY that day's close and prior prices.
    Position today is yesterday's signal; transaction cost is charged on the
    absolute change in gross-normalized position weights.
    """
    if cfg.holdout < 1 or cfg.z_window < 2 or not np.isfinite(cfg.cost_bps) or cfg.cost_bps < 0:
        raise ValueError("Check holdout, z_window and cost_bps")
    if y == x:
        raise ValueError("Two distinct assets required")
    frame = prices[[y, x]].astype(float).sort_index().dropna()
    if not frame.index.is_unique:
        raise ValueError("Dates must be unique")
    if not np.isfinite(frame.to_numpy()).all() or (frame <= 0).any().any():
        raise ValueError("All prices must be positive")
    if cfg.z_window >= cfg.formation // 2:
        raise ValueError("z_window must be shorter than half formation")
    if len(frame) <= cfg.formation:
        raise ValueError("Not enough observations for walk-forward holdout")

    records = []
    folds = []
    logp = np.log(frame)
    ret = frame.pct_change().fillna(0.0)
    prior_weights = np.zeros(2, dtype=float)

    for start in range(cfg.formation, len(frame), cfg.holdout):
        end = min(start + cfg.holdout, len(frame))
        train = frame.iloc[start - cfg.formation:start]
        pars = fit_formation(train, y, x)
        enabled = (not cfg.require_cointegration or
                   pars['coint_p'] < cfg.max_cointegration_p)
        history = logp.iloc[max(0, start-cfg.z_window):end]
        spread = history[y] - (pars['intercept'] + pars['beta'] * history[x])
        # Current bar is allowed for signal at close, but not for same-bar PnL.
        z = (spread - spread.rolling(cfg.z_window).mean()) / spread.rolling(cfg.z_window).std(ddof=1)
        denom = 1.0 + abs(pars['beta'])
        unit_weights = np.array([1.0 / denom, -pars['beta'] / denom])
        prior_signal = 0    # flat on each regime re-estimation for clarity
        fold_trade_count = 0
        for t in range(start, end):
            timestamp = frame.index[t]
            current_weights = prior_signal * unit_weights
            today_ret = ret.iloc[t][[y, x]].to_numpy()
            turnover = float(np.abs(current_weights - prior_weights).sum())
            cost = cfg.cost_bps / 10000.0 * turnover
            gross = float(current_weights @ today_ret)
            net = gross - cost
            this_z = float(z.loc[timestamp])
            next_signal = position_from_z(this_z, prior_signal, cfg) if enabled else 0
            # Liquidate at the last close of each fold. Ignore unfilled signals.
            closing = t == end - 1
            if closing:
                next_signal = 0
                turnover += float(np.abs(current_weights).sum())
                cost = cfg.cost_bps / 10000.0 * turnover
                net = gross - cost
            entry = int(prior_signal != 0 and not np.any(prior_weights))
            if entry:
                fold_trade_count += 1
            records.append(dict(date=timestamp, fold_start=frame.index[start],
                                entry=entry, z_score=this_z, signal_at_close=next_signal,
                                executed_position=prior_signal, gross_return=gross,
                                turnover=turnover, cost=cost, net_return=net,
                                cointegration_p=pars['coint_p'], beta=pars['beta']))
            prior_weights = np.zeros(2) if closing else current_weights
            prior_signal = next_signal
        folds.append(dict(train_end=frame.index[start-1],
                          test_start=frame.index[start], test_end=frame.index[end-1],
                          test_days=end-start, trades=fold_trade_count,
                          eligible=enabled, **pars))

    bt = pd.DataFrame.from_records(records).set_index('date')
    bt['equity'] = (1.0 + bt['net_return']).cumprod()
    bt['peak_equity'] = bt['equity'].cummax()
    bt['drawdown'] = bt['equity'] / bt['peak_equity'] - 1
    return bt, pd.DataFrame.from_records(folds)


def evaluate(bt: pd.DataFrame) -> dict[str, float]:
    r = bt['net_return'].to_numpy()
    mean, std = np.mean(r), np.std(r, ddof=1)
    sharpe = np.sqrt(252) * mean / std if std else float('nan')
    total = float(np.prod(1 + r) - 1)
    return dict(trading_days=int(len(r)), total_return=total,
                annualized_return=float((1+total)**(252/max(len(r),1))-1) if total>-1 else -1,
                annualized_volatility=float(std*np.sqrt(252)),
                sharpe=float(sharpe), max_drawdown=float(bt['drawdown'].min()),
                daily_turnover=float(bt['turnover'].mean()),
                executed_round_trips=int(bt['entry'].sum()),
                total_transaction_cost_fraction=float(bt['cost'].sum()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', help='CSV with Date, Y, X columns; omit for SIMULATED demonstration')
    p.add_argument('--y', default='PEP')
    p.add_argument('--x', default='KO')
    p.add_argument('--out', default='results')
    p.add_argument('--cost-bps', type=float, default=10.0)
    p.add_argument('--formation', type=int, default=252)
    p.add_argument('--holdout', type=int, default=63)
    p.add_argument('--require-cointegration', action='store_true')
    args = p.parse_args()
    prices = read_prices(args.csv, args.y, args.x) if args.csv else synthetic_prices()
    cfg = Config(formation=args.formation, holdout=args.holdout,
                 cost_bps=args.cost_bps,
                 require_cointegration=args.require_cointegration)
    bt, folds = rolling_backtest(prices, args.y, args.x, cfg)
    metrics = evaluate(bt)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    bt.to_csv(out/'daily_backtest.csv', index_label='Date')
    folds.to_csv(out/'walkforward_folds.csv', index=False)
    pd.Series(metrics).to_csv(out/'metrics.csv', header=['Value'])
    print('SIMULATED SERIES — NOT ACTUAL PEPSICO/COCA-COLA PRICES' if not args.csv else 'INPUT CSV SERIES')
    print(pd.Series(metrics).to_string(float_format=lambda x:f'{x:.4f}'))
    print('Saved:', out)

if __name__ == '__main__':
    main()
