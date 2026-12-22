import numpy as np
from pairs_lab import Config, evaluate, fit_formation, rolling_backtest, synthetic_prices


def test_cointegration_on_known_synthetic_pair():
    p = synthetic_prices(700)
    model = fit_formation(p.iloc[:400], 'PEP', 'KO')
    assert np.isfinite(model['beta'])
    assert model['coint_p'] < 0.05
    assert np.isfinite(model['half_life'])


def test_walkforward_bounds_and_equity():
    p = synthetic_prices(780)
    bt, folds = rolling_backtest(p, 'PEP', 'KO', Config())
    assert len(bt) == len(p) - 252
    assert set(bt.executed_position.unique()).issubset({-1, 0, 1})
    assert len(folds) >= 5
    assert np.isfinite(bt['net_return']).all()
    assert (bt['drawdown'] <= 1e-12).all()
    assert evaluate(bt)['trading_days'] == len(bt)


def test_lookahead_invariance_on_untouched_past():
    p = synthetic_prices(820)
    cfg = Config()
    original, _ = rolling_backtest(p, 'PEP', 'KO', cfg)
    q = p.copy()
    # Perturb *future* values only. Backtest up to the previous day must remain equal.
    cut = 610
    q.iloc[cut:, q.columns.get_loc('PEP')] *= 2
    shifted, _ = rolling_backtest(q, 'PEP', 'KO', cfg)
    upto = original.index[original.index < p.index[cut]]
    cols = ['z_score', 'signal_at_close', 'executed_position', 'net_return']
    for col in cols:
        np.testing.assert_allclose(original.loc[upto,col], shifted.loc[upto,col],
                                   equal_nan=True, rtol=1e-9, atol=1e-9)


def test_high_cost_does_not_improve_net_return_each_day():
    p = synthetic_prices(720)
    base, _ = rolling_backtest(p, 'PEP', 'KO', Config(cost_bps=0))
    costly, _ = rolling_backtest(p, 'PEP', 'KO', Config(cost_bps=30))
    assert (costly.net_return <= base.net_return + 1e-12).all()
    assert np.isclose(base.net_return.sum() - costly.net_return.sum(), costly.cost.sum())

def test_executed_entries_and_liquidation():
    bt,folds=rolling_backtest(synthetic_prices(), 'PEP','KO')
    assert bt.entry.sum()==folds.trades.sum()>0
    for _,g in bt.groupby('fold_start'):
        assert g.executed_position.iloc[0]==0
        assert g.signal_at_close.iloc[-1]==0
        np.testing.assert_allclose(g.turnover.sum(), 2*g.entry.sum())
        np.testing.assert_array_equal(g.executed_position.values[1:],g.signal_at_close.values[:-1])

def test_no_trades_on_one_day_windows():
    bt,folds=rolling_backtest(synthetic_prices(260),'PEP','KO',Config(holdout=1))
    assert folds.trades.sum()==0
    assert (bt.equity==1).all()

def test_no_eligible_windows():
    bt,folds=rolling_backtest(synthetic_prices(425),'PEP','KO',Config(require_cointegration=True,max_cointegration_p=0))
    assert not folds.eligible.any()
    assert bt.turnover.sum()==0

def test_invalid_cost():
    import pytest
    with pytest.raises(ValueError):
        rolling_backtest(synthetic_prices(),'PEP','KO',Config(cost_bps=-1))
