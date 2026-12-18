import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

from wti import evaluation, metrics, varmodel
from wti.backtest import Costs, simulate
from wti.strategies import targets

from .test_no_lookahead import make_panel


def test_var_ols_and_irf_match_statsmodels():
    panel = make_panel(seed=2)
    B, sigma = varmodel.ols(panel.to_numpy(), 2)
    ref = VAR(panel).fit(2)
    assert np.allclose(B, ref.params.to_numpy())
    assert np.allclose(sigma, ref.sigma_u.to_numpy())
    assert np.allclose(varmodel.irf(B, sigma, 2, 10), ref.irf(10).orth_irfs)


def test_block_bootstrap_irf_bands():
    panel = make_panel(seed=4)
    a = varmodel.block_bootstrap_irf(panel, 2, 8, draws=60, block=10, seed=1)
    b = varmodel.block_bootstrap_irf(panel, 2, 8, draws=60, block=10, seed=1)
    wild = varmodel.wild_bootstrap_irf(panel, 2, 8, draws=60, seed=1)
    assert a.shape == (60, 9, 3, 3) and np.allclose(a, b)
    # impact responses depend on Sigma: the wild bootstrap keeps Sigma almost fixed, the block bootstrap does not
    assert a[:, 0, 1, 0].std() > 2 * wild[:, 0, 1, 0].std()
    point = varmodel.irf(*varmodel.ols(panel.to_numpy(), 2), 2, 8)
    lo, hi = np.quantile(a, [0.05, 0.95], axis=0)
    assert (lo[0] <= point[0] + 1e-9).all() and (point[0] <= hi[0] + 1e-9).all()


def test_costs_on_trades_and_rolls():
    idx = pd.bdate_range("2020-01-01", periods=6)
    daily = pd.DataFrame(
        {"ret": 0.0, "roll": [False, False, False, True, False, False], "price": 50.0, "rf": 0.0}, index=idx
    )
    bt = simulate(daily, pd.Series([2.0], index=[idx[0]]), lag=1, costs=Costs(1.0, 0.01, 0.0025))
    rate = 0.0125 / 50.0
    assert np.isclose(bt["cost"].iloc[1], 2.0 * rate)  # buy 2x
    assert np.isclose(bt["cost"].iloc[3], 2 * 2.0 * rate)  # roll: sell old, buy new
    assert np.isclose(bt["cost"].sum(), 6.0 * rate)


def test_drawdown_and_cagr():
    idx = pd.bdate_range("2020-01-01", periods=4)
    r = pd.Series([0.10, -0.50, 0.20, 0.0], index=idx)
    assert np.isclose(metrics.drawdown(r).min(), -0.5)
    assert np.isclose(metrics.wealth(r).iloc[-1], 1.1 * 0.5 * 1.2)
    two_years = pd.Series([0.0, 0.21], index=pd.to_datetime(["2020-01-01", "2021-12-31"]))
    assert np.isclose(metrics.cagr(two_years), 0.10, atol=2e-4)


def test_carry_targets_follow_slope_sign_and_vol_target():
    idx = pd.date_range("2020-01-03", periods=4, freq="W-FRI")
    slope = pd.Series([10.0, -5.0, 0.0, 3.0], index=idx)
    sigma = pd.Series([0.35, 0.70, 0.35, 0.10], index=idx)
    rhat = pd.Series([0.1, 0.1, -0.1, -0.1], index=idx)
    t = targets(rhat, sigma, slope, target_vol=0.35, max_leverage=2.0)
    assert t["carry"].tolist() == [1.0, -1.0, 0.0, 1.0]  # long backwardation, short contango
    assert np.allclose(t["carry_vol"], [1.0, -0.5, 0.0, 2.0])  # 0.35 / 0.10 = 3.5, capped at 2
    assert np.allclose(t["var_vol"], [1.0, 0.5, -1.0, -2.0])
    assert (t["benchmark"] == 1.0).all()


def test_sharpe_inference_is_sensible():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2000-01-03", periods=2520)
    good = pd.Series(rng.normal(0.0008, 0.01, len(idx)), index=idx)
    assert metrics.probabilistic_sharpe(good) > 0.95
    many_trials = rng.normal(0, 0.5, 200)
    assert metrics.deflated_sharpe(good, many_trials)["dsr"] < metrics.probabilistic_sharpe(good)


def test_var_backtest_counts_hits():
    r = pd.Series([-3.0, 0.1, 0.2, -2.5, 0.3] * 20)
    var = pd.Series([-2.0] * 100)
    res = evaluation.var_backtest(r, var, 0.05)
    assert res["hits"] == 40 and res["kupiec_pvalue"] < 0.01
