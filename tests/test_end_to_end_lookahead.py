"""End-to-end look-ahead test on the real data: shock every input that becomes known
after a cut-off date and check that no decision taken at or before it changes."""

import numpy as np
import pandas as pd
import pytest

from wti import garch, varmodel
from wti.backtest import Costs, daily_frame, simulate
from wti.data import load_curve, load_stocks, load_tbill
from wti.features import abnormal_inventory_change, decision_dates, weekly_panel
from wti.futures import clean_curve, roll_yield, rolled_returns
from wti.strategies import targets

END = pd.Timestamp("2012-12-31")
LAG = 6  # inventory release lag in days, as in config


def pipeline(raw, stocks, tbill):
    curve, rolls, _ = clean_curve(raw)
    curve, rolls = curve.loc[:END], rolls[rolls <= END]
    rolled = rolled_returns(curve, rolls, 2)
    slope = roll_yield(curve, 2, 4)
    dates = decision_dates(rolled.index)
    panel = weekly_panel(rolled, slope, abnormal_inventory_change(stocks, 5), dates, LAG)
    fc = garch.walk_forward(100 * rolled["logret"], "EGARCH-t", "2010-06-01", 21, horizon=1)
    sigma = np.sqrt(fc["h1"]) / 100 * np.sqrt(252)
    rhat = varmodel.walk_forward(panel[["inv", "slope", "r"]], 4, "2010-06-04")
    tgt = targets(rhat, sigma.reindex(rhat.index), panel["slope"].reindex(rhat.index), 0.35, 2.0)
    daily = daily_frame(rolled, tbill)
    return tgt, {n: simulate(daily, tgt[n], lag=1, costs=Costs()) for n in tgt.columns}


@pytest.mark.parametrize("cut", ["2011-06-17", "2012-02-22"])  # a decision Friday and a Wednesday
def test_full_chain_ignores_data_published_after_cut(cut):
    cut = pd.Timestamp(cut)
    raw, stocks, tbill = load_curve(), load_stocks().astype(float), load_tbill().astype(float)
    shocked_raw = raw.copy()
    after = shocked_raw.index > cut
    shocked_raw.loc[after] *= 0.6  # price level
    shocked_raw.loc[after, "c4"] *= 1.15  # curve flips towards contango
    shocked_stocks = stocks.copy()
    shocked_stocks[stocks.index + pd.Timedelta(days=LAG) > cut] *= 1.1  # weeks published after cut
    shocked_tbill = tbill.copy()
    shocked_tbill[tbill.index > cut] += 5.0
    tgt_a, bt_a = pipeline(raw, stocks, tbill)
    tgt_b, bt_b = pipeline(shocked_raw, shocked_stocks, shocked_tbill)
    before = tgt_a.index[tgt_a.index <= cut]
    pd.testing.assert_frame_equal(tgt_a.loc[before], tgt_b.loc[before])
    assert not np.allclose(tgt_a.iloc[-20:], tgt_b.iloc[-20:])  # the shock does reach later decisions
    first_after = bt_a["carry_vol"].index[bt_a["carry_vol"].index > cut][0]
    for name in tgt_a.columns:
        a, b = bt_a[name], bt_b[name]
        pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut])
        assert a.at[first_after, "pos"] == b.at[first_after, "pos"]  # traded on pre-cut information only
