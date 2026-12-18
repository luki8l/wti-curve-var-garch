"""End-to-end analysis. Every number in the report is produced here.

python -m wti.analysis            # run and cache results in output/
"""

from __future__ import annotations

import json
import pickle
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml
from statsmodels.stats.diagnostic import acorr_ljungbox

from wti import evaluation, garch, metrics, stylized, varmodel
from wti.backtest import Costs, daily_frame, simulate, vol_scale
from wti.data import load_curve, load_optional, load_stocks, load_tbill, verify_manifest
from wti.features import abnormal_inventory_change, decision_dates, weekly_panel
from wti.futures import clean_curve, roll_diagnostics, roll_yield, rolled_returns
from wti.paths import CONFIG, OUTPUT, ensure_dirs
from wti.strategies import MAIN, NAMES, carry_direction, targets

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="arch")


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


@dataclass
class Inputs:
    curve: pd.DataFrame
    rolls: pd.DatetimeIndex
    spikes: pd.DataFrame
    rolled: pd.DataFrame
    daily: pd.DataFrame
    slope_daily: pd.Series
    panel: pd.DataFrame
    roll_diag: pd.DataFrame
    ovx: pd.Series | None
    manifest: dict = field(default_factory=dict)
    n_incomplete: int = 0  # trading days dropped because one of contracts 1-4 is missing


def build_inputs(cfg: dict, slope_far: int | None = None, seasonal_years: int | None = None) -> Inputs:
    manifest = verify_manifest()
    end = pd.Timestamp(cfg["sample"]["end"])
    raw = load_curve()
    curve, rolls, spikes = clean_curve(raw)
    span = raw.loc[curve.index[0] : end]
    n_incomplete = int(span.isna().any(axis=1).sum())
    curve = curve.loc[:end]
    rolls = rolls[rolls <= end]
    rolled = rolled_returns(curve, rolls, cfg["futures"]["hold"])
    far = slope_far or cfg["futures"]["slope_far"]
    slope = roll_yield(curve, cfg["futures"]["slope_near"], far)
    inv = abnormal_inventory_change(load_stocks(), seasonal_years or cfg["inventory"]["seasonal_years"])
    dates = decision_dates(rolled.index)
    panel = weekly_panel(rolled, slope, inv, dates, cfg["inventory"]["release_lag_days"])
    panel = panel[cfg["var"]["variables"]]
    ovx = load_optional("fred_OVXCLS.csv")
    return Inputs(
        curve=curve,
        rolls=rolls,
        spikes=spikes,
        rolled=rolled,
        daily=daily_frame(rolled, load_tbill()),
        slope_daily=slope,
        panel=panel,
        roll_diag=roll_diagnostics(curve, rolls),
        ovx=ovx,
        manifest=manifest,
        n_incomplete=n_incomplete,
    )


def period(frame, bounds):
    return frame.loc[pd.Timestamp(bounds[0]) : pd.Timestamp(bounds[1])]


# ----------------------------------------------------------------------------- volatility
def volatility(inp: Inputs, cfg: dict) -> dict:
    y = 100.0 * inp.rolled["logret"]
    is_end = cfg["sample"]["in_sample_end"]
    specs = garch.compare_specs(y.loc[:is_end])
    gcfg = cfg["garch"]
    # residual diagnostics of the selected model on the design sample
    chosen = garch.fit(y.loc[:is_end], gcfg["spec"])
    z = chosen.std_resid.dropna()
    persistence = float(specs.at[gcfg["spec"], "persistence"])  # beta for EGARCH, alpha + beta (+ gamma/2) else
    diagnostics = {
        "lb10_p_z": float(acorr_ljungbox(z, lags=[10]).lb_pvalue.iloc[0]),
        "lb10_p_z2": float(acorr_ljungbox(z**2, lags=[10]).lb_pvalue.iloc[0]),
        "half_life_days": float(np.log(0.5) / np.log(persistence)),
    }
    main = garch.walk_forward(y, gcfg["spec"], gcfg["start"], gcfg["refit_every"], horizon=1)
    normal = garch.walk_forward(y, "GARCH-N", gcfg["start"], gcfg["refit_every"], horizon=1)
    ewma = garch.ewma_variance(y)
    roll63 = garch.rolling_variance(y, 63)
    # forecast made at t for t+1, aligned with the realised square on t+1
    fc = pd.DataFrame(
        {
            gcfg["spec"]: main["h1"],
            "GARCH-N": normal["h1"],
            "EWMA": ewma.reindex(main.index),
            "Rolling 63d": roll63.reindex(main.index),
        }
    ).shift(1)
    realised = (y**2).reindex(fc.index)
    data = pd.concat([fc, realised.rename("rv")], axis=1).dropna()
    evals = {}
    for name, bounds in cfg["periods"].items():
        sub = period(data, bounds)
        losses = {m: evaluation.qlike(sub["rv"], sub[m]) for m in fc.columns}
        rows = {}
        for m in fc.columns:
            row = {"qlike": float(losses[m].mean())}
            if m != gcfg["spec"]:
                row.update(evaluation.diebold_mariano(losses[gcfg["spec"]], losses[m]))
            rows[m] = row
        evals[name] = pd.DataFrame(rows).T
    sigma_daily = np.sqrt(main["h1"]) / 100.0
    ovx_corr = None
    if inp.ovx is not None:
        both = pd.concat([sigma_daily * np.sqrt(252), inp.ovx / 100.0], axis=1, join="inner").dropna()
        ovx_corr = float(both.corr().iloc[0, 1])
    return {
        "specs": specs,
        "diagnostics": diagnostics,
        "forecast": main,
        "sigma_ann": (sigma_daily * np.sqrt(252)).rename("sigma_ann"),
        "eval": evals,
        "ovx_corr": ovx_corr,
    }


def value_at_risk(inp: Inputs, cfg: dict, vol: dict, positions: dict[str, pd.Series]) -> dict:
    """1-day VaR from the GARCH-t forecast, backtested for the long benchmark and the strategy."""
    fc = vol["forecast"].shift(1)  # forecast for day t made at t-1
    logret = inp.rolled["logret"]
    out = {}
    for name, pos in positions.items():
        held = pos.shift(1).reindex(fc.index)
        rows = {}
        for alpha in (0.01, 0.05):
            q = garch.t_quantile(alpha, fc["nu"].to_numpy())
            sigma = np.sqrt(fc["h1"]) / 100.0
            mu = fc["mu"] / 100.0
            # alpha-quantile of w * r with r = mu + sigma * z and z symmetric:
            # w * mu + |w| * sigma * q_alpha for long and short exposure alike
            var = held * mu + held.abs() * sigma * q
            strat = held * logret.reindex(fc.index)
            data = pd.concat([strat.rename("r"), var.rename("var"), held.rename("w")], axis=1).dropna()
            data = data[data["w"] != 0]
            for pname, bounds in cfg["periods"].items():
                sub = period(data, bounds)
                rows[(pname, alpha)] = evaluation.var_backtest(sub["r"], sub["var"], alpha)
        out[name] = pd.DataFrame(rows).T
    return out


# ----------------------------------------------------------------------------- VAR
def var_analysis(inp: Inputs, cfg: dict, horizon: int = 12, draws: int = 999) -> dict:
    vcfg = cfg["var"]
    panel_is = inp.panel.loc[: cfg["sample"]["in_sample_end"]]
    p = vcfg["lags"]
    order = varmodel.select_order(panel_is, 8)
    B, sigma = varmodel.ols(panel_is.to_numpy(), p)
    names = ["const"] + [f"{c}_L{i}" for i in range(1, p + 1) for c in panel_is.columns]
    coef = pd.DataFrame(B, columns=panel_is.columns, index=names)
    granger_is = varmodel.granger_robust(panel_is, p, "r")
    point = {
        "cholesky": varmodel.irf(B, sigma, p, horizon, "cholesky"),
        "generalized": varmodel.irf(B, sigma, p, horizon, "generalized"),
    }
    method, block = vcfg.get("bootstrap", "block"), vcfg.get("block_length", 13)
    boot = {k: varmodel.bootstrap_irf(panel_is, p, horizon, k, method, draws=draws, block=block, seed=7) for k in point}
    forecast = varmodel.walk_forward(inp.panel, p, vcfg["start"], vcfg["window"])
    # lag-order check for H1: slope response to an inventory shock in a VAR(8) (AIC's choice), 90% bands
    boot8 = varmodel.bootstrap_irf(panel_is, 8, horizon, "cholesky", method, draws=499, block=block, seed=7)
    hi8 = np.quantile(boot8[:, :, 1, 0], 0.95, axis=0)
    sig8 = int(np.argmax(hi8 >= 0)) - 1 if (hi8 >= 0).any() else horizon  # last week with the band below zero
    order_fits = {}
    for lags in (1, 2, 3, 4, 8):
        d = varmodel.diagnostics(panel_is, lags)
        order_fits[lags] = {k: d[k] for k in ("lb12_p_inv", "lb12_p_slope", "lb12_p_r", "portmanteau_pvalue")}
    nxt = panel_is["r"].shift(-1)
    regimes = {}
    for label, mask in (("backwardation", panel_is["slope"] > 0), ("contango", panel_is["slope"] <= 0)):
        x = nxt[mask].dropna()
        t, mean = evaluation._hac_mean_test(x, 4)
        regimes[label] = {"weeks": len(x), "mean_next_week": mean, "t": t, "ann": mean * 52}
    # difference between the regimes: next-week return on a backwardation dummy, Newey-West (4 lags)
    both = pd.concat([nxt.rename("y"), (panel_is["slope"] > 0).astype(float).rename("back")], axis=1).dropna()
    diff = sm.OLS(both["y"], sm.add_constant(both["back"])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    regimes["difference"] = {
        "weeks": len(both),
        "mean_next_week": float(diff.params["back"]),
        "t": float(diff.tvalues["back"]),
        "ann": float(diff.params["back"]) * 52,
        "p": float(diff.pvalues["back"]),
    }
    return {
        "unit_root": varmodel.unit_root_tests(panel_is),
        "slope_sd": float(panel_is["slope"].std()),
        "bootstrap": {"method": method, "block_length": block, "draws": draws},
        "order_fits": pd.DataFrame(order_fits).T,
        "irf8_slope_inv_sig_weeks": sig8,
        "passthrough": varmodel.lag_sum_test(panel_is, p, "r", "slope", 1 / 52),
        "regimes": pd.DataFrame(regimes).T,
        "order": order,
        "coef": coef,
        "sigma": sigma,
        "granger_is": granger_is,
        "diagnostics": varmodel.diagnostics(panel_is, p),
        "irf": point,
        "irf_boot": boot,
        "forecast": forecast,
        "forecast_eval": forecast_eval(inp.panel, forecast, cfg),
    }


def forecast_eval(panel: pd.DataFrame, forecast: pd.Series, cfg: dict) -> pd.DataFrame:
    """Out-of-sample accuracy of the VAR return forecast against the prevailing mean."""
    actual = panel["r"].shift(-1).reindex(forecast.index)
    prevailing = panel["r"].expanding().mean().reindex(forecast.index)
    data = pd.concat([actual.rename("a"), forecast.rename("f"), prevailing.rename("b")], axis=1).dropna()
    rows = {}
    for name, bounds in cfg["periods"].items():
        sub = period(data, bounds)
        row = {"n": len(sub), "oos_r2": evaluation.oos_r2(sub["a"], sub["f"], sub["b"])}
        row.update(evaluation.clark_west(sub["a"], sub["f"], sub["b"]))
        row.update(evaluation.pesaran_timmermann(sub["a"], sub["f"]))
        row["share_long"] = float((sub["f"] > 0).mean())
        rows[name] = row
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- backtests
def run_strategies(
    inp: Inputs,
    cfg: dict,
    rhat: pd.Series,
    sigma_ann: pd.Series,
    *,
    signal: str = "sign",
    target_vol: float | None = None,
    max_leverage: float | None = None,
    lag: int | None = None,
    costs: Costs | None = None,
    rebalance: str = "W",
    band: float = 0.0,
    long_only: bool = False,
    panel: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Backtest all candidates; keyword arguments are one-at-a-time robustness deviations."""
    scfg, ecfg = cfg["sizing"], cfg["execution"]
    panel = inp.panel if panel is None else panel
    dates = rhat.index
    if rebalance == "M":
        dates = pd.DatetimeIndex(pd.Series(dates, index=dates).groupby(dates.to_period("M")).last())
    rhat = rhat.reindex(dates)
    scale = 2.0 * rhat.expanding(min_periods=52).std() if signal == "scaled" else None
    tgt = targets(
        rhat,
        sigma_ann.reindex(dates),
        panel["slope"].reindex(dates),
        target_vol or scfg["target_vol"],
        max_leverage or scfg["max_leverage"],
        signal=signal,
        rhat_scale=scale,
    )
    if band or long_only:
        size = tgt["long_vol"]
        tgt["carry_vol"] = carry_direction(panel["slope"].reindex(tgt.index), band, long_only) * size
    costs = costs or Costs(ecfg["slippage_ticks"], 0.01, ecfg["commission_per_bbl"])
    lag = ecfg["lag_days"] if lag is None else lag
    return {name: simulate(inp.daily, tgt[name], lag=lag, costs=costs) for name in tgt.columns}


def summarise(bts: dict[str, pd.DataFrame], cfg: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for pname, bounds in cfg["periods"].items():
        bench = period(bts["benchmark"], bounds)
        out[pname] = pd.DataFrame(
            {
                name: metrics.summary(period(bt, bounds), None if name == "benchmark" else bench)
                for name, bt in bts.items()
            }
        ).T
    return out


STRESS_WINDOWS = {
    "Asian crisis": ("1997-10-01", "1998-12-31"),
    "GFC collapse": ("2008-07-01", "2008-12-31"),
    "OPEC price war": ("2014-06-01", "2016-02-29"),
    "COVID, negative front month": ("2020-01-01", "2020-04-30"),
    "Russia-Ukraine spike": ("2022-02-24", "2022-06-30"),
}


CRASH_WINDOWS = ("OPEC price war", "COVID, negative front month")


def crash_share(bts: dict[str, pd.DataFrame], cfg: dict) -> dict:
    """How much of the out-of-sample result came in the contango crash windows."""
    main = period(bts[MAIN], cfg["periods"]["oos"])["excess"]
    bench = period(bts["benchmark"], cfg["periods"]["oos"])["excess"]
    inside = pd.Series(False, index=main.index)
    for label in CRASH_WINDOWS:
        a, b = STRESS_WINDOWS[label]
        inside |= (main.index >= pd.Timestamp(a)) & (main.index <= pd.Timestamp(b))
    log_main, log_bench = np.log1p(main), np.log1p(bench)
    return {
        "share_days": float(inside.mean()),
        "share_excess_sum": float(main[inside].sum() / main.sum()),
        "share_excess_log": float(log_main[inside].sum() / log_main.sum()),
        "outperf_inside_log": float(log_main[inside].sum() - log_bench[inside].sum()),
        "outperf_outside_log": float(log_main[~inside].sum() - log_bench[~inside].sum()),
        "sharpe_outside_main": metrics.sharpe(main[~inside]),
        "sharpe_outside_bench": metrics.sharpe(bench[~inside]),
    }


def stress(bts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = {}
    for label, (a, b) in STRESS_WINDOWS.items():
        row = {"start": a, "end": b}
        for name in ("benchmark", "long_vol", MAIN):
            sub = bts[name].loc[a:b]
            row[f"{name}_ret"] = float((1 + sub["excess"]).prod() - 1)
            row[f"{name}_mdd"] = float(metrics.drawdown(sub["excess"]).min())
        rows[label] = row
    return pd.DataFrame(rows).T


def robustness(inp: Inputs, cfg: dict, vol: dict, var_res: dict) -> pd.DataFrame:
    """One-at-a-time deviations from the frozen configuration.

    Rows with strategy carry_vol vary the main strategy; rows with var_vol vary the
    VAR specification behind the competing VAR-signal strategy.
    """
    rhat, sigma = var_res["forecast"], vol["sigma_ann"]
    vcfg = cfg["var"]
    rows = []

    def record(group: str, label: str, bts: dict, strategy: str = MAIN) -> None:
        s = summarise({"benchmark": bts["benchmark"], strategy: bts[strategy]}, cfg)
        rows.append(
            {
                "strategy": strategy,
                "group": group,
                "variant": label,
                "sharpe_val": s["validation"].loc[strategy, "sharpe"],
                "sharpe_oos": s["oos"].loc[strategy, "sharpe"],
                "maxdd_oos": s["oos"].loc[strategy, "max_dd"],
                "turnover_oos": s["oos"].loc[strategy, "turnover"],
            }
        )

    def run(**kwargs):
        return run_strategies(inp, cfg, kwargs.pop("rhat", rhat), kwargs.pop("sigma", sigma), **kwargs)

    record("Baseline", "Frozen configuration", run())
    alt = build_inputs(cfg, slope_far=3)
    record("Signal", "Slope from C2/C3", run(panel=alt.panel))
    record("Signal", "Neutral zone |slope| < 5% p.a.", run(band=5.0))
    record("Signal", "Long/flat (no shorts)", run(long_only=True))
    record("Rebalancing", "Monthly", run(rebalance="M"))
    for tv in (0.20, 0.50):
        record("Target volatility", f"{tv:.0%}", run(target_vol=tv))
    for cap in (1.0, 3.0):
        record("Leverage cap", f"{cap:.0f}x", run(max_leverage=cap))
    ewma = np.sqrt(garch.ewma_variance(100.0 * inp.rolled["logret"])) / 100.0 * np.sqrt(252)
    record("Volatility model", "EWMA (0.94) instead of EGARCH-t", run(sigma=ewma))
    normal = garch.walk_forward(
        100.0 * inp.rolled["logret"], "GARCH-N", cfg["garch"]["start"], cfg["garch"]["refit_every"], horizon=1
    )
    record("Volatility model", "GARCH(1,1)-normal", run(sigma=np.sqrt(normal["h1"]) / 100.0 * np.sqrt(252)))
    for lag in (0, 2):
        record("Execution lag", "0 days (bound)" if lag == 0 else f"{lag} days", run(lag=lag))
    for ticks in (0.0, 3.0, 5.0):
        record(
            "Slippage",
            f"{ticks:.0f} ticks per side",
            run(costs=Costs(ticks, 0.01, cfg["execution"]["commission_per_bbl"])),
        )

    record("VAR signal", f"Frozen VAR({vcfg['lags']})", run(), "var_vol")
    for p in (1, 8):
        alt_rhat = varmodel.walk_forward(inp.panel, p, vcfg["start"], vcfg["window"])
        record("VAR signal", f"VAR({p})", run(rhat=alt_rhat), "var_vol")
    alt_rhat = varmodel.walk_forward(inp.panel, vcfg["lags"], vcfg["start"], 520)
    record("VAR signal", "Rolling 10-year window", run(rhat=alt_rhat), "var_vol")
    for drop in ("inv", "slope"):
        alt_rhat = varmodel.walk_forward(inp.panel.drop(columns=drop), vcfg["lags"], vcfg["start"], vcfg["window"])
        record("VAR signal", f"Without {drop}", run(rhat=alt_rhat), "var_vol")
    return pd.DataFrame(rows)


def cost_breakeven(bts: dict[str, pd.DataFrame], daily: pd.DataFrame, cfg: dict) -> dict:
    """Slippage per side (ticks) at which the out-of-sample Sharpe ratio falls to zero and to the benchmark's.

    Positions do not depend on costs, so excess returns are recomputed from gross returns and turnover.
    """
    from scipy.optimize import brentq

    ecfg, oos = cfg["execution"], cfg["periods"]["oos"]
    tick, comm = 0.01, ecfg["commission_per_bbl"]

    def sharpe_at(ticks: float, name: str = MAIN) -> float:
        bt = period(bts[name], oos)
        return metrics.sharpe(bt["gross"] - bt["turnover"] * (tick * ticks + comm) / daily["price"].reindex(bt.index))

    bench = sharpe_at(ecfg["slippage_ticks"], "benchmark")
    zero = brentq(sharpe_at, 0.0, 1000.0)
    bt = period(bts[MAIN], oos)
    weight = bt["turnover"] / bt["turnover"].sum()
    return {
        "ticks_zero": float(zero),
        "ticks_bench": float(brentq(lambda k: sharpe_at(k) - bench, 0.0, 1000.0)),
        "bp_zero": float((weight * (tick * zero + comm) / daily["price"].reindex(bt.index)).sum() * 1e4),
    }


def rebalancing_weekdays(inp: Inputs, cfg: dict, sigma_ann: pd.Series) -> pd.DataFrame:
    """Main strategy with weekly decisions on each weekday instead of Friday (timing luck)."""
    scfg, ecfg = cfg["sizing"], cfg["execution"]
    costs = Costs(ecfg["slippage_ticks"], 0.01, ecfg["commission_per_bbl"])
    rows = {}
    for day in ("MON", "TUE", "WED", "THU", "FRI"):
        dates = decision_dates(inp.daily.index, f"W-{day}")
        dates = dates[dates >= pd.Timestamp(cfg["var"]["start"])].intersection(sigma_ann.dropna().index)
        slope = 100.0 * inp.slope_daily.reindex(dates).dropna()
        size = vol_scale(sigma_ann.reindex(slope.index), scfg["target_vol"], scfg["max_leverage"])
        bt = simulate(inp.daily, carry_direction(slope) * size, lag=ecfg["lag_days"], costs=costs)
        rows[day.title()] = {
            "sharpe_val": metrics.sharpe(period(bt, cfg["periods"]["validation"])["excess"]),
            "sharpe_oos": metrics.sharpe(period(bt, cfg["periods"]["oos"])["excess"]),
            "maxdd_oos": float(metrics.drawdown(period(bt, cfg["periods"]["oos"])["total"]).min()),
        }
    return pd.DataFrame(rows).T


def placebo(
    inp: Inputs, cfg: dict, sigma_ann: pd.Series, dates: pd.DatetimeIndex, draws: int = 10_000, seed: int = 2024
) -> dict:
    """Out-of-sample Sharpe ratios of random long/short signals that mimic the carry signal.

    Each draw is a two-state Markov chain whose switching probabilities reproduce the number of long
    and short spells of the carry signal in 2010-2024 (so the share of long weeks and the mean regime
    length match); dates, volatility sizing, execution and costs are those of the strategy.
    """
    scfg, ecfg = cfg["sizing"], cfg["execution"]
    costs = Costs(ecfg["slippage_ticks"], 0.01, ecfg["commission_per_bbl"])
    oos = cfg["periods"]["oos"]
    scale = vol_scale(sigma_ann.reindex(dates), scfg["target_vol"], scfg["max_leverage"])
    direction = carry_direction(inp.panel["slope"].reindex(dates))

    def oos_sharpe(d: pd.Series) -> float:
        bt = simulate(inp.daily, d * scale, lag=ecfg["lag_days"], costs=costs)
        return metrics.sharpe(period(bt, oos)["excess"])

    mask = dates >= pd.Timestamp(oos[0]) - pd.Timedelta(days=14)  # decisions whose positions are held from 2010
    long = (direction[mask] > 0).to_numpy()
    spells = 1 + np.flatnonzero(np.diff(long.astype(int)) != 0).size
    n_long_spells = int(long[0]) + int(((~long[:-1]) & long[1:]).sum())
    p_exit_long = n_long_spells / long.sum()
    p_exit_short = (spells - n_long_spells) / (~long).sum()
    rng = np.random.default_rng(seed)
    sharpes = np.empty(draws)
    for b in range(draws):
        state, u = rng.random() < long.mean(), rng.random(long.size)
        path = np.empty(long.size)
        for i in range(long.size):
            if i and u[i] < (p_exit_long if state else p_exit_short):
                state = not state
            path[i] = 1.0 if state else -1.0
        fake = direction.copy()
        fake[mask] = path
        sharpes[b] = oos_sharpe(fake)
    actual = oos_sharpe(direction)
    return {
        "actual": actual,
        "share_long": float(long.mean()),
        "mean_spell_weeks": float(long.size / spells),
        "draws": draws,
        "median": float(np.median(sharpes)),
        "q95": float(np.quantile(sharpes, 0.95)),
        "p_value": float((sharpes >= actual).mean()),
    }


def multiple_testing(bts: dict, summary: dict, robust: pd.DataFrame, cfg: dict) -> dict:
    """Deflated Sharpe for the selection on validation, Holm-adjusted p-values out of sample."""
    candidates = [n for n in NAMES if n != "benchmark"]
    # every distinct configuration evaluated on validation: the six candidates (the benchmark is one of them)
    # and the robustness variants; the "Frozen" rows repeat a candidate and are not counted twice
    variants = robust[(robust["group"] != "Baseline") & ~robust["variant"].str.startswith("Frozen")]
    trials = np.concatenate(
        [summary["validation"].loc[list(NAMES), "sharpe"].to_numpy(), variants["sharpe_val"].to_numpy()]
    )
    val = period(bts[MAIN], cfg["periods"]["validation"])["excess"]
    pvals = {n: 1.0 - metrics.probabilistic_sharpe(period(bts[n], cfg["periods"]["oos"])["excess"]) for n in candidates}
    order = sorted(pvals, key=pvals.get)
    holm, running = {}, 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[name]))
        holm[name] = running
    oos_main = period(bts[MAIN], cfg["periods"]["oos"])["excess"]
    oos_bench = period(bts["benchmark"], cfg["periods"]["oos"])["excess"]
    return {
        "dsr_validation": metrics.deflated_sharpe(val, trials),
        "pvalues_oos": pvals,
        "holm_oos": holm,
        "bootstrap_oos": metrics.bootstrap_sharpe(oos_main, oos_bench),
    }


def bts_dates(rhat: pd.Series, sigma_ann: pd.Series, panel: pd.DataFrame) -> pd.DatetimeIndex:
    """Weekly decision dates shared by all candidates (as in strategies.targets)."""
    return rhat.index.intersection(sigma_ann.dropna().index).intersection(panel.index)


def subperiods(bts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    spans = {"2010-2014": ("2010", "2014"), "2015-2019": ("2015", "2019"), "2020-2024": ("2020", "2024")}
    return pd.DataFrame(
        {label: {n: metrics.sharpe(bt.loc[a:b, "excess"]) for n, bt in bts.items()} for label, (a, b) in spans.items()}
    )


def main() -> None:
    ensure_dirs()
    cfg = load_config()
    inp = build_inputs(cfg)
    print(f"daily obs {len(inp.daily)}, weekly obs {len(inp.panel)}, rolls {len(inp.rolls)}")
    facts = pd.DataFrame(
        {
            "In-sample 1985-2009": stylized.facts(100 * inp.rolled["logret"].loc[: cfg["sample"]["in_sample_end"]]),
            "Out-of-sample 2010-2024": stylized.facts(100 * inp.rolled["logret"].loc[cfg["sample"]["oos_start"] :]),
        }
    )
    acfs = stylized.acf_table(100 * inp.rolled["logret"].loc[: cfg["sample"]["in_sample_end"]])
    vol = volatility(inp, cfg)
    print("volatility done")
    var_res = var_analysis(inp, cfg)
    print("VAR done")
    bts = run_strategies(inp, cfg, var_res["forecast"], vol["sigma_ann"])
    summary = summarise(bts, cfg)
    risk = value_at_risk(inp, cfg, vol, {"benchmark": bts["benchmark"]["pos"], MAIN: bts[MAIN]["pos"]})
    robust = robustness(inp, cfg, vol, var_res)
    uncapped = run_strategies(inp, cfg, var_res["forecast"], vol["sigma_ann"], max_leverage=np.inf)
    print("robustness done")
    results = {
        "cfg": cfg,
        "inputs": vars(inp),
        "facts": facts,
        "acf": acfs,
        "vol": vol,
        "var": var_res,
        "backtests": bts,
        "summary": summary,
        "risk": risk,
        "stress": stress(bts),
        "crash_share": crash_share(bts, cfg),
        "subperiods": subperiods(bts),
        "robustness": robust,
        "checks": {
            "breakeven": cost_breakeven(bts, inp.daily, cfg),
            "weekdays": rebalancing_weekdays(inp, cfg, vol["sigma_ann"]),
            "placebo": placebo(inp, cfg, vol["sigma_ann"], bts_dates(var_res["forecast"], vol["sigma_ann"], inp.panel)),
            # returns and costs scale with exposure, so without the cap the target cannot change the Sharpe ratio
            "uncapped_sharpe_oos": metrics.sharpe(period(uncapped[MAIN], cfg["periods"]["oos"])["excess"]),
        },
        "multiple_testing": multiple_testing(bts, summary, robust, cfg),
    }
    with open(OUTPUT / "results.pkl", "wb") as handle:
        pickle.dump(results, handle)
    cols = ["sharpe", "ann_vol", "max_dd", "cagr"]
    headline = {name: s.loc[list(NAMES), cols].round(3).to_dict() for name, s in summary.items()}
    (OUTPUT / "headline.json").write_text(json.dumps(headline, indent=2), encoding="utf-8")
    print(json.dumps(headline["validation"], indent=1))


if __name__ == "__main__":
    main()
