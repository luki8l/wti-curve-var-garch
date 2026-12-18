"""Tables, figures and number macros for the LaTeX report and factsheet.

    python -m wti.report      # reads output/results.pkl written by wti.analysis

Every number quoted in the report text is defined in reports/tables/numbers.tex,
and every further number on the factsheet in reports/tables/fs_numbers.tex, so the
prose cannot drift from the code output.
"""

from __future__ import annotations

import os
import pickle

import matplotlib

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")  # byte-identical PDFs on every rebuild
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wti import metrics  # noqa: E402
from wti.analysis import STRESS_WINDOWS, period  # noqa: E402
from wti.backtest import Costs  # noqa: E402
from wti.paths import FIGURES, OUTPUT, TABLES, ensure_dirs  # noqa: E402
from wti.strategies import MAIN, NAMES  # noqa: E402

# categorical slots validated for CVD separation (light surface); benchmark in neutral grey
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GREY, INK, INK2, GRID, SHADE = "#8a8984", "#0b0b0b", "#52514e", "#e4e3df", "#f1f0ec"
COLORS = {"benchmark": GREY, "long_vol": AQUA, "var_vol": ORANGE, MAIN: BLUE, "carry": YELLOW, "var": ORANGE}
FULL = 6.77  # text width in inches (A4, 1.9 cm margins = 17.2 cm)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 7.5,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.labelsize": 7,
        "axes.labelcolor": INK2,
        "axes.edgecolor": INK2,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.1,
        "legend.frameon": False,
        "legend.fontsize": 6.5,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Inter",
        "mathtext.it": "Inter:italic",
        "mathtext.bf": "Inter:semibold",
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


# ----------------------------------------------------------------------------- formatting
def num(x: float, digits: int = 2) -> str:
    x = 0.0 if round(x, digits) == 0 else x  # no "-0.00"
    return f"{x:.{digits}f}".replace("-", "\\textminus ")


def pct(x: float, digits: int = 1) -> str:
    x = 0.0 if round(100 * x, digits) == 0 else x
    return f"{100 * x:.{digits}f}\\%".replace("-", "\\textminus ")


def pval(x: float) -> str:
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def write(name: str, body: str) -> None:
    (TABLES / name).write_text(body.strip() + "\n", encoding="utf-8")


def tabular(columns: str, header: list[str], rows: list[list[str]], midrules: tuple[int, ...] = ()) -> str:
    lines = [f"\\begin{{tabular}}{{{columns}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, row in enumerate(rows):
        if i in midrules:
            lines.append("\\midrule")
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- tables
def table_facts(R: dict) -> None:
    f = R["facts"]
    is_, oos = f.columns
    rows = [
        (
            "Absence of autocorrelation",
            "$\\rho_1(r)$; Ljung--Box(10) $p$",
            lambda c: f"{num(f.at['acf1_r', c], 3)}; {pval(f.at['ljung_box10_p', c])}",
            "constant mean",
        ),
        (
            "Heavy tails",
            "excess kurtosis; Jarque--Bera $p$",
            lambda c: f"{num(f.at['kurt_daily', c], 1)}; {pval(f.at['jarque_bera_p', c])}",
            "Student-$t$ errors",
        ),
        ("Gain/loss asymmetry", "skewness", lambda c: num(f.at["skew", c]), "tail risk in ES"),
        (
            "Aggregational Gaussianity",
            "excess kurtosis, weekly / monthly",
            lambda c: f"{num(f.at['kurt_weekly', c], 1)} / {num(f.at['kurt_monthly', c], 1)}",
            "weekly VAR",
        ),
        (
            "Volatility clustering",
            "$\\rho_1(|r|)$; ARCH-LM(10) $p$",
            lambda c: f"{num(f.at['acf1_abs', c])}; {pval(f.at['arch_lm10_p', c])}",
            "GARCH sizing",
        ),
        (
            "Slow decay of $|r|$ autocorrelation",
            "$\\rho_{50}(|r|)$ / $\\rho_{100}(|r|)$",
            lambda c: f"{num(f.at['acf50_abs', c])} / {num(f.at['acf100_abs', c])}",
            "persistence near 1",
        ),
        (
            "Conditional heavy tails",
            "excess kurtosis of GARCH-N residuals",
            lambda c: num(f.at["kurt_std_resid", c], 1),
            "$t$ beyond GARCH",
        ),
        ("Leverage effect", "corr$(r_t, |r_{t+1}|)$", lambda c: num(f.at["leverage_corr", c], 3), "asymmetric term"),
    ]
    body = tabular(
        "@{}llllll@{}",
        ["Stylized fact (Cont 2001)", "Statistic", "1985--2009", "2010--2024", "Model consequence"],
        [[a, b, g(is_), g(oos), d] for a, b, g, d in rows],
    )
    write("tab_facts.tex", body.replace("{@{}llllll@{}}", "{@{}llrrl@{}}"))


def tname(name: str) -> str:
    """Model names with an italic t, as in the text (EGARCH-$t$)."""
    return name.replace("skewt", "skew-$t$").replace("-t", "-$t$")


def table_vol(R: dict) -> None:
    specs, ev = R["vol"]["specs"], R["vol"]["eval"]
    rows_a = []
    for name, row in specs.iterrows():
        gamma = "" if np.isnan(row["gamma"]) else f"{num(row['gamma'], 3)} ({num(row['gamma_t'], 1)})"
        nu = "" if np.isnan(row["nu"]) else num(row["nu"], 1)
        rows_a.append([tname(name), f"{row['bic']:,.0f}".replace(",", "{,}"), num(row["persistence"], 3), gamma, nu])
    body_a = tabular("@{}lrrrr@{}", ["Model", "BIC", "Persistence", "$\\gamma$ ($t$)", "$\\nu$"], rows_a)
    main = R["cfg"]["garch"]["spec"]
    rows_b = []
    for name in ev["oos"].index:
        cells = [tname(name)]
        for p in ("validation", "oos"):
            e = ev[p].loc[name]
            cells.append(num(e["qlike"], 3))
            cells.append("--" if name == main else f"{num(e['dm_t'], 1)} [{pval(e['dm_pvalue'])}]")
        rows_b.append(cells)
    body_b = tabular(
        "@{}lrrrr@{}",
        ["1-day forecast", "QLIKE", "DM $t$ [$p$]", "QLIKE", "DM $t$ [$p$]"],
        rows_b,
    ).replace(
        "\\toprule\n",
        "\\toprule\n & \\multicolumn{2}{c}{Validation 1996--2009} & \\multicolumn{2}{c}{2010--2024} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\n",
    )
    write("tab_vol_specs.tex", body_a)
    write("tab_vol_eval.tex", body_b)


def table_var(R: dict) -> None:
    V = R["var"]
    g, pt, reg, fe = V["granger_is"], V["passthrough"], V["regimes"], V["forecast_eval"]
    rows = [
        ["Granger: inventory $\\to r$ (HC3 Wald, $p$)", pval(g.at["inv", "pvalue"]), ""],
        ["Granger: slope $\\to r$", pval(g.at["slope", "pvalue"]), ""],
        ["Granger: all lags $\\to r$", pval(g.at["all", "pvalue"]), ""],
        ["Slope pass-through $\\sum_i b_i$ (s.e.)", f"{num(pt['sum'], 4)} ({num(pt['se'], 4)})", ""],
        ["\\quad $H_0$: 0 / $H_0$: 1/52 (full carry), $p$", f"{pval(pt['p_zero'])} / {pval(pt['p_null'])}", ""],
        [
            "Next-week return, backwardation (\\% p.a., $t$)",
            f"{num(reg.at['backwardation', 'ann'], 1)} ({num(reg.at['backwardation', 't'], 1)})",
            "",
        ],
        [
            "Next-week return, contango (\\% p.a., $t$)",
            f"{num(reg.at['contango', 'ann'], 1)} ({num(reg.at['contango', 't'], 1)})",
            "",
        ],
        [
            "\\quad Difference, backwardation $-$ contango ($t$)",
            f"{num(reg.at['difference', 'ann'], 1)} ({num(reg.at['difference', 't'], 1)})",
            "",
        ],
        ["Out-of-sample $R^2$ vs historical mean", pct(fe.at["validation", "oos_r2"]), pct(fe.at["oos", "oos_r2"])],
        ["Clark--West $p$ (one-sided)", pval(fe.at["validation", "cw_pvalue"]), pval(fe.at["oos", "cw_pvalue"])],
        [
            "Directional hit rate; Pesaran--Timmermann $p$",
            f"{pct(fe.at['validation', 'hit_rate'])}; {pval(fe.at['validation', 'pt_pvalue'])}",
            f"{pct(fe.at['oos', 'hit_rate'])}; {pval(fe.at['oos', 'pt_pvalue'])}",
        ],
    ]
    body = tabular(
        "@{}lrr@{}",
        [f"VAR({R['cfg']['var']['lags']}) evidence", "Design sample", "2010--2024"],
        rows,
        midrules=(8,),
    )
    write("tab_var.tex", body)


DESIGN_GROUPS = ("Signal", "Rebalancing", "Target volatility", "Leverage cap", "Volatility model")

PERF_COLS = [
    ("sharpe", "Sharpe", lambda x: num(x)),
    ("ann_return", "Mean", lambda x: pct(x)),
    ("ann_vol", "Vol", lambda x: pct(x, 0)),
    ("cagr", "CAGR", lambda x: pct(x)),
    ("max_dd", "MaxDD", lambda x: pct(x, 0)),
    ("skew", "Skew", lambda x: num(x)),
    ("hit_rate_w", "Hit", lambda x: pct(x, 0)),
    ("alpha_ann", "$\\alpha$ p.a.", lambda x: "" if np.isnan(x) else pct(x)),
    ("alpha_t", "$t(\\alpha)$", lambda x: "" if np.isnan(x) else num(x, 1)),
    ("beta", "$\\beta$", lambda x: "" if np.isnan(x) else num(x)),
    ("turnover", "Turnover", lambda x: f"{x:.0f}$\\times$"),
]


def table_performance(R: dict) -> None:
    rows, rules = [], []
    for p, label in (("validation", "Validation 1996--2009"), ("oos", "Out-of-sample 2010--2024")):
        rules.append(len(rows))
        rows.append([f"\\multicolumn{{{len(PERF_COLS) + 1}}}{{@{{}}l}}{{\\textit{{{label}}}}}"])
        s = R["summary"][p]
        for name in NAMES:
            cells = [NAMES[name] if name != MAIN else f"\\textbf{{{NAMES[name]}}}"]
            cells += [fmt(s.at[name, key]) for key, _, fmt in PERF_COLS]
            rows.append(cells)
    spec = "@{}l" + "r" * len(PERF_COLS) + "@{}"
    body = tabular(spec, ["Strategy"] + [h for _, h, _ in PERF_COLS], rows, midrules=(rules[1],))
    write("tab_performance.tex", body)


def table_risk(R: dict) -> None:
    risk = R["risk"]
    rows = []
    for name in ("benchmark", MAIN):
        for alpha in (0.01, 0.05):
            r = risk[name].loc[("oos", alpha)]
            rows.append(
                [
                    NAMES[name].split(" (")[0],
                    f"{alpha:.0%}".replace("%", "\\%"),
                    f"{int(r['hits'])} / {int(r['n']):,}".replace(",", "{,}"),
                    pct(r["hit_rate"], 2),
                    pval(r["kupiec_pvalue"]),
                    pval(r["christoffersen_pvalue"]),
                ]
            )
    write(
        "tab_var_backtest.tex",
        tabular(
            "@{}llrrrr@{}",
            ["Position", "$\\alpha$", "Hits / days", "Hit rate", "Kupiec $p$", "Christoffersen $p$"],
            rows,
        ),
    )
    st = R["stress"]
    short = {
        "Asian crisis": "Asian crisis 1997--98",
        "GFC collapse": "GFC, 2008 H2",
        "OPEC price war": "OPEC price war 2014--16",
        "COVID, negative front month": "COVID, Jan--Apr 2020",
        "Russia-Ukraine spike": "Russia--Ukraine 2022",
    }
    rows = []
    for label in STRESS_WINDOWS:
        r = st.loc[label]
        rows.append(
            [
                short[label],
                pct(r["benchmark_ret"], 0),
                pct(r["long_vol_ret"], 0),
                pct(r[f"{MAIN}_ret"], 0),
                pct(r[f"{MAIN}_mdd"], 0),
            ]
        )
    write("tab_stress.tex", tabular("@{}lrrrr@{}", ["Episode", "Bench.", "Long v.t.", "Carry v.t.", "Carry DD"], rows))


def table_robustness(R: dict) -> None:
    rb = R["robustness"]
    rows, rules, last = [], [], None
    for i, r in rb.iterrows():
        if r["group"] != last and i > 0:
            rules.append(len(rows))
        last = r["group"]
        variant = (
            r["variant"]
            .replace("%", "\\%")
            .replace("|slope| <", "$|s| <$")
            .replace("EGARCH-t", "EGARCH-$t$")
            .replace("Without inv", "Without inventory")
            .replace("1x", "1$\\times$")
            .replace("3x", "3$\\times$")
        )
        rows.append(
            [
                r["group"] if (i == 0 or rb.at[i - 1, "group"] != r["group"]) else "",
                variant,
                num(r["sharpe_val"]),
                num(r["sharpe_oos"]),
                pct(r["maxdd_oos"], 0),
                f"{r['turnover_oos']:.0f}",
            ]
        )
    write(
        "tab_robustness.tex",
        tabular(
            "@{}llrrrr@{}",
            ["Dimension", "Variant", "Sharpe val.", "Sharpe OOS", "MaxDD OOS", "Turnover OOS"],
            rows,
            midrules=tuple(rules),
        ),
    )


def table_checks(R: dict) -> None:
    wd, be, pl = R["checks"]["weekdays"], R["checks"]["breakeven"], R["checks"]["placebo"]
    others = wd.drop("Fri")["sharpe_oos"]
    rows = [
        [
            f"Sharpe, rebalancing Mon--Thu (Fri: {num(wd.at['Fri', 'sharpe_oos'])})",
            f"{num(min(others))}--{num(max(others))}",
        ],
        ["Slippage at which the Sharpe ratio is 0", f"{be['ticks_zero']:.0f} ticks/side"],
        [f"Placebo signals with Sharpe $\\geq$ {num(pl['actual'])}", pct(pl["p_value"], 0)],
    ]
    write("tab_checks.tex", tabular("@{}lr@{}", ["Out-of-sample check", "Result"], rows))


def table_params(R: dict) -> None:
    c = R["cfg"]
    rows = [
        ["Instrument", "NYMEX WTI futures (CL), 2nd nearby, rolled on front-month expiry"],
        [
            "Signal",
            f"sign of annualised log slope ln(C{c['futures']['slope_near']}/C{c['futures']['slope_far']}),"
            " +1 backwardation, $-$1 contango",
        ],
        [
            "Sizing",
            f"target volatility {pct(c['sizing']['target_vol'], 0)}, EGARCH(1,1)-$t$ 1-day forecast,"
            f" cap {c['sizing']['max_leverage']:.0f}$\\times$ capital",
        ],
        ["Rebalancing", "weekly, last trading day of the week; executed at next settlement"],
        [
            "Costs",
            f"{c['execution']['slippage_ticks']:.0f} tick (0.01 USD/bbl) slippage +"
            f" {c['execution']['commission_per_bbl']:.4f} USD/bbl fees per side; rolls charged both legs",
        ],
        [
            "Volatility model",
            f"{tname(c['garch']['spec'])}, expanding window, refit every {c['garch']['refit_every']} trading days",
        ],
        ["VAR", f"VAR({c['var']['lags']}) in (inventory, slope, return), expanding window, refit weekly"],
        [
            "Inventory input",
            f"weekly log change minus {c['inventory']['seasonal_years']}-year same-week mean;"
            f" usable {c['inventory']['release_lag_days']} days after week end",
        ],
        ["Samples", "design 1985--2009 (validation 1996--2009); out-of-sample 2010-01--2024-04"],
    ]
    write("tab_params.tex", tabular("@{}p{0.2\\textwidth}p{0.76\\textwidth}@{}", ["Item", "Setting"], rows))


def table_data(R: dict) -> None:
    man = R["inputs"]["manifest"]
    rows = []
    for name, entry in man.items():
        escaped = name.replace("_", "\\_")
        rows.append(
            [f"\\texttt{{{escaped}}}", entry["description"].replace("%", "\\%"), f"\\texttt{{{entry['sha256'][:12]}}}"]
        )
    write(
        "tab_data.tex",
        tabular("@{}p{0.27\\textwidth}p{0.5\\textwidth}l@{}", ["File", "Content", "SHA-256 (first 12)"], rows),
    )


# ----------------------------------------------------------------------------- factsheet
FS_RIGHT = 4.65  # width of the factsheet's right column in inches (0.635 x 186 mm, see factsheet.tex)
# trailing windows of the performance table: macro suffix, months back (0 = year to date), annualised
FS_WINDOWS = [
    ("OneM", 1, False),
    ("ThreeM", 3, False),
    ("Ytd", 0, False),
    ("OneY", 12, False),
    ("ThreeY", 36, True),
    ("FiveY", 60, True),
    ("TenY", 120, True),
]
FS_LABEL = {MAIN: "Strategy (carry signal, vol-targeted)", "benchmark": "Benchmark (long WTI, 1\u00d7)"}
FS_STRESS = {"Opec": "OPEC price war", "Covid": "COVID, negative front month", "Russia": "Russia-Ukraine spike"}


def day(d: pd.Timestamp, month: str = "%b") -> str:
    return f"{d.day} {d.strftime(month)} {d.year}"


def fs_index(R: dict, name: str) -> pd.Series:
    """Out-of-sample total-return index of a backtest: 100 at the close before the first out-of-sample day."""
    bt = R["backtests"][name]
    x = period(bt, R["cfg"]["periods"]["oos"])["total"]
    base = bt.index[bt.index < x.index[0]][-1]
    return pd.concat([pd.Series([100.0], index=[base]), 100.0 * metrics.wealth(x)])


def trailing(index: pd.Series, start: pd.Timestamp, annualise: bool) -> float:
    """Return from the close on or before `start` to the last close, annualised over calendar days if asked."""
    before = index.loc[:start]
    growth = index.iloc[-1] / before.iloc[-1]
    if not annualise:
        return float(growth - 1.0)
    return float(growth ** (365.25 / (index.index[-1] - before.index[-1]).days) - 1.0)


def factsheet_numbers(R: dict) -> None:
    """Every number on the factsheet that the report does not already define, as \\NFs... macros."""
    s, cfg, inp = R["summary"]["oos"], R["cfg"], R["inputs"]
    m, b = s.loc[MAIN], s.loc["benchmark"]
    idx = {name: fs_index(R, name) for name in ("benchmark", MAIN)}
    end = idx[MAIN].index[-1]
    oos0 = pd.Timestamp(cfg["periods"]["oos"][0])
    curve, slope = inp["curve"].loc[:end], inp["slope_daily"].loc[:end]
    pos = R["backtests"][MAIN]["pos"].loc[:end]
    year_ago = end - pd.DateOffset(weeks=52)
    ex = cfg["execution"]
    costs = Costs(slippage_ticks=ex["slippage_ticks"], commission=ex["commission_per_bbl"])
    slip_share = costs.slippage_ticks * costs.tick / (costs.slippage_ticks * costs.tick + costs.commission)

    def since(x: pd.Series) -> pd.Timestamp:
        """First day of the current run of equal signs."""
        sign = np.sign(x)
        return sign.index[sign != sign.shift()][-1]

    def pair(key: str, fmt) -> tuple[str, str]:
        return fmt(m[key]), fmt(b[key])

    n = {
        "FsAsOf": day(end, "%B"),
        "FsAsOfShort": day(end),
        "FsBaseDate": day(idx[MAIN].index[0]),
        "FsOosStart": oos0.strftime("%m/%Y"),
        "FsOosEnd": end.strftime("%m/%Y"),
        "FsDesign": f"{inp['daily'].index[0].year}--{pd.Timestamp(cfg['sample']['in_sample_end']).year}",
        "FsValid": "--".join(str(pd.Timestamp(x).year) for x in cfg["periods"]["validation"]),
        "FsCandidates": str(len(NAMES)),
        "FsTicks": f"{ex['slippage_ticks']:.0f} tick" + ("" if ex["slippage_ticks"] == 1 else "s"),
        "FsFee": f"{ex['commission_per_bbl']:.4f}",
        "FsIndexMain": f"{idx[MAIN].iloc[-1]:.1f}",
        "FsIndexBench": f"{idx['benchmark'].iloc[-1]:.1f}",
        "FsIndexLo": f"{idx[MAIN].loc[year_ago:].min():.1f}",
        "FsIndexHi": f"{idx[MAIN].loc[year_ago:].max():.1f}",
        # prices and position on the last day of the sample
        "FsCOne": f"{curve['c1'].iloc[-1]:.2f}",
        "FsCTwo": f"{curve['c2'].iloc[-1]:.2f}",
        "FsCFour": f"{curve['c4'].iloc[-1]:.2f}",
        "FsCTwoLo": f"{curve['c2'].loc[year_ago:].min():.2f}",
        "FsCTwoHi": f"{curve['c2'].loc[year_ago:].max():.2f}",
        "FsSlope": ("+" if slope.iloc[-1] > 0 else "") + pct(slope.iloc[-1]),
        "FsCurve": "backwardation" if slope.iloc[-1] > 0 else "contango",
        "FsCurveSince": day(since(slope)),
        "FsPosition": "Long" if pos.iloc[-1] > 0 else "Short",
        "FsPosLev": num(abs(pos.iloc[-1])),
        "FsPosSince": day(since(pos)),
        # sizing and leverage, out of sample
        "FsGrossMain": num(m["gross_exposure"]),
        "FsAtCap": pct((period(pos, cfg["periods"]["oos"]).abs() >= cfg["sizing"]["max_leverage"] - 1e-9).mean(), 0),
        "FsCalmarBench": num(b["calmar"]) if b["cagr"] > 0 else "neg.",
        "FsCalmarMain": num(m["calmar"]),
        "FsBetaMain": num(m["beta"]),
        "FsAlphaMain": pct(m["alpha_ann"]),
        "FsNetMain": num(m["net_exposure"]),
        "FsLongMain": pct(m["time_long"], 0),
        "FsLongBench": pct(b["time_long"], 0),
    }
    for key, tag, fmt in (
        ("cagr", "Cagr", pct),
        ("ann_vol", "Vol", pct),
        ("sharpe", "Sharpe", num),
        ("max_dd", "Mdd", pct),
        ("skew", "Skew", num),
        ("kurt", "Kurt", lambda x: num(x, 1)),
        ("var99", "Var", pct),
        ("es99", "Es", pct),
        ("hit_rate_w", "Hit", pct),
        ("avg_win_w", "Win", pct),
        ("avg_loss_w", "Loss", pct),
        ("turnover", "Turn", lambda x: f"{x:.0f}"),
        ("cost_drag", "Cost", lambda x: pct(x, 2)),
    ):
        n[f"Fs{tag}Main"], n[f"Fs{tag}Bench"] = pair(key, fmt)
    n["FsSlipMain"], n["FsSlipBench"] = pct(slip_share * m["cost_drag"], 2), pct(slip_share * b["cost_drag"], 2)
    # trailing returns; "since inception" is the CAGR of the summary table
    for name, tag in ((MAIN, "Main"), ("benchmark", "Bench")):
        for suffix, months, annualise in FS_WINDOWS:
            start = pd.Timestamp(end.year - 1, 12, 31) if months == 0 else end - pd.DateOffset(months=months)
            n[f"FsPerf{tag}{suffix}"] = num(100 * trailing(idx[name], start, annualise), 1)
        n[f"FsPerf{tag}Incep"] = num(100 * s.at[name, "cagr"], 1)
    # stress episodes inside the out-of-sample period (excess returns, as in tab_stress.tex)
    for tag, label in FS_STRESS.items():
        n[f"FsStress{tag}Main"] = pct(R["stress"].at[label, f"{MAIN}_ret"], 0)
        n[f"FsStress{tag}Bench"] = pct(R["stress"].at[label, "benchmark_ret"], 0)
    lines = [f"\\newcommand{{\\N{k}}}{{{v}}}" for k, v in n.items()]
    write("fs_numbers.tex", "% generated by wti.report (factsheet_numbers) - do not edit\n" + "\n".join(lines))


# ----------------------------------------------------------------------------- figures
def end_label(ax, series: pd.Series, text: str, color: str, dy: float = 0.0) -> None:
    ax.annotate(
        text,
        (series.index[-1], series.iloc[-1]),
        xytext=(4, dy),
        textcoords="offset points",
        color=INK2,
        fontsize=7,
        va="center",
    )
    ax.plot(series.index[-1], series.iloc[-1], "o", ms=2.5, color=color)


def fig_performance(R: dict) -> None:
    bts, cfg = R["backtests"], R["cfg"]
    start = pd.Timestamp(cfg["periods"]["validation"][0])
    oos0, oos1 = (pd.Timestamp(x) for x in cfg["periods"]["oos"])
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(FULL, 2.1), sharex=True, gridspec_kw={"height_ratios": [2.6, 1]}, layout="constrained"
    )
    for name in ["benchmark", "long_vol", "var_vol", MAIN]:
        w = metrics.wealth(bts[name].loc[start:, "total"])
        ax.plot(
            w.index,
            w,
            color=COLORS[name],
            lw=1.7 if name == MAIN else 1.0,
            zorder=3 if name == MAIN else 2,
            label=NAMES[name],
        )
    ax.set_yscale("log")
    ticks = [4.0**k for k in range(-2, 4)]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"1/{int(1 / t)}" if t < 1 else f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(0.02, 90)
    ax.set_ylabel("Growth of 1, total return (log)")
    for a in (ax, ax2):
        a.axvspan(oos0, oos1, color=SHADE, zorder=0, lw=0)
    ax.text(start + pd.Timedelta(days=60), 55, "Validation 1996\u20132009", color=INK2, fontsize=6.5, va="center")
    ax.text(
        oos0 + pd.Timedelta(days=60),
        55,
        "Out-of-sample 2010\u20132024",
        color=INK2,
        fontsize=6.5,
        va="center",
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=4, handlelength=1.8, columnspacing=1.4)
    for name in ("benchmark", MAIN):
        dd = metrics.drawdown(bts[name].loc[start:, "total"])
        ax2.fill_between(dd.index, dd, 0, color=COLORS[name], alpha=0.35 if name == MAIN else 0.25, lw=0)
        ax2.plot(dd.index, dd, color=COLORS[name], lw=0.7)
    ax2.set_ylabel("Drawdown")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax2.set_ylim(-1, 0.02)
    ax2.set_yticks([-1.0, -0.5, 0.0])
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(start, oos1 + pd.Timedelta(days=30))
    fig.savefig(FIGURES / "fig_performance.pdf")
    plt.close(fig)


def fig_evidence(R: dict) -> None:
    """Stylized facts, volatility forecast and VAR impulse responses."""
    acf, vol, V = R["acf"], R["vol"], R["var"]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 2.8))
    ax = axes[0, 0]
    lags = acf.index[1:]
    ax.bar(lags, acf["r"].iloc[1:], color=GREY, width=0.8, label="$r_t$")
    ax.plot(lags, acf["abs_r"].iloc[1:], color=BLUE, lw=1.1, label="$|r_t|$")
    ax.axhline(0, color=INK2, lw=0.5)
    n = R["inputs"]["rolled"].loc[: R["cfg"]["sample"]["in_sample_end"]].shape[0]
    ax.axhspan(-1.96 / np.sqrt(n), 1.96 / np.sqrt(n), color=SHADE, lw=0)
    ax.set_title("(a) ACF of $r$ and $|r|$, 1985\u20132009")
    ax.set_xlabel("Lag (days)")
    ax.set_ylim(-0.05, 0.3)
    ax.legend(loc="upper right", ncols=2, handlelength=1.2, columnspacing=0.8)

    ax = axes[0, 1]
    sigma = vol["sigma_ann"].loc["2007-05-10":]
    ovx = R["inputs"]["ovx"]
    weekly = (
        pd.concat([sigma.rename("garch"), (ovx / 100).rename("ovx")], axis=1, join="inner").resample("W-FRI").last()
    )
    ax.plot(weekly.index, weekly["ovx"], color=GREY, lw=0.8, label="OVX")
    ax.plot(weekly.index, weekly["garch"], color=BLUE, lw=0.9, label=R["cfg"]["garch"]["spec"].replace("-t", "-$t$"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("(b) EGARCH-$t$ vs implied volatility")
    ax.legend(loc="upper left", handlelength=1.2)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(0, 2.05)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])

    ax = axes[0, 2]
    pos = R["backtests"][MAIN]["pos"].loc[R["cfg"]["periods"]["validation"][0] :]
    weekly_pos = pos.resample("W-FRI").last()
    ax.fill_between(
        weekly_pos.index,
        weekly_pos,
        0,
        where=weekly_pos > 0,
        color=BLUE,
        alpha=0.55,
        lw=0,
        label="long",
    )
    ax.fill_between(
        weekly_pos.index, weekly_pos, 0, where=weekly_pos < 0, color=ORANGE, alpha=0.55, lw=0, label="short"
    )
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_title("(c) Exposure, multiple of capital")
    ax.legend(loc="upper left", ncols=2, handlelength=1.0, columnspacing=0.8, borderaxespad=0.1)
    ax.xaxis.set_major_locator(mdates.YearLocator(6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(-2.3, 3.6)
    ax.set_yticks([-2, -1, 0, 1, 2])

    irf, boot = V["irf"]["cholesky"], V["irf_boot"]["cholesky"]
    h = np.arange(irf.shape[0])
    panels = [
        (axes[1, 0], 1, 0, False, "(d) Slope after an inventory shock", "pp p.a."),
        (axes[1, 1], 2, 0, True, "(e) Cum. return after inventory shock", "%"),
        (axes[1, 2], 2, 1, True, "(f) Cum. return after a slope shock", "%"),
    ]
    for ax, i, j, cum, title, unit in panels:
        point, draws = irf[:, i, j], boot[:, :, i, j]
        if cum:
            point, draws = np.cumsum(point), np.cumsum(draws, axis=1)
        lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)
        ax.fill_between(h, lo, hi, color=BLUE, alpha=0.18, lw=0, label=f"90% {BOOT_LABEL[V['bootstrap']['method']]}")
        ax.plot(h, point, color=BLUE, lw=1.2, marker="o", ms=2.2, label="point estimate")
        ax.axhline(0, color=INK2, lw=0.5)
        ax.set_title(title)
        ax.set_xticks([0, 4, 8, 12])
        ax.set_xlabel("Weeks after a one-s.d. shock")
        ax.set_ylabel(unit)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.tight_layout(h_pad=1.2, w_pad=1.0, rect=(0, 0.05, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncols=2, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(FIGURES / "fig_evidence.pdf")
    plt.close(fig)


BOOT_LABEL = {"block": "moving-block bootstrap", "wild": "wild bootstrap"}

ROBUST_LABEL = {
    "Target volatility": "Target volatility {}",
    "Leverage cap": "Leverage cap {}",
    "Execution lag": "Execution lag {}",
    "Slippage": "Slippage {}",
    "Rebalancing": "{} rebalancing",
}


def robust_label(group: str, variant: str) -> str:
    if variant.startswith("EWMA"):
        return "EWMA volatility (0.94)"
    if group == "Leverage cap":
        variant = variant.replace("x", "\u00d7")
    return ROBUST_LABEL.get(group, "{}").format(variant)


def fig_girf(R: dict) -> None:
    V = R["var"]
    irf, boot = V["irf"]["generalized"], V["irf_boot"]["generalized"]
    h = np.arange(irf.shape[0])
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.75))
    panels = [
        (axes[0], 1, 0, False, "(a) Slope after an inventory shock", "pp p.a."),
        (axes[1], 2, 0, True, "(b) Cum. return after inventory shock", "%"),
        (axes[2], 2, 1, True, "(c) Cum. return after a slope shock", "%"),
    ]
    for ax, i, j, cum, title, unit in panels:
        point, draws = irf[:, i, j], boot[:, :, i, j]
        if cum:
            point, draws = np.cumsum(point), np.cumsum(draws, axis=1)
        lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)
        ax.fill_between(h, lo, hi, color=BLUE, alpha=0.18, lw=0)
        ax.plot(h, point, color=BLUE, lw=1.2, marker="o", ms=2.2)
        ax.axhline(0, color=INK2, lw=0.5)
        ax.set_title(title)
        ax.set_xticks([0, 4, 8, 12])
        ax.set_xlabel("Weeks after a one-s.d. shock")
        ax.set_ylabel(unit)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIGURES / "fig_girf.pdf")
    plt.close(fig)


def fig_robustness(R: dict) -> None:
    rb = R["robustness"]
    rb = rb[rb["strategy"] == MAIN].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(3.39, 2.45), layout="constrained")
    y = np.arange(len(rb))
    ax.scatter(rb["sharpe_val"], y, s=14, facecolors="white", edgecolors=BLUE, lw=0.9, label="Validation", zorder=3)
    ax.scatter(rb["sharpe_oos"], y, s=14, color=BLUE, label="Out-of-sample", zorder=3)
    for yi, (a, b) in enumerate(zip(rb["sharpe_val"], rb["sharpe_oos"], strict=True)):
        ax.plot([a, b], [yi, yi], color=GRID, lw=1.0, zorder=1)
    base = rb.loc[rb["group"] == "Baseline"].iloc[0]
    ax.axvline(base["sharpe_oos"], color=BLUE, lw=0.6, ls=":", label="Selected, OOS")
    bench = R["summary"]["oos"].at["benchmark", "sharpe"]
    ax.axvline(bench, color=GREY, lw=0.8, label="Benchmark, OOS")
    ax.set_yticks(y)
    ax.set_yticklabels([robust_label(g, v) for g, v in zip(rb["group"], rb["variant"], strict=True)], fontsize=6.5)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Sharpe ratio")
    ax.set_xlim(-0.05, 1.0)
    ax.set_ylim(-0.6, len(rb) - 0.4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncols=2, handletextpad=0.4, columnspacing=1.0)
    fig.savefig(FIGURES / "fig_robustness.pdf")
    plt.close(fig)


def fig_inputs(R: dict) -> None:
    panel = R["inputs"]["panel"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.8), sharex=True)
    ax = axes[0]
    s = panel["slope"]
    ax.fill_between(s.index, s, 0, where=s > 0, color=BLUE, alpha=0.6, lw=0, label="backwardation")
    ax.fill_between(s.index, s, 0, where=s <= 0, color=ORANGE, alpha=0.6, lw=0, label="contango")
    ax.axvline(pd.Timestamp("2010-01-01"), color=INK2, lw=0.6, ls=":")
    ax.set_title("(a) Slope 6 ln(C2/C4), % p.a., weekly")
    ax.set_ylim(-60, 75)
    ax.legend(loc="upper left", ncols=2, borderaxespad=0.1, handlelength=1.0)
    ax = axes[1]
    inv = panel["inv"].rolling(13).mean()
    ax.plot(inv.index, inv, color=BLUE, lw=0.8)
    ax.axhline(0, color=INK2, lw=0.5)
    ax.axvline(pd.Timestamp("2010-01-01"), color=INK2, lw=0.6, ls=":")
    ax.set_title("(b) Abnormal inventory change, %, 13-week mean")
    for a in axes:
        a.xaxis.set_major_locator(mdates.YearLocator(6))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIGURES / "fig_inputs.pdf")
    plt.close(fig)


def fig_rolling(R: dict) -> None:
    bts = R["backtests"]
    fig, ax = plt.subplots(figsize=(FULL, 1.7), layout="constrained")
    for name in ("benchmark", MAIN):
        x = bts[name]["excess"].loc["1996":]
        roll = x.rolling(252).mean() / x.rolling(252).std() * np.sqrt(252)
        ax.plot(roll.index, roll, color=COLORS[name], lw=1.3 if name == MAIN else 0.9, label=NAMES[name])
    ax.axhline(0, color=INK2, lw=0.5)
    ax.axvspan(pd.Timestamp("2010-01-01"), pd.Timestamp("2024-04-05"), color=SHADE, zorder=0, lw=0)
    ax.set_ylabel("Sharpe ratio, 252 days")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2)
    ax.set_xlim(pd.Timestamp("1996-01-01"), pd.Timestamp("2024-06-30"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(FIGURES / "fig_rolling_sharpe.pdf")
    plt.close(fig)


def minus(text: str) -> str:
    """Typographic minus for labels drawn as plain text (tick labels already use one)."""
    return text.replace("-", "\u2212")


def fig_factsheet(R: dict) -> None:
    """Factsheet charts, drawn at their printed width so that 6-pt labels stay 6 pt on the page."""
    idx = {name: fs_index(R, name) for name in ("benchmark", MAIN)}
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(FS_RIGHT, 2.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1], "hspace": 0.12}
    )
    for name in ("benchmark", MAIN):
        w = idx[name]
        ax.plot(w.index, w, color=COLORS[name], lw=1.2 if name == MAIN else 0.9, label=FS_LABEL[name])
        end_label(ax, w, f"{w.iloc[-1]:.1f}", COLORS[name])
        dd = w / w.cummax() - 1.0
        ax2.fill_between(dd.index, dd, 0, color=COLORS[name], alpha=0.3 if name == MAIN else 0.2, lw=0)
        ax2.plot(dd.index, dd, color=COLORS[name], lw=0.6)
    ax.axhline(100, color=INK2, lw=0.5)
    ax.set_ylabel(f"Index, {day(idx[MAIN].index[0])} = 100")
    ax.set_ylim(0, None)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", fontsize=6.5)
    ax2.set_ylabel("Drawdown")
    ax2.set_ylim(-1.0, 0.05)
    ax2.set_yticks([-1.0, -0.5, 0.0])
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(idx[MAIN].index[0], idx[MAIN].index[-1] + pd.Timedelta(days=330))
    for a in (ax, ax2):
        a.tick_params(labelsize=6)
        a.yaxis.label.set_size(6.5)
    fig.savefig(FIGURES / "fs_cumulative.pdf")
    plt.close(fig)

    years = sorted(set(idx[MAIN].index.year[1:]))
    annual = {n: [w.loc[str(y)].iloc[-1] / w.loc[: str(y - 1)].iloc[-1] - 1 for y in years] for n, w in idx.items()}
    fig, ax = plt.subplots(figsize=(FS_RIGHT, 1.3))
    x = np.arange(len(years))
    ax.bar(x - 0.2, annual["benchmark"], width=0.38, color=GREY, label="Benchmark")
    ax.bar(x + 0.2, annual[MAIN], width=0.38, color=BLUE, label="Strategy")
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])  # the partial last year is named in the factsheet heading
    ax.set_axisbelow(True)
    ax.set_xlim(-0.6, len(years) - 0.4)
    ax.tick_params(axis="x", length=0, labelsize=6)
    ax.tick_params(axis="y", labelsize=6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(-0.75, 1.0)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1],
        labels[::-1],
        loc="upper left",
        ncols=2,
        fontsize=6.5,
        handlelength=1.0,
        columnspacing=1.2,
        borderaxespad=0.1,
    )
    fig.savefig(FIGURES / "fs_annual.pdf")
    plt.close(fig)


def fig_heatmap(R: dict) -> None:
    """Monthly total returns of the strategy, out-of-sample, as a diverging heatmap."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    w = fs_index(R, MAIN)
    month_end = w.groupby([w.index.year, w.index.month]).last()
    table = (month_end / month_end.shift() - 1).iloc[1:].unstack()
    year_end = w.groupby(w.index.year).last()
    yearly = (year_end / year_end.shift() - 1).iloc[1:]
    cmap = LinearSegmentedColormap.from_list("div", ["#d03b3b", "#f0efec", "#2a78d6"])
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-0.25, vmax=0.25)
    fig, ax = plt.subplots(figsize=(FS_RIGHT, 2.05))
    values = table.to_numpy(dtype=float)
    ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v):
            label = "0" if abs(100 * v) < 0.5 else minus(f"{100 * v:.0f}")
            ax.text(j, i, label, ha="center", va="center", fontsize=5.5, color="white" if abs(v) > 0.15 else INK)
    for i, y in enumerate(table.index):
        ax.text(
            12.2,
            i,
            minus(f"{100 * yearly.loc[y]:.0f}"),
            ha="center",
            va="center",
            fontsize=5.8,
            color=INK,
            fontweight="semibold",
        )
    ax.set_xticks(list(range(12)) + [12.2])
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Year"])
    ax.get_xticklabels()[-1].set_fontweight("semibold")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(table.index)))
    ax.set_yticklabels([str(y) for y in table.index])
    ax.tick_params(length=0, labelsize=6, pad=2)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(-0.5, 12.75)
    fig.savefig(FIGURES / "fs_heatmap.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- numbers
def numbers(R: dict) -> None:
    S, cfg = R["summary"], R["cfg"]
    V, vol, mt, inp = R["var"], R["vol"], R["multiple_testing"], R["inputs"]
    diag = inp["roll_diag"]
    informative = diag[diag["info"] > 0.1]
    irf, boot = V["irf"]["cholesky"], V["irf_boot"]["cholesky"]
    drift = np.cumsum(boot[:, :, 2, 1], axis=1)[:, -1] - boot[:, 0, 2, 1]
    order = V["order"]
    rb = R["robustness"]
    carry_rows = rb[(rb["strategy"] == MAIN) & (rb["group"] != "Baseline")]
    ck = R["checks"]
    weekly_sigma = vol["sigma_ann"].reindex(inp["panel"].index)
    cap_vol = cfg["sizing"]["target_vol"] / cfg["sizing"]["max_leverage"]  # forecast vol below which the cap binds
    boot_oos = mt["bootstrap_oos"]
    sub = R["subperiods"]
    specs = vol["specs"]
    main_spec = cfg["garch"]["spec"]
    risk_b, risk_m = R["risk"]["benchmark"], R["risk"][MAIN]
    st = R["stress"]
    # bands (5%, 95%) of the configured IRF bootstrap
    band = lambda x: np.quantile(x, [0.05, 0.95])  # noqa: E731
    cum_ret_inv = np.cumsum(boot[:, :, 2, 0], axis=1)
    slope_inv_lo0, slope_inv_hi0 = band(boot[:, 0, 1, 0])
    slope_inv_lo12, slope_inv_hi12 = band(boot[:, -1, 1, 0])
    ret_inv_lo0, ret_inv_hi0 = band(cum_ret_inv[:, 0])
    ret_inv_lo1, ret_inv_hi1 = band(cum_ret_inv[:, 1])
    ret_inv_lo12, ret_inv_hi12 = band(cum_ret_inv[:, -1])
    ret_inv_excl = [h for h in range(cum_ret_inv.shape[1]) if band(cum_ret_inv[:, h])[1] < 0]
    girf = V["irf"]["generalized"]
    runner_up = specs["bic"].drop(main_spec).idxmin()
    ur, reg = V["unit_root"], V["regimes"]
    cs = R["crash_share"]
    gd = vol["diagnostics"]
    n = {
        "NDaily": f"{len(inp['daily']):,}".replace(",", "{,}"),
        "NWeekly": f"{len(inp['panel']):,}".replace(",", "{,}"),
        "NRolls": str(len(inp["rolls"])),
        "RollAgree": pct((informative["score"] < 0).mean(), 0),
        "RollAgreeN": str(len(informative)),
        "RollBefore": pct((informative["score_day_before"] < 0).mean(), 0),
        "RollAfter": pct((informative["score_day_after"] < 0).mean(), 0),
        "KurtDaily": num(R["facts"].iloc[:, 0]["kurt_daily"], 1),
        "KurtMonthly": num(R["facts"].iloc[:, 0]["kurt_monthly"], 1),
        "KurtResid": num(R["facts"].iloc[:, 0]["kurt_std_resid"], 1),
        "AcfAbsHundred": num(R["facts"].iloc[:, 0]["acf100_abs"]),
        "GarchSpec": main_spec,
        "GarchPersist": num(specs.at[main_spec, "persistence"], 3),
        "GarchNu": num(specs.at[main_spec, "nu"], 1),
        "GarchGammaT": num(specs.at[main_spec, "gamma_t"], 1),
        "GarchBicGain": f"{specs.at[runner_up, 'bic'] - specs.at[main_spec, 'bic']:.0f}",
        "GarchRunnerUp": runner_up.replace("-t", "-$t$"),
        "GarchLbZ": pval(gd["lb10_p_z"]),
        "GarchLbZsq": pval(gd["lb10_p_z2"]),
        "GarchHalfLife": f"{gd['half_life_days']:.0f}",
        "NIncomplete": str(inp["n_incomplete"]),
        "SlopeClipN": str(int((inp["panel"]["slope"] < -60).sum())),
        "SlopeMin": num(inp["panel"]["slope"].min(), 0),
        "AdfSlope": num(ur.at["slope", "adf_stat"]),
        "AdfCritOne": num(ur.at["slope", "adf_crit1"]),
        "AdfMaxOther": num(ur.loc[["inv", "r"], "adf_stat"].max(), 1),
        "KpssSlope": num(ur.at["slope", "kpss_stat"]),
        "KpssCritFive": num(ur.at["slope", "kpss_crit5"]),
        "KpssMaxOther": num(ur.loc[["inv", "r"], "kpss_stat"].max()),
        "SlopeRhoOne": num(ur.at["slope", "rho1"]),
        "RegDiffAnn": num(reg.at["difference", "ann"], 1),
        "RegDiffT": num(reg.at["difference", "t"], 1),
        "RegDiffP": pval(reg.at["difference", "p"]),
        "SlopeSdIs": num(V["slope_sd"], 1),
        "IrfSlopeInvShareSd": pct(abs(irf[0, 1, 0]) / V["slope_sd"], 0),
        "IrfSlopeInvImpactAbs": num(abs(irf[0, 1, 0])),
        "IrfSlopeInvTwelveAbs": num(abs(irf[-1, 1, 0])),
        "IrfRetInvImpactAbs": num(abs(irf[0, 2, 0])),
        "IrfRetInvTwelveAbs": num(abs(np.cumsum(irf[:, 2, 0])[-1])),
        "IrfSlopeInvLo": num(slope_inv_lo0),
        "IrfSlopeInvHi": num(slope_inv_hi0),
        "IrfSlopeInvTwelveLo": num(slope_inv_lo12),
        "IrfSlopeInvTwelveHi": num(slope_inv_hi12),
        "IrfRetInvLo": num(ret_inv_lo0),
        "IrfRetInvHi": num(ret_inv_hi0),
        "IrfRetInvOneLo": num(ret_inv_lo1),
        "IrfRetInvOneHi": num(ret_inv_hi1),
        "IrfRetInvTwelveLo": num(ret_inv_lo12),
        "IrfRetInvTwelveHi": num(ret_inv_hi12),
        "IrfRetInvSigWeeks": str(len(ret_inv_excl)),
        "GirfRetSlopeImpact": num(girf[0, 2, 1]),
        "BootMethod": V["bootstrap"]["method"],
        "BootBlock": str(V["bootstrap"]["block_length"]),
        "CrashDays": pct(cs["share_days"], 0),
        "CrashShareSum": pct(cs["share_excess_sum"], 0),
        "CrashShareLog": pct(cs["share_excess_log"], 0),
        "OutsideSharpeMain": num(cs["sharpe_outside_main"]),
        "OutsideSharpeBench": num(cs["sharpe_outside_bench"]),
        "DmEwmaP": pval(vol["eval"]["oos"].at["EWMA", "dm_pvalue"]),
        "DmRollP": pval(vol["eval"]["oos"].at["Rolling 63d", "dm_pvalue"]),
        "DmNormalP": pval(vol["eval"]["oos"].at["GARCH-N", "dm_pvalue"]),
        "OvxCorr": num(vol["ovx_corr"]),
        "VarLags": str(cfg["var"]["lags"]),
        "BicLags": str(int(order["bic"].idxmin())),
        "AicLags": str(int(order["aic"].idxmin())),
        "LbSlopeOne": pval(V["order_fits"].at[1, "lb12_p_slope"]),
        "LbMinFour": num(V["order_fits"].loc[4, ["lb12_p_inv", "lb12_p_slope", "lb12_p_r"]].min()),
        "GrangerAllP": pval(V["granger_is"].at["all", "pvalue"]),
        "GrangerSlopeP": pval(V["granger_is"].at["slope", "pvalue"]),
        "PassSum": num(V["passthrough"]["sum"], 4),
        "PassZeroP": pval(V["passthrough"]["p_zero"]),
        "PassFullP": pval(V["passthrough"]["p_null"]),
        "BackAnn": num(V["regimes"].at["backwardation", "ann"], 1),
        "BackT": num(V["regimes"].at["backwardation", "t"], 1),
        "ContAnn": num(V["regimes"].at["contango", "ann"], 1),
        "ContT": num(V["regimes"].at["contango", "t"], 1),
        "IrfSlopeInvImpact": num(irf[0, 1, 0]),
        "IrfSlopeInvTwelve": num(irf[-1, 1, 0]),
        "IrfRetInvImpact": num(irf[0, 2, 0]),
        "IrfRetInvTwelve": num(np.cumsum(irf[:, 2, 0])[-1]),
        "IrfRetSlopeImpact": num(irf[0, 2, 1]),
        "IrfRetSlopeTwelve": num(np.cumsum(irf[:, 2, 1])[-1]),
        "IrfDrift": num(np.cumsum(irf[:, 2, 1])[-1] - irf[0, 2, 1]),
        "IrfDriftLo": num(np.quantile(drift, 0.05)),
        "IrfDriftHi": num(np.quantile(drift, 0.95)),
        "SlopeSd": num(np.sqrt(V["sigma"][1, 1]), 1),
        "WeeklyVolIs": num(inp["panel"].loc[: cfg["sample"]["in_sample_end"], "r"].std(), 1),
        "CarryWeekIs": num(inp["panel"].loc[: cfg["sample"]["in_sample_end"], "slope"].abs().mean() / 52, 2),
        "BenchVolIs": pct(inp["rolled"].loc[: cfg["sample"]["in_sample_end"], "ret"].std() * np.sqrt(252), 1),
        "OosRtwoVal": pct(V["forecast_eval"].at["validation", "oos_r2"]),
        "OosRtwoOos": pct(V["forecast_eval"].at["oos", "oos_r2"]),
        "CwPOos": pval(V["forecast_eval"].at["oos", "cw_pvalue"]),
        "VarShareLong": pct(V["forecast_eval"].at["oos", "share_long"], 0),
        "NTrials": str(mt["dsr_validation"]["n_trials"]),
        "DsrHurdle": num(mt["dsr_validation"]["hurdle_sharpe_ann"]),
        "Dsr": pct(mt["dsr_validation"]["dsr"], 0),
        "TargetVol": pct(cfg["sizing"]["target_vol"], 0),
        "MaxLev": f"{cfg['sizing']['max_leverage']:.0f}",
        "FreezeCommit": "b8eb287",
        "HolmMain": pval(mt["holm_oos"][MAIN]),
        "PsrMainP": pval(mt["pvalues_oos"][MAIN]),
        "BootLo": num(boot_oos["sharpe_ci90"][0]),
        "BootHi": num(boot_oos["sharpe_ci90"][1]),
        "BootP": pval(boot_oos["p_sharpe_le0"]),
        "BootDiff": num(boot_oos["diff"]),
        "BootDiffLo": num(boot_oos["diff_ci90"][0]),
        "BootDiffHi": num(boot_oos["diff_ci90"][1]),
        "BootDiffP": pval(boot_oos["p_diff_le0"]),
        "SubOne": num(sub.at[MAIN, "2010-2014"]),
        "SubTwo": num(sub.at[MAIN, "2015-2019"]),
        "SubThree": num(sub.at[MAIN, "2020-2024"]),
        "RobMin": num(carry_rows["sharpe_oos"].min()),
        "RobMax": num(carry_rows["sharpe_oos"].max()),
        "RobN": str(len(carry_rows)),
        "RobFiveTicks": num(rb.loc[rb["variant"] == "5 ticks per side", "sharpe_oos"].iloc[0]),
        "RobLongFlat": num(rb.loc[rb["variant"] == "Long/flat (no shorts)", "sharpe_oos"].iloc[0]),
        "RobLongFlatDd": pct(rb.loc[rb["variant"] == "Long/flat (no shorts)", "maxdd_oos"].iloc[0], 0),
        "RobMonthly": num(rb.loc[rb["variant"] == "Monthly", "sharpe_oos"].iloc[0]),
        "RobBand": num(rb.loc[rb["variant"].str.startswith("Neutral"), "sharpe_oos"].iloc[0]),
        "BreakEvenTicks": f"{ck['breakeven']['ticks_zero']:.0f}",
        "BreakEvenBench": f"{ck['breakeven']['ticks_bench']:.0f}",
        "PlaceboP": pct(ck["placebo"]["p_value"], 0),
        "PlaceboDraws": f"{ck['placebo']['draws']:,}".replace(",", "{,}"),
        "PlaceboLong": pct(ck["placebo"]["share_long"], 0),
        "PlaceboSpell": f"{ck['placebo']['mean_spell_weeks']:.0f}",
        "UncappedSharpe": num(ck["uncapped_sharpe_oos"]),
        "CapBindOos": pct((period(weekly_sigma, cfg["periods"]["oos"]) < cap_vol).mean(), 0),
        "RobTwoThree": num(rb.loc[rb["variant"] == "Slope from C2/C3", "sharpe_oos"].iloc[0]),
        "VarHitBench": pct(risk_b.loc[("oos", 0.01), "hit_rate"], 2),
        "VarKupBench": pval(risk_b.loc[("oos", 0.01), "kupiec_pvalue"]),
        "VarHitMain": pct(risk_m.loc[("oos", 0.01), "hit_rate"], 2),
        "VarKupMain": pval(risk_m.loc[("oos", 0.01), "kupiec_pvalue"]),
        "VarHitsBench": f"{int(risk_b.loc[('oos', 0.01), 'hits'])}",
        "VarDaysBench": f"{int(risk_b.loc[('oos', 0.01), 'n']):,}".replace(",", "{,}"),
        "SkewOos": num(R["facts"].iloc[:, 1]["skew"], 1),
        "StressCovid": pct(st.at["COVID, negative front month", f"{MAIN}_ret"], 0),
        "StressCovidBench": pct(st.at["COVID, negative front month", "benchmark_ret"], 0),
        "StressOpec": pct(st.at["OPEC price war", f"{MAIN}_ret"], 0),
        "StressOpecBench": pct(st.at["OPEC price war", "benchmark_ret"], 0),
        "StressRussia": pct(st.at["Russia-Ukraine spike", f"{MAIN}_ret"], 0),
    }
    # H1 size: share of the slope's 12-week forecast-error variance due to inventory shocks (Cholesky)
    fe, fe_b = (irf**2).sum(axis=0), (boot**2).sum(axis=1)
    n["FevdSlopeInv"] = pct(fe[1, 0] / fe[1].sum(), 0)
    n["FevdSlopeInvLo"], n["FevdSlopeInvHi"] = (pct(q, 1) for q in band(fe_b[:, 1, 0] / fe_b[:, 1].sum(axis=1)))
    # H3: range of calendar-year realised volatility out of sample (full years), with and without targeting
    for name, key in (("carry", "Carry"), (MAIN, "Main")):
        x = period(R["backtests"][name], cfg["periods"]["oos"])["excess"]
        by_year = x.groupby(x.index.year)
        yv = (by_year.std() * np.sqrt(252))[by_year.size() >= 200]  # full calendar years only
        n[f"YearVol{key}Lo"], n[f"YearVol{key}Hi"] = pct(yv.min(), 0), pct(yv.max(), 0)
    # out-of-sample attribution: roll yield (gap C1/C2 at each roll) vs price change of the generic C2
    price_chg = (inp["curve"]["c2"] / inp["curve"]["c2"].shift(1) - 1).reindex(inp["rolled"].index)
    roll = inp["rolled"]["ret"] - price_chg  # non-zero only on roll days: C1_t/C2_{t-1} - C2_t/C2_{t-1}
    for name, key in (("benchmark", "Bench"), (MAIN, "Main")):
        b = period(R["backtests"][name], cfg["periods"]["oos"])
        held = R["backtests"][name]["pos"].shift(1).reindex(b.index)
        earned = (held * roll.reindex(b.index)).sum() / (len(b) / 252)
        n[f"Roll{key}"] = pct(earned if key == "Main" else -earned)  # the benchmark's figure is a loss
        n[f"Gross{key}"] = pct(b["gross"].sum() / (len(b) / 252))
    # H3 mechanism: exposure and carry's result by terciles of the volatility forecast, out of sample
    oos = cfg["periods"]["oos"]
    sig = vol["sigma_ann"].shift(1)  # forecast for day t, made at the close of t-1
    main_oos, carry_oos = period(R["backtests"][MAIN], oos), period(R["backtests"]["carry"], oos)
    terc = pd.qcut(sig.reindex(main_oos.index), 3, labels=["low", "mid", "high"])
    lev = main_oos["pos"].shift(1).abs().groupby(terc, observed=True).mean()
    n["TercLevLow"], n["TercLevHigh"] = num(lev["low"]), num(lev["high"])
    n["TercCarryHigh"] = num(metrics.sharpe(carry_oos["excess"][terc == "high"]))
    # the deepest out-of-sample drawdown: its window and what the benchmark did meanwhile
    wealth = metrics.wealth(main_oos["total"])
    trough = metrics.drawdown(main_oos["total"]).idxmin()
    peak = wealth.loc[:trough].idxmax()
    inside = period(R["backtests"]["benchmark"], oos)["excess"].loc[peak:trough].iloc[1:]
    n["MddPeak"], n["MddTrough"] = f"{peak:%B %Y}", f"{trough:%B %Y}"
    n["MddBenchRet"] = pct((1 + inside).prod() - 1, 0)
    # search control: alternative design settings that beat the frozen configuration on validation
    base_val = rb.loc[(rb["group"] == "Baseline") & (rb["strategy"] == MAIN), "sharpe_val"].iloc[0]
    design = carry_rows[carry_rows["group"].isin(DESIGN_GROUPS)]
    n["RobDesignN"], n["RobBeatVal"] = str(len(design)), str(int((design["sharpe_val"] > base_val).sum()))
    best = design.loc[design["sharpe_val"].idxmax()]
    n["RobValBest"], n["RobValBestOos"], n["RobValBestName"] = (
        num(best["sharpe_val"]),
        num(best["sharpe_oos"]),
        best["variant"].lower(),
    )
    # rounded first: target 20% and cap 3x are the same strategy (the cap never binds), a tie that float noise breaks
    ranks = design[["sharpe_val", "sharpe_oos"]].round(6)
    n["RobRankCorr"] = num(ranks["sharpe_val"].corr(ranks["sharpe_oos"], method="spearman"))
    # annualisation with 252 days against the observed number of returns a year (gap days are dropped)
    for p, tag in (("validation", "Val"), ("oos", "Oos")):
        x = period(R["backtests"][MAIN], cfg["periods"][p])
        per_year = len(x) / ((x.index[-1] - x.index[0]).days / 365.25)
        n[f"ObsPerYear{tag}"] = f"{per_year:.0f}"
        n[f"AnnBias{tag}"] = pct(np.sqrt(252 / per_year) - 1, 1 if tag == "Oos" else 0)
        n[f"AnnBiasMean{tag}"] = pct(252 / per_year - 1, 0)
    # why the second contract: the C1/C2 spread is far more volatile in the five days before expiry (design sample)
    curve = inp["curve"].loc[: cfg["sample"]["in_sample_end"]]
    first_after = curve.index.get_indexer(pd.DatetimeIndex(inp["rolls"]).intersection(curve.index))
    near = np.zeros(len(curve), dtype=bool)
    for i in first_after[first_after > 0]:
        near[max(0, i - 5) : i] = True
    spread = np.log(curve["c1"] / curve["c2"]).diff()
    spread.iloc[first_after] = np.nan  # label switch on the first day after an expiry
    n["ExpiryVolRatio"] = num(spread[near].std() / spread[~near].std(), 1)
    # econometric diagnostics quoted in Section 3 and Appendix D
    facts_is = R["facts"].iloc[:, 0]
    n["AcfOneR"] = num(facts_is["acf1_r"], 3)
    n["LbRobustP"] = pval(facts_is["ar10_hc3_p"])
    n["VarMaxRoot"] = num(1 / V["diagnostics"]["min_root_modulus"])
    n["PortmMaxP"] = pval(V["order_fits"]["portmanteau_pvalue"].max())
    n["LbSlopeThree"] = pval(V["order_fits"].at[3, "lb12_p_slope"])
    n["ArchLmMaxP"] = pval(max(V["diagnostics"][f"archlm4_p_{c}"] for c in ("inv", "slope", "r")))
    n["IrfEightSigWeeks"] = str(V["irf8_slope_inv_sig_weeks"])
    for p, tag in (("validation", "Val"), ("oos", "Oos")):
        s = S[p]
        for name, key in (
            ("benchmark", "Bench"),
            ("long_vol", "LongVol"),
            ("var", "Var"),
            ("var_vol", "VarVol"),
            ("carry", "Carry"),
            (MAIN, "Main"),
        ):
            n[f"{tag}Sharpe{key}"] = num(s.at[name, "sharpe"])
        m = s.loc[MAIN]
        n[f"{tag}CagrMain"] = pct(m["cagr"])
        n[f"{tag}VolMain"] = pct(m["ann_vol"], 0)
        n[f"{tag}MddMain"] = pct(m["max_dd"], 0)
        n[f"{tag}MddBench"] = pct(s.at["benchmark", "max_dd"], 0)
        n[f"{tag}CagrBench"] = pct(s.at["benchmark", "cagr"])
        n[f"{tag}AlphaMain"] = pct(m["alpha_ann"])
        n[f"{tag}AlphaT"] = num(m["alpha_t"], 1)
        n[f"{tag}BetaMain"] = num(m["beta"])
        n[f"{tag}TurnMain"] = f"{m['turnover']:.0f}"
        n[f"{tag}CostMain"] = pct(m["cost_drag"], 2)
        n[f"{tag}LongMain"] = pct(m["time_long"], 0)
        n[f"{tag}SharpeSe"] = num(m["sharpe_se"])
        n[f"{tag}EsMain"] = pct(m["es99"])
        n[f"{tag}EsBench"] = pct(s.at["benchmark", "es99"])
        n[f"{tag}SkewBench"] = num(s.at["benchmark", "skew"])
        n[f"{tag}MeanMain"] = pct(m["ann_return"])
        n[f"{tag}MeanBench"] = pct(s.at["benchmark", "ann_return"])
    lines = [f"\\newcommand{{\\N{k}}}{{{v}}}" for k, v in n.items()]
    write("numbers.tex", "% generated by wti.report - do not edit\n" + "\n".join(lines))


def main() -> None:
    ensure_dirs()
    with open(OUTPUT / "results.pkl", "rb") as handle:
        R = pickle.load(handle)
    for build in (
        table_facts,
        table_vol,
        table_var,
        table_performance,
        table_risk,
        table_robustness,
        table_checks,
        table_params,
        table_data,
        fig_performance,
        fig_evidence,
        fig_girf,
        fig_robustness,
        fig_inputs,
        fig_rolling,
        fig_factsheet,
        fig_heatmap,
        factsheet_numbers,
        numbers,
    ):
        build(R)
    print(f"tables -> {TABLES}\nfigures -> {FIGURES}")


if __name__ == "__main__":
    main()
