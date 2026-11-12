"""Run the examples on data/bars.csv and write results/report.md with figures."""

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import lookahead
from .data import Bars
from .engine import Costs, Engine, Order, Strategy
from .metrics import round_trips, summary, trade_stats
from .strategies import BuyAndHold, Momentum, MovingAverageCross, PairsZScore

ACCENT, DARK, GREY, LIGHT = "#b3261e", "#222222", "#8a8a8a", "#d9d9d9"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "text.color": DARK, "axes.labelcolor": DARK,
                     "axes.edgecolor": DARK, "xtick.color": DARK, "ytick.color": DARK, "axes.titlesize": 9})


class PeeksAtTomorrow(Strategy):
    """Deliberately wrong: reads tomorrow's close from a table it kept. Used to show what the check catches."""

    def __init__(self, bars, symbol):
        self.symbol, self.close = symbol, bars.f["close"][:, bars.col[symbol]]

    def on_bar(self, history, portfolio):
        t = history.index
        if t + 1 >= len(self.close):
            return []
        return [Order(self.symbol, target_weight=1.0 if self.close[t + 1] > self.close[t] else 0.0)]


class FullSampleZScore(Strategy):
    """Deliberately wrong in a quieter way: buys when the price is below its full-sample mean."""

    def __init__(self, bars, symbol):
        c = bars.f["close"][:, bars.col[symbol]]
        self.symbol, self.mean = symbol, np.nanmean(c)

    def on_bar(self, history, portfolio):
        return [Order(self.symbol, target_weight=1.0 if history.last(self.symbol) < self.mean else 0.0)]


def row(name, r, start=None):
    eq = r.equity if start is None else r.equity.loc[start:]
    m = summary(eq)
    t = trade_stats(round_trips(r.fills))
    return [name, f"{m['cagr']:.1%}", f"{m['vol']:.1%}", f"{m['sharpe']:.2f}", f"{m['max_drawdown']:.1%}", str(t["trades"]),
            f"{r.fills.commission.sum() / r.equity.iloc[0]:.1%}"]


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


HEAD = ["", "return / yr", "vol / yr", "Sharpe", "max drawdown", "round trips", "commission paid, % of start capital"]


def run(data="data/bars.csv", out_dir="results", log=print):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    nifty = Bars.from_csv(data, symbols=["NIFTY"])
    stocks = Bars.from_csv(data, symbols=["TCS", "INFY", "RELIANCE", "HDFCBANK"])
    pair = Bars.from_csv(data, symbols=["TCS", "INFY"])
    start = "2008-12-09"
    md = ["# Event-driven backtester: results", "",
          f"Daily bars {nifty.dates[0].date()} to {nifty.dates[-1].date()} from Yahoo Finance. "
          f"Performance is measured from {start}, after the longest indicator has warmed up.", ""]

    # 1. what execution assumptions do to one strategy
    cross = lambda: MovingAverageCross("NIFTY", 50, 200)
    cases = [
        ("decide and trade at the same close, no costs", dict(fill="close", fractional=True)),
        ("same close, 10 bp commission (the vectorised backtest)", dict(fill="close", fractional=True, costs=Costs(commission_bps=10))),
        ("next open, 10 bp commission", dict(fill="next_open", fractional=True, costs=Costs(commission_bps=10))),
        ("next open, 10 bp commission, 5 bp slippage", dict(fill="next_open", fractional=True, costs=Costs(commission_bps=10, slippage_bps=5))),
        ("the same, whole units, capital of 10 lakh", dict(fill="next_open", cash=1_000_000, costs=Costs(commission_bps=10, slippage_bps=5))),
        ("the same, whole units, capital of 1 lakh", dict(fill="next_open", cash=100_000, costs=Costs(commission_bps=10, slippage_bps=5))),
        ("the same, cash earns 6% a year", dict(fill="next_open", cash=1_000_000, costs=Costs(commission_bps=10, slippage_bps=5, cash_rate=0.06))),
    ]
    rows, curves = [], {}
    for name, kw in cases:
        r = Engine(nifty, cross(), **kw).run()
        rows.append(row(name, r, start))
        curves[name] = r.equity.loc[start:] / r.equity.loc[start:].iloc[0]
    bh = Engine(nifty, BuyAndHold("NIFTY"), fill="close", fractional=True).run()
    rows.append(row("buy and hold", bh, start))
    md += ["## 1. One strategy, seven sets of assumptions", "",
           "Moving average crossover 50/200 on the Nifty 50, long or in cash.", "", table(HEAD, rows), ""]
    fig, ax = plt.subplots(figsize=(8, 3))
    b = bh.equity.loc[start:]
    ax.plot(b.index, b / b.iloc[0], color=LIGHT, lw=1, label="buy and hold")
    ax.plot(curves[cases[0][0]], color=GREY, lw=1, label="same close, no costs")
    ax.plot(curves[cases[5][0]], color=DARK, lw=1, label="next open, costs, whole units, 1 lakh")
    ax.plot(curves[cases[3][0]], color=ACCENT, lw=1.2, label="next open, costs")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_title("growth of 1, crossover 50/200 on the Nifty 50", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "assumptions.png")
    plt.close(fig)
    md += ["![assumptions](assumptions.png)", ""]

    # 2. agreement with the vectorised calculation
    close = pd.Series(nifty.f["close"][:, 0], nifty.dates)
    rows = []
    for fast, slow in ((50, 200), (20, 100), (5, 20)):
        for fill, lag in (("close", 1), ("next_close", 2)):
            ret = close.pct_change().fillna(0.0)
            pos = (close.rolling(fast).mean() > close.rolling(slow).mean()).astype(float).shift(lag).fillna(0.0)
            vec = pos * ret - 0.001 * pos.diff().abs().fillna(pos.abs())
            r = Engine(nifty, MovingAverageCross("NIFTY", fast, slow), fill=fill, fractional=True, costs=Costs(commission_bps=10)).run()
            a, v = summary(r.equity), summary((1 + vec).cumprod())
            rows.append([f"{fast}/{slow}", "same close" if lag == 1 else "next close", f"{a['cagr']:.3%}", f"{v['cagr']:.3%}",
                         f"{a['sharpe']:.3f}", f"{v['sharpe']:.3f}", f"{a['max_drawdown']:.2%}", f"{v['max_drawdown']:.2%}"])
    md += ["## 2. The engine against a vectorised backtest", "",
           "The same strategy computed two ways: bar by bar in the engine, and as one array formula "
           "(position times return, minus cost times turnover). Whole history, fractional units, 10 bp.", "",
           table(["windows", "trade at", "return / yr, engine", "vectorised", "Sharpe, engine", "vectorised", "max dd, engine", "vectorised"], rows), ""]

    # 3. other strategies
    real = dict(fill="next_open", costs=Costs(commission_bps=10, slippage_bps=5, borrow_rate=0.02))
    ideal = dict(fill="close", fractional=True)
    rows = []
    for name, bars, make in (("pairs, TCS and INFY, z-score on a 250-day window", pair, lambda: PairsZScore("TCS", "INFY")),
                             ("momentum, best 2 of 4 stocks over 126 days, monthly", stocks, lambda: Momentum(126, 21, 2))):
        rows.append(row(name + ": same close, no costs", Engine(bars, make(), **ideal).run(), start))
        rows.append(row(name + ": next open, costs", Engine(bars, make(), **real).run(), start))
    md += ["## 3. Two more strategies", "",
           "Costs here are 10 bp commission, 5 bp slippage and a 2% yearly fee on short positions.", "", table(HEAD, rows), ""]

    # 4. the look-ahead check
    sample = Bars.from_csv(data, symbols=["NIFTY", "TCS", "INFY", "RELIANCE", "HDFCBANK"], start="2012-01-01", end="2019-12-31")
    subjects = [("moving average crossover", lambda b: MovingAverageCross("NIFTY", 50, 200)),
                ("pairs z-score", lambda b: PairsZScore("TCS", "INFY")),
                ("momentum", lambda b: Momentum(126, 21, 2)),
                ("cheat: reads tomorrow's close", lambda b: PeeksAtTomorrow(b, "NIFTY")),
                ("cheat: z-score with the full-sample mean", lambda b: FullSampleZScore(b, "NIFTY"))]
    rows = []
    for name, make in subjects:
        rep = lookahead.check(make, sample, cuts=10, fill="close", fractional=True)
        r = Engine(sample, make(sample), fill="close", fractional=True).run()
        rows.append([name, f"{summary(r.equity)['sharpe']:.2f}", "pass" if rep.ok else "FAIL", rep.first_failure or ""])
    md += ["## 4. The look-ahead check", "",
           "Each strategy is run on the real data and on data whose bars after a cut date are replaced by made-up prices, "
           "at ten cut dates. Orders and equity before the cut must not change. 2012 to 2019, no costs.", "",
           table(["strategy", "Sharpe in the backtest", "check", "what changed"], rows), ""]

    # 5. speed
    t0 = time.perf_counter()
    Engine(stocks, Momentum(126, 21, 2)).run()
    dt = time.perf_counter() - t0
    md += ["## 5. Speed", "", f"{len(stocks):,} days of 4 symbols in {dt * 1000:.0f} ms ({len(stocks) / dt:,.0f} bars a second) "
           "with the momentum strategy. The loop is plain Python; this is for daily strategies, not tick data.", ""]
    (out / "report.md").write_text("\n".join(md))
    log(f"wrote {out}/report.md")


if __name__ == "__main__":
    run(*sys.argv[1:3])
