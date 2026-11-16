# Event-driven backtester

A backtesting engine that steps through history one bar at a time, with explicit rules
for when orders fill and what they cost, and a check that catches a strategy that sees
the future.

Results: [results/report.md](results/report.md)

## Why

My two earlier backtests ([ma-crossover-backtest](https://github.com/arun0786-co/ma-crossover-backtest),
[pairs-trading](https://github.com/arun0786-co/pairs-trading)) are vectorised: the whole
history is one array and the strategy is a formula over it. That's fast, and easy to get
wrong. Nothing stops a formula from using tomorrow's price, fills are assumed instead of
simulated, and each new strategy re-implements costs. This engine handles all of that once,
for any strategy.

## What it does

```python
from ebt.data import Bars
from ebt.engine import Engine, Costs, Order, Strategy

class Cross(Strategy):
    def on_bar(self, history, portfolio):
        c = history.close("NIFTY", 200)          # the last 200 closes, up to today
        if len(c) < 200:
            return []
        want = 1.0 if c[-50:].mean() > c.mean() else 0.0
        return [Order("NIFTY", target_weight=want)]

bars = Bars.from_csv("data/bars.csv", symbols=["NIFTY"])
result = Engine(bars, Cross(), fill="next_open", costs=Costs(commission_bps=10, slippage_bps=5)).run()
```

A strategy only gets a `History`, which hands out copies of the bars up to the current one.
There's no method that reaches a later date.

Execution is a setting. `fill="close"` trades at the price used for the decision (what
vectorised backtests assume), while `"next_open"` (the default) and `"next_close"` trade on
the following bar. There are market and limit orders, in shares or as a target weight of
equity. A limit order only fills if the next bar's range reaches the limit, and a gap through
the limit fills at the better open. Costs are commission in basis points with a minimum per
fill, slippage, interest on cash and a borrow fee on shorts, with whole shares by default.

The output has equity, cash and positions for every day, every fill, every order as placed,
and round trips matched first in first out.

## The look-ahead check

`ebt.lookahead.check(strategy_factory, bars)` runs the strategy on the real data and on
data whose bars after a cut date are replaced by made-up prices, at several cut dates. A
decision made before the cut must not change. It tests the whole path, so it also catches
leaks the `History` class cannot prevent, such as a strategy that was handed a full price
table when it was built.

| Strategy | Sharpe in the backtest | Check |
|---|---|---|
| Moving average crossover | 0.68 | pass |
| Pairs z-score | -0.13 | pass |
| Momentum | 0.83 | pass |
| Cheat: reads tomorrow's close | 10.27 | fail |
| Cheat: z-score using the full-sample mean | 0.86 | fail |

The last row is the reason the check exists. A Sharpe of 10 is obviously wrong. A Sharpe
of 0.86 looks like a decent strategy, and it is built on a number from the future.

## It agrees with the vectorised backtests

The 50/200 crossover on the Nifty in this engine gives 5.1% a year, Sharpe 0.45, maximum
drawdown 42.2% and 12 round trips from December 2008, the figures published in
ma-crossover-backtest. A test asserts this. Across three window pairs and two execution
rules the engine and an array formula agree to within 0.001% a year in return:

| Windows | Trade at | Return / yr, engine | Vectorised | Sharpe, engine | Vectorised |
|---|---|---|---|---|---|
| 50/200 | same close | 4.734% | 4.734% | 0.434 | 0.434 |
| 50/200 | next close | 4.993% | 4.993% | 0.452 | 0.452 |
| 20/100 | same close | 6.649% | 6.650% | 0.580 | 0.580 |
| 5/20 | next close | 1.225% | 1.224% | 0.159 | 0.159 |

## What realistic execution costs

Crossover 50/200 on the Nifty, December 2008 to October 2026:

| Assumptions | Return / yr | Sharpe | Max drawdown |
|---|---|---|---|
| Decide and trade at the same close, no costs | 5.2% | 0.46 | 41.9% |
| Same close, 10 bp commission | 5.1% | 0.45 | 42.2% |
| Next open, 10 bp commission, 5 bp slippage | 5.0% | 0.44 | 42.8% |
| The same, whole units, capital of 1 lakh | 4.9% | 0.44 | 41.5% |
| Buy and hold | 12.6% | 0.75 | 38.4% |

For a strategy that trades 12 times in 18 years, execution assumptions cost 0.3% a year.
For the pairs strategy, with 87 round trips, they turn -0.3% a year into -1.4%. The more
a strategy trades, the more the assumptions decide the result.

![assumptions](results/assumptions.png)

## Tests

35 tests:

- fills by hand for each execution rule, each cost, limit orders, short selling, missing bars
- cash and equity identities hold on every day of a multi-stock run
- buy and hold in the engine is exactly the asset
- the crossover matches the vectorised formula on six configurations
- the look-ahead check passes the three shipped strategies under all three execution
  rules and fails three planted cheats

## Run it

```
uv venv && uv pip install -e ".[dev,data]"
.venv/bin/python examples/fetch_data.py   # downloads data/bars.csv, 2007 to Oct 2026
.venv/bin/python -m ebt             # writes results/
.venv/bin/python -m pytest
```

The prices come from Yahoo Finance, which is for personal use, so they aren't in the repo.
Without them the engine tests still run and the tests on real prices are skipped.

## Limits

- Daily bars. The loop is plain Python (about 280,000 bars a second), fine for daily
  data and too slow for ticks.
- No margin model: cash can go negative and nothing stops it. No partial fills, no
  volume limits, no market impact beyond the fixed slippage.
- Limit orders use the bar's range, which cannot say whether the price was touched
  before or after another event inside the bar.
- Corporate actions are handled only through adjusted prices.
- The look-ahead check is a test at a set of cut dates. When it finds a leak, the leak is
  real. Passing at ten dates is strong evidence, but it doesn't prove there's no leak at
  some other date.
- Yahoo revises adjusted prices after dividends and splits, so a later download can move
  the numbers in `results/` slightly.
