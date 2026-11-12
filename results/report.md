# Event-driven backtester: results

Daily bars 2007-09-17 to 2026-10-30 from Yahoo Finance. Performance is measured from 2008-12-09, after the longest indicator has warmed up.

## 1. One strategy, seven sets of assumptions

Moving average crossover 50/200 on the Nifty 50, long or in cash.

|  | return / yr | vol / yr | Sharpe | max drawdown | round trips | commission paid, % of start capital |
|---|---|---|---|---|---|---|
| decide and trade at the same close, no costs | 5.2% | 12.9% | 0.46 | 41.9% | 12 | 0.0% |
| same close, 10 bp commission (the vectorised backtest) | 5.1% | 12.9% | 0.45 | 42.2% | 12 | 4.1% |
| next open, 10 bp commission | 5.0% | 12.9% | 0.45 | 42.6% | 12 | 4.1% |
| next open, 10 bp commission, 5 bp slippage | 5.0% | 12.9% | 0.44 | 42.8% | 12 | 4.0% |
| the same, whole units, capital of 10 lakh | 4.9% | 12.8% | 0.44 | 42.6% | 12 | 4.0% |
| the same, whole units, capital of 1 lakh | 4.9% | 12.5% | 0.44 | 41.5% | 12 | 3.9% |
| the same, cash earns 6% a year | 6.8% | 12.8% | 0.58 | 39.8% | 12 | 5.2% |
| buy and hold | 12.6% | 18.0% | 0.75 | 38.4% | 0 | 0.0% |

![assumptions](assumptions.png)

## 2. The engine against a vectorised backtest

The same strategy computed two ways: bar by bar in the engine, and as one array formula (position times return, minus cost times turnover). Whole history, fractional units, 10 bp.

| windows | trade at | return / yr, engine | vectorised | Sharpe, engine | vectorised | max dd, engine | vectorised |
|---|---|---|---|---|---|---|---|
| 50/200 | same close | 4.734% | 4.734% | 0.434 | 0.434 | 42.21% | 42.21% |
| 50/200 | next close | 4.993% | 4.993% | 0.452 | 0.452 | 39.10% | 39.10% |
| 20/100 | same close | 6.649% | 6.650% | 0.580 | 0.580 | 25.69% | 25.69% |
| 20/100 | next close | 5.767% | 5.768% | 0.512 | 0.512 | 33.28% | 33.27% |
| 5/20 | same close | 2.371% | 2.372% | 0.248 | 0.248 | 33.45% | 33.39% |
| 5/20 | next close | 1.225% | 1.224% | 0.159 | 0.159 | 34.31% | 34.31% |

## 3. Two more strategies

Costs here are 10 bp commission, 5 bp slippage and a 2% yearly fee on short positions.

|  | return / yr | vol / yr | Sharpe | max drawdown | round trips | commission paid, % of start capital |
|---|---|---|---|---|---|---|
| pairs, TCS and INFY, z-score on a 250-day window: same close, no costs | -0.3% | 14.9% | 0.05 | 68.6% | 87 | 0.0% |
| pairs, TCS and INFY, z-score on a 250-day window: next open, costs | -1.4% | 15.2% | -0.02 | 70.4% | 87 | 6.3% |
| momentum, best 2 of 4 stocks over 126 days, monthly: same close, no costs | 14.2% | 21.6% | 0.72 | 46.1% | 517 | 0.0% |
| momentum, best 2 of 4 stocks over 126 days, monthly: next open, costs | 13.7% | 21.6% | 0.70 | 46.7% | 436 | 38.3% |

## 4. The look-ahead check

Each strategy is run on the real data and on data whose bars after a cut date are replaced by made-up prices, at ten cut dates. Orders and equity before the cut must not change. 2012 to 2019, no costs.

| strategy | Sharpe in the backtest | check | what changed |
|---|---|---|---|
| moving average crossover | 0.68 | pass |  |
| pairs z-score | -0.13 | pass |  |
| momentum | 0.83 | pass |  |
| cheat: reads tomorrow's close | 10.27 | FAIL | orders before 2012-12-03 change when the future is replaced |
| cheat: z-score with the full-sample mean | 0.86 | FAIL | orders before 2012-12-03 change when the data is cut off there |

## 5. Speed

4,715 days of 4 symbols in 17 ms (283,449 bars a second) with the momentum strategy. The loop is plain Python; this is for daily strategies, not tick data.
