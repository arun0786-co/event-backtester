"""The engine against independent vectorised calculations of the same strategies."""

import numpy as np
import pandas as pd
import pytest

from ebt.data import Bars
from ebt.engine import Costs, Engine
from ebt.metrics import summary
from ebt.strategies import BuyAndHold, MovingAverageCross


@pytest.fixture(scope="module")
def nifty():
    return Bars.from_csv("data/bars.csv", symbols=["NIFTY"])


def vectorised_crossover(close: pd.Series, fast, slow, cost, lag):
    """The formula from my ma-crossover-backtest project: returns = position * asset return - cost * turnover."""
    ret = close.pct_change().fillna(0.0)
    sig = (close.rolling(fast).mean() > close.rolling(slow).mean()).astype(float)
    pos = sig.shift(lag).fillna(0.0)
    turnover = pos.diff().abs().fillna(pos.abs())
    return pos * ret - cost * turnover


@pytest.mark.parametrize("fill,lag", [("close", 1), ("next_close", 2)])
@pytest.mark.parametrize("fast,slow", [(50, 200), (20, 100), (5, 20)])
def test_crossover_matches_the_vectorised_backtest(nifty, fill, lag, fast, slow):
    close = pd.Series(nifty.f["close"][:, 0], nifty.dates)
    vec = vectorised_crossover(close, fast, slow, 0.001, lag)
    r = Engine(nifty, MovingAverageCross("NIFTY", fast, slow), fill=fill, fractional=True, costs=Costs(commission_bps=10)).run()
    ev = r.returns
    # the same positions on the same days
    in_market = (r.positions.NIFTY > 0).astype(float)
    vec_pos = (close.rolling(fast).mean() > close.rolling(slow).mean()).astype(float).shift(lag - 1).fillna(0.0)
    assert (in_market.to_numpy() == vec_pos.to_numpy()).all()
    # daily returns agree except on trade days, where the two charge the cost in slightly different places
    trade_days = vec_pos.diff().abs().fillna(0) > 0
    quiet = ~(trade_days | trade_days.shift(1, fill_value=False) | trade_days.shift(-1, fill_value=False))
    assert np.allclose(ev[quiet], vec[quiet], atol=1e-12)
    a, b = summary((1 + ev).cumprod()), summary((1 + vec).cumprod())
    assert a["cagr"] == pytest.approx(b["cagr"], abs=2e-4)
    assert a["sharpe"] == pytest.approx(b["sharpe"], abs=5e-3)
    assert a["max_drawdown"] == pytest.approx(b["max_drawdown"], abs=1e-3)


def test_reproduces_the_published_crossover_result(nifty):
    # ma-crossover-backtest reports for 50/200 on the Nifty from 2008-12-10: 5.1% a year, Sharpe 0.45,
    # max drawdown 42.2%, 12 round trips
    r = Engine(nifty, MovingAverageCross("NIFTY", 50, 200), fill="close", fractional=True, costs=Costs(commission_bps=10)).run()
    m = summary(r.equity.loc["2008-12-09":])
    assert m["cagr"] == pytest.approx(0.051, abs=0.002)
    assert m["sharpe"] == pytest.approx(0.45, abs=0.01)
    assert m["max_drawdown"] == pytest.approx(0.422, abs=0.003)
    assert (r.fills.qty < 0).sum() == 12


def test_buy_and_hold_is_the_asset(nifty):
    r = Engine(nifty, BuyAndHold("NIFTY"), fill="close", fractional=True).run()
    close = nifty.f["close"][:, 0]
    assert np.allclose(r.equity.to_numpy() / r.equity.iloc[0], close / close[0], rtol=1e-12)


def test_accounting_identity_holds_every_day():
    b = Bars.from_csv("data/bars.csv", symbols=["TCS", "INFY", "RELIANCE", "HDFCBANK"], start="2018-01-01", end="2021-12-31")
    from ebt.strategies import Momentum
    r = Engine(b, Momentum(60, 21, 2), costs=Costs(commission_bps=10, slippage_bps=5)).run()
    close = pd.DataFrame({s: b.f["close"][:, i] for s, i in b.col.items()}, index=b.dates)
    assert np.allclose(r.equity, r.cash + (r.positions * close).sum(axis=1), rtol=1e-12)
    # cash only changes through fills: starting cash minus everything paid equals final cash
    paid = (r.fills.qty * r.fills.price + r.fills.commission).sum()
    assert r.cash.iloc[-1] == pytest.approx(1_000_000 - paid)
    assert (r.positions.to_numpy() == np.trunc(r.positions.to_numpy())).all()      # whole shares
