import numpy as np
import pandas as pd
import pytest

from ebt import lookahead
from ebt.data import Bars
from ebt.engine import Costs, Order, Strategy
from ebt.strategies import Momentum, MovingAverageCross, PairsZScore


@pytest.fixture(scope="module")
def bars():
    return Bars.from_csv("data/bars.csv", symbols=["NIFTY", "TCS", "INFY", "RELIANCE"], start="2015-01-01", end="2019-12-31")


COSTS = Costs(commission_bps=10, slippage_bps=5)


@pytest.mark.parametrize("fill", ["close", "next_open", "next_close"])
@pytest.mark.parametrize("make", [
    lambda: MovingAverageCross("NIFTY", 20, 60),
    lambda: PairsZScore("TCS", "INFY", lookback=120),
    lambda: Momentum(lookback=60, hold=21, top=2),
], ids=["ma-cross", "pairs", "momentum"])
def test_shipped_strategies_cannot_see_the_future(bars, make, fill):
    rep = lookahead.check(make, bars, cuts=6, fill=fill, costs=COSTS)
    assert rep.ok, rep.first_failure
    assert rep.cuts_checked >= 4


class PeeksAtTomorrow(Strategy):
    """Holds the raw price table and buys when tomorrow's close is higher. The classic mistake."""

    def __init__(self, bars):
        self.close = bars.f["close"][:, bars.col["NIFTY"]]

    def on_bar(self, history, portfolio):
        t = history.index
        if t + 1 >= len(self.close):
            return []
        return [Order("NIFTY", target_weight=1.0 if self.close[t + 1] > self.close[t] else 0.0)]


class FullSampleZScore(Strategy):
    """Normalises with the mean and standard deviation of the whole series: a subtle leak."""

    def __init__(self, bars):
        c = bars.f["close"][:, bars.col["NIFTY"]]
        self.mean, self.std = np.nanmean(c), np.nanstd(c)

    def on_bar(self, history, portfolio):
        z = (history.last("NIFTY") - self.mean) / self.std
        return [Order("NIFTY", target_weight=1.0 if z < 0 else 0.0)]


class PrecomputedIndicator(Strategy):
    """A centred moving average computed on the full series before the loop."""

    def __init__(self, bars):
        c = pd.Series(bars.f["close"][:, bars.col["NIFTY"]])
        self.smooth = c.rolling(21, center=True, min_periods=1).mean().to_numpy()

    def on_bar(self, history, portfolio):
        return [Order("NIFTY", target_weight=1.0 if history.last("NIFTY") < self.smooth[history.index] else 0.0)]


@pytest.mark.parametrize("cheat", [PeeksAtTomorrow, FullSampleZScore, PrecomputedIndicator])
def test_the_check_catches_strategies_that_cheat(bars, cheat):
    rep = lookahead.check(lambda b: cheat(b), bars, cuts=6)
    assert not rep.ok
    assert "change" in rep.first_failure


def test_peeking_would_have_looked_like_a_great_strategy(bars):
    # why this matters: the cheat is not visible in the results, only absurdly good
    from ebt.engine import Engine
    from ebt.metrics import summary
    r = Engine(bars, PeeksAtTomorrow(bars), fill="close", fractional=True).run()
    assert summary(r.equity)["sharpe"] > 5
