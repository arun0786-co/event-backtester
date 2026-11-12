import numpy as np
import pandas as pd
import pytest

from ebt.data import Bars, History
from ebt.engine import Costs, Engine, Order, Strategy
from ebt.metrics import round_trips, summary, trade_stats

DATES = pd.bdate_range("2024-01-01", periods=6)


def bars(open_, close, high=None, low=None, symbols=("X",)):
    o, c = np.array(open_, float).reshape(len(DATES), -1), np.array(close, float).reshape(len(DATES), -1)
    h = np.maximum(o, c) if high is None else np.array(high, float).reshape(len(DATES), -1)
    lo = np.minimum(o, c) if low is None else np.array(low, float).reshape(len(DATES), -1)
    return Bars(DATES, symbols, {"open": o, "high": h, "low": lo, "close": c})


class Script(Strategy):
    """Places the given orders on the given bar indices."""

    def __init__(self, plan):
        self.plan = plan

    def on_bar(self, history, portfolio):
        return [Order(**o) for o in self.plan.get(history.index, [])]


B = bars([10, 11, 12, 13, 14, 15], [10.5, 11.5, 12.5, 13.5, 14.5, 15.5])


def test_market_order_fills_at_the_next_open():
    r = Engine(B, Script({0: [dict(symbol="X", qty=100)]}), cash=10_000).run()
    f = r.fills.iloc[0]
    assert f.date == DATES[1] and f.price == 11 and f.qty == 100 and f.placed == DATES[0]
    assert r.equity.iloc[0] == 10_000                       # nothing held on the day of the decision
    assert r.equity.iloc[1] == pytest.approx(10_000 + 100 * (11.5 - 11))
    assert r.cash.iloc[-1] == pytest.approx(10_000 - 1100)
    assert r.positions.X.tolist() == [0, 100, 100, 100, 100, 100]


def test_fill_modes():
    plan = {1: [dict(symbol="X", qty=10)]}
    assert Engine(B, Script(plan), fill="close").run().fills.iloc[0][["date", "price"]].tolist() == [DATES[1], 11.5]
    assert Engine(B, Script(plan), fill="next_open").run().fills.iloc[0][["date", "price"]].tolist() == [DATES[2], 12]
    assert Engine(B, Script(plan), fill="next_close").run().fills.iloc[0][["date", "price"]].tolist() == [DATES[2], 12.5]
    with pytest.raises(ValueError):
        Engine(B, Script(plan), fill="yesterday")


def test_an_order_on_the_last_bar_never_fills():
    r = Engine(B, Script({5: [dict(symbol="X", qty=10)]})).run()
    assert r.fills.empty and r.equity.iloc[-1] == 1_000_000


def test_costs_by_hand():
    costs = Costs(commission_bps=10, slippage_bps=20, min_commission=0)
    r = Engine(B, Script({0: [dict(symbol="X", qty=100)], 2: [dict(symbol="X", qty=-100)]}), cash=10_000, costs=costs).run()
    buy, sell = r.fills.iloc[0], r.fills.iloc[1]
    assert buy.price == pytest.approx(11 * 1.002) and sell.price == pytest.approx(13 * 0.998)
    assert buy.commission == pytest.approx(100 * 11 * 1.002 * 0.001)
    expect = 10_000 - 100 * 11 * 1.002 * 1.001 + 100 * 13 * 0.998 * 0.999
    assert r.equity.iloc[-1] == pytest.approx(expect)
    assert Engine(B, Script({0: [dict(symbol="X", qty=1)]}), costs=Costs(min_commission=20)).run().fills.commission.iloc[0] == 20


def test_target_weight_and_whole_shares():
    r = Engine(B, Script({0: [dict(symbol="X", target_weight=0.5)]}), cash=10_000).run()
    assert r.fills.qty.iloc[0] == 454                       # 5000 / 11 = 454.5, whole shares only
    r = Engine(B, Script({0: [dict(symbol="X", target_weight=0.5)]}), cash=10_000, fractional=True).run()
    assert r.fills.qty.iloc[0] == pytest.approx(5000 / 11)
    # full investment with a commission must not overdraw cash
    r = Engine(B, Script({0: [dict(symbol="X", target_weight=1.0)]}), cash=10_000, fractional=True, costs=Costs(commission_bps=50)).run()
    assert r.cash.iloc[1] == pytest.approx(0.0, abs=1e-6)
    # and a move back to zero sells exactly what is held
    r = Engine(B, Script({0: [dict(symbol="X", target_weight=1.0)], 2: [dict(symbol="X", target_weight=0.0)]}), cash=10_000,
               fractional=True, costs=Costs(commission_bps=50)).run()
    assert r.positions.X.iloc[-1] == 0 and r.fills.qty.sum() == pytest.approx(0.0, abs=1e-9)


def test_short_selling_and_the_switch_that_forbids_it():
    plan = {0: [dict(symbol="X", qty=-100)]}
    r = Engine(B, Script(plan), cash=10_000).run()
    assert r.positions.X.iloc[-1] == -100
    assert r.equity.iloc[-1] == pytest.approx(10_000 - 100 * (15.5 - 11))
    assert Engine(B, Script(plan), cash=10_000, allow_short=False).run().fills.empty


def test_limit_orders():
    b = bars([10, 11, 12, 13, 14, 15], [10.5, 11.5, 12.5, 13.5, 14.5, 15.5], low=[9.8, 10.6, 11.9, 12.8, 13.5, 14.9])
    # buy limit 10.8 placed on bar 0: bar 1 trades down to 10.6, so it fills at the limit
    r = Engine(b, Script({0: [dict(symbol="X", qty=10, limit=10.8)]})).run()
    assert r.fills.iloc[0][["date", "price"]].tolist() == [DATES[1], 10.8]
    # limit 10.5 is never reached on bar 1 and the order is day-only: no fill
    assert Engine(b, Script({0: [dict(symbol="X", qty=10, limit=10.5)]})).run().fills.empty
    # a limit above the next open fills at the open, not at the worse limit
    r = Engine(b, Script({0: [dict(symbol="X", qty=10, limit=11.4)]})).run()
    assert r.fills.price.iloc[0] == 11
    # good-till-cancelled waits: 12.85 is first reached on bar 3 (low 12.8)
    r = Engine(b, Script({1: [dict(symbol="X", qty=10, limit=11.0, day_only=False)]})).run()
    assert r.fills.empty                                    # lows after bar 1 are all above 11
    r = Engine(b, Script({3: [dict(symbol="X", qty=-10, limit=15.2, day_only=False)]})).run()
    assert r.fills.iloc[0][["date", "price"]].tolist() == [DATES[5], 15.2]   # bar 5 high is 15.5


def test_cash_interest_and_borrow_fee():
    r = Engine(B, Script({}), cash=1000, costs=Costs(cash_rate=0.10, days_per_year=5)).run()
    assert r.equity.iloc[-1] == pytest.approx(1000 * 1.10)
    flat = bars([10] * 6, [10] * 6)
    r = Engine(flat, Script({0: [dict(symbol="X", qty=-10)]}), cash=1000, costs=Costs(borrow_rate=0.10, days_per_year=4)).run()
    # short from bar 1, fee accrues on bars 2..5: four days of a four-day year
    assert r.equity.iloc[-1] == pytest.approx(1000 - 100 * ((1.10 ** 0.25 - 1) * 4))


def test_missing_bars_are_skipped_not_traded():
    o = [[10, 20], [11, np.nan], [12, 22], [13, 23], [14, 24], [15, 25]]
    b = bars(o, o, symbols=("X", "Y"))
    r = Engine(b, Script({0: [dict(symbol="Y", qty=10)]})).run()
    assert r.fills.iloc[0][["date", "price"]].tolist() == [DATES[2], 22]   # waits for the next real bar
    assert np.isfinite(r.equity).all()


def test_history_only_shows_the_past_and_cannot_be_changed():
    h = History(B)
    h._advance(2)
    assert h.close("X").tolist() == [10.5, 11.5, 12.5]
    assert h.close("X", 2).tolist() == [11.5, 12.5] and h.last("X") == 12.5
    assert h.now == DATES[2] and len(h.dates()) == 3
    c = h.close("X")
    c[:] = 0                                                # the strategy scribbles on what it was given
    assert h.close("X").tolist() == [10.5, 11.5, 12.5]


def test_unknown_symbol_is_an_error():
    with pytest.raises(KeyError):
        Engine(B, Script({0: [dict(symbol="Q", qty=1)]})).run()


def test_round_trips_first_in_first_out():
    fills = pd.DataFrame([
        dict(date=DATES[0], symbol="X", qty=10, price=10.0, commission=1.0),
        dict(date=DATES[1], symbol="X", qty=10, price=12.0, commission=1.0),
        dict(date=DATES[2], symbol="X", qty=-15, price=13.0, commission=1.5),
        dict(date=DATES[3], symbol="X", qty=-10, price=11.0, commission=1.0),   # closes 5, opens a short of 5
        dict(date=DATES[4], symbol="X", qty=5, price=10.0, commission=0.5),
    ])
    t = round_trips(fills)
    assert t.qty.tolist() == [10, 5, 5, -5]
    assert t.pnl.tolist() == pytest.approx([10 * 3 - 2, 5 * 1 - 1, 5 * -1 - 1, 5 * 1 - 1])
    s = trade_stats(t)
    assert s["trades"] == 4 and s["win_rate"] == 0.75
    assert s["profit_factor"] == pytest.approx((28 + 4 + 4) / 6)


def test_summary_on_a_known_curve():
    eq = pd.Series([100, 110, 99, 121.0], index=DATES[:4])
    m = summary(eq, days_per_year=3)
    assert m["total_return"] == pytest.approx(0.21) and m["cagr"] == pytest.approx(0.21)
    assert m["max_drawdown"] == pytest.approx(0.10)
