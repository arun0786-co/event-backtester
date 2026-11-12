"""The event loop: one bar at a time, orders in, fills out, books kept.

Order of events on each bar t:

    1. orders left from earlier bars are filled against bar t (at its open, or checked
       against its range for limit orders)
    2. the portfolio is marked at the close of bar t
    3. the strategy sees history up to and including bar t and places orders
    4. with fill="close" market orders are filled at once at that close; otherwise they
       wait for step 1 of bar t + 1

fill="close" assumes you can trade at the very price you used to decide. It is the
convention of most vectorised backtests and the optimistic one. fill="next_open" is the
default and what an end-of-day strategy can really do.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import Bars, History

FILL_MODES = ("close", "next_open", "next_close")


@dataclass
class Costs:
    commission_bps: float = 0.0     # of traded value, each trade
    slippage_bps: float = 0.0       # price moves against you by this much on market orders
    min_commission: float = 0.0     # per fill
    cash_rate: float = 0.0          # yearly interest on positive cash
    borrow_rate: float = 0.0        # yearly fee on the value of short positions
    days_per_year: int = 252


@dataclass
class Order:
    symbol: str
    qty: float = 0.0                # signed number of shares; ignored if target_weight is set
    target_weight: float | None = None   # resize the position to this share of equity when filled
    limit: float | None = None      # limit price; None is a market order
    day_only: bool = True           # an unfilled limit order is cancelled after one bar
    placed: int = -1                # bar index, set by the engine
    id: int = -1


@dataclass
class Fill:
    date: pd.Timestamp
    symbol: str
    qty: float
    price: float
    commission: float
    order_id: int
    placed: pd.Timestamp


class Portfolio:
    """Cash and positions. Read by the strategy, changed only by the engine."""

    def __init__(self, cash: float, symbols):
        self.cash = float(cash)
        self.positions = {s: 0.0 for s in symbols}
        self._marks = {s: np.nan for s in symbols}

    def position(self, symbol: str) -> float:
        return self.positions[symbol]

    def value(self, symbol: str) -> float:
        q = self.positions[symbol]
        return 0.0 if q == 0 else q * self._marks[symbol]

    @property
    def equity(self) -> float:
        return self.cash + sum(self.value(s) for s in self.positions)

    def weight(self, symbol: str) -> float:
        return self.value(symbol) / self.equity


class Strategy:
    """Subclass and implement on_bar. Return a list of Order (or nothing)."""

    def on_start(self, symbols: list) -> None:
        pass

    def on_bar(self, history: History, portfolio: Portfolio) -> list:
        raise NotImplementedError


@dataclass
class Result:
    equity: pd.Series
    cash: pd.Series
    positions: pd.DataFrame          # shares held at each close
    fills: pd.DataFrame
    orders: list = field(default_factory=list)   # (bar index, symbol, qty, target_weight, limit) as placed

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().fillna(0.0)

    @property
    def turnover(self) -> float:
        """Traded value over the whole run divided by average equity."""
        if self.fills.empty:
            return 0.0
        return float((self.fills.qty.abs() * self.fills.price).sum() / self.equity.mean())


class Engine:
    def __init__(self, bars: Bars, strategy: Strategy, cash=1_000_000.0, costs: Costs | None = None, fill="next_open",
                 fractional=False, allow_short=True):
        if fill not in FILL_MODES:
            raise ValueError(f"fill must be one of {FILL_MODES}")
        self.bars, self.strategy, self.costs = bars, strategy, costs or Costs()
        self.fill_mode, self.fractional, self.allow_short = fill, fractional, allow_short
        self.portfolio = Portfolio(cash, bars.symbols)
        self._pending: list[Order] = []
        self._fills: list[Fill] = []
        self._orders: list = []
        self._next_id = 0

    # ---- execution ----

    def _shares(self, order: Order, price: float) -> float:
        """Signed shares to trade for this order at this price."""
        pf = self.portfolio
        if order.target_weight is not None:
            c = self.costs
            sign_guess = 1.0 if order.target_weight * pf.equity > pf.value(order.symbol) else -1.0
            px = price * (1 + sign_guess * c.slippage_bps / 1e4) if order.limit is None else price
            # after the trade, position value must equal target_weight * equity, and equity
            # has fallen by the commission: qty * px = w * (E - c * |qty| * px) - have * px
            have = pf.positions[order.symbol]
            delta_value = order.target_weight * pf.equity - have * px
            if order.target_weight == 0:
                qty = -have                  # exactly flat, with no rounding residue
            else:
                qty = delta_value / (px * (1 + np.sign(delta_value) * order.target_weight * c.commission_bps / 1e4))
        else:
            qty = order.qty
        if not self.fractional:
            qty = float(np.trunc(qty))
        if not self.allow_short:
            qty = max(qty, -pf.positions[order.symbol])
        return qty

    def _execute(self, order: Order, t: int, ref_price: float):
        """Fill at ref_price, moved by slippage for market orders."""
        if not np.isfinite(ref_price):
            return False
        qty = self._shares(order, ref_price)
        if qty == 0:
            return True                      # nothing to do counts as done
        c = self.costs
        price = ref_price if order.limit is not None else ref_price * (1 + np.sign(qty) * c.slippage_bps / 1e4)
        value = abs(qty) * price
        commission = max(value * c.commission_bps / 1e4, c.min_commission)
        pf = self.portfolio
        pf.cash -= qty * price + commission
        pf.positions[order.symbol] += qty
        pf._marks[order.symbol] = price if not np.isfinite(pf._marks[order.symbol]) else pf._marks[order.symbol]
        self._fills.append(Fill(self.bars.dates[t], order.symbol, qty, price, commission, order.id, self.bars.dates[order.placed]))
        return True

    def _fill_pending(self, t: int, at: str):
        """Fill orders from earlier bars. `at` is 'open' or 'close': the stage of bar t we are in."""
        keep = []
        b = self.bars
        for o in self._pending:
            if o.placed >= t:
                keep.append(o)
                continue
            col = b.col[o.symbol]
            op, hi, lo, cl = (b.f[k][t, col] for k in ("open", "high", "low", "close"))
            if o.limit is None:
                want = "open" if self.fill_mode == "next_open" else "close"
                if at != want:
                    keep.append(o)
                    continue
                if not self._execute(o, t, op if at == "open" else cl):
                    keep.append(o)           # no bar for this symbol today: try again tomorrow
            else:
                if at != "close":            # the day's range is known only once the bar is complete
                    keep.append(o)
                    continue
                buy = (o.target_weight is None and o.qty > 0) or (
                    o.target_weight is not None and o.target_weight * self.portfolio.equity > self.portfolio.value(o.symbol))
                if not np.isfinite(op):
                    keep.append(o)
                elif buy and lo <= o.limit:
                    self._execute(o, t, min(o.limit, op))      # a gap through the limit fills at the better open
                elif not buy and hi >= o.limit:
                    self._execute(o, t, max(o.limit, op))
                elif not o.day_only:
                    keep.append(o)
        self._pending = keep

    def _accrue(self):
        c, pf = self.costs, self.portfolio
        if c.cash_rate and pf.cash > 0:
            pf.cash *= (1 + c.cash_rate) ** (1 / c.days_per_year)
        if c.borrow_rate:
            short = sum(-pf.value(s) for s in pf.positions if pf.positions[s] < 0)
            pf.cash -= short * ((1 + c.borrow_rate) ** (1 / c.days_per_year) - 1)

    # ---- the loop ----

    def run(self) -> Result:
        b, pf = self.bars, self.portfolio
        history = History(b)
        self.strategy.on_start(list(b.symbols))
        n = len(b)
        equity, cash = np.empty(n), np.empty(n)
        held = np.empty((n, len(b.symbols)))
        for t in range(n):
            if t > 0:
                self._accrue()
            self._fill_pending(t, "open")
            for s, i in b.col.items():                 # mark at the close
                c = b.f["close"][t, i]
                if np.isfinite(c):
                    pf._marks[s] = c
            self._fill_pending(t, "close")
            history._advance(t)
            for o in self.strategy.on_bar(history, pf) or []:
                if o.symbol not in b.col:
                    raise KeyError(f"unknown symbol {o.symbol}")
                o.placed, o.id = t, self._next_id
                self._next_id += 1
                self._orders.append((t, o.symbol, o.qty, o.target_weight, o.limit))
                if self.fill_mode == "close" and o.limit is None:
                    if not self._execute(o, t, b.f["close"][t, b.col[o.symbol]]):
                        self._pending.append(o)
                else:
                    self._pending.append(o)
            equity[t], cash[t] = pf.equity, pf.cash
            held[t] = [pf.positions[s] for s in b.symbols]
        fills = pd.DataFrame([f.__dict__ for f in self._fills],
                             columns=["date", "symbol", "qty", "price", "commission", "order_id", "placed"])
        return Result(pd.Series(equity, b.dates, name="equity"), pd.Series(cash, b.dates, name="cash"),
                      pd.DataFrame(held, b.dates, b.symbols), fills, self._orders)
