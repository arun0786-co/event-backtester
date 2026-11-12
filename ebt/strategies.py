"""Example strategies. They double as the test subjects for the engine."""

import numpy as np

from .engine import Order, Strategy


class BuyAndHold(Strategy):
    def __init__(self, symbol):
        self.symbol, self.done = symbol, False

    def on_bar(self, history, portfolio):
        if self.done or not np.isfinite(history.last(self.symbol)):
            return []
        self.done = True
        return [Order(self.symbol, target_weight=1.0)]


class MovingAverageCross(Strategy):
    """Fully invested when the fast average of closes is above the slow one, otherwise in cash."""

    def __init__(self, symbol, fast=50, slow=200):
        if fast >= slow:
            raise ValueError("fast must be shorter than slow")
        self.symbol, self.fast, self.slow = symbol, fast, slow
        self.state = 0.0

    def on_bar(self, history, portfolio):
        c = history.close(self.symbol, self.slow)
        if len(c) < self.slow or not np.all(np.isfinite(c)):
            return []
        want = 1.0 if c[-self.fast:].mean() > c.mean() else 0.0
        if want == self.state:
            return []
        self.state = want
        return [Order(self.symbol, target_weight=want)]


class PairsZScore(Strategy):
    """Trade the log spread of two stocks when it is far from its rolling mean.

    The hedge ratio, mean and standard deviation are estimated on the `lookback` closes
    before today, so nothing from today's decision is fitted on today's price.
    """

    def __init__(self, a, b, lookback=250, entry=2.0, exit=0.5, stop=4.0, gross=1.0):
        self.a, self.b, self.lookback = a, b, lookback
        self.entry, self.exit, self.stop, self.gross = entry, exit, stop, gross
        self.side = 0.0

    def on_bar(self, history, portfolio):
        la, lb = np.log(history.close(self.a, self.lookback + 1)), np.log(history.close(self.b, self.lookback + 1))
        if len(la) < self.lookback + 1 or not (np.all(np.isfinite(la)) and np.all(np.isfinite(lb))):
            return []
        x = np.column_stack([np.ones(self.lookback), lb[:-1]])
        alpha, beta = np.linalg.lstsq(x, la[:-1], rcond=None)[0]
        resid = la[:-1] - alpha - beta * lb[:-1]
        z = (la[-1] - alpha - beta * lb[-1] - resid.mean()) / resid.std(ddof=1)
        side = self.side
        if side == 0 and self.entry <= abs(z) < self.stop:
            side = -np.sign(z)
        elif side != 0 and (abs(z) >= self.stop or side * z >= -self.exit):
            side = 0.0
        if side == self.side:
            return []
        self.side = side
        beta = max(beta, 0.0)
        wa, wb = self.gross / (1 + beta), self.gross * beta / (1 + beta)
        return [Order(self.a, target_weight=side * wa), Order(self.b, target_weight=-side * wb)]


class Momentum(Strategy):
    """Each `hold` bars, hold the `top` symbols with the best return over `lookback` bars, equal weight."""

    def __init__(self, lookback=126, hold=21, top=2):
        self.lookback, self.hold, self.top = lookback, hold, top

    def on_start(self, symbols):
        self.symbols = symbols

    def on_bar(self, history, portfolio):
        if history.index < self.lookback or history.index % self.hold:
            return []
        score = {}
        for s in self.symbols:
            c = history.close(s, self.lookback + 1)
            if np.all(np.isfinite(c[[0, -1]])):
                score[s] = c[-1] / c[0] - 1
        best = sorted(score, key=score.get, reverse=True)[: self.top]
        # sells first so that the buys are paid for
        orders = [Order(s, target_weight=0.0) for s in self.symbols if s not in best and portfolio.position(s) != 0]
        return orders + [Order(s, target_weight=0.95 / self.top) for s in best]
