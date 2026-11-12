"""Market data for the engine, and the only window a strategy gets onto it."""

from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ("open", "high", "low", "close")


class Bars:
    """Daily bars for a set of symbols on one shared calendar.

    Stored as one float array per field with shape (days, symbols). Days on which a symbol
    has no bar hold nan, and the engine neither trades nor re-marks that symbol that day.
    """

    def __init__(self, dates, symbols, fields: dict):
        self.dates = pd.DatetimeIndex(dates)
        self.symbols = list(symbols)
        self.col = {s: i for i, s in enumerate(self.symbols)}
        self.f = {k: np.asarray(fields[k], dtype=float) for k in FIELDS}
        for k in FIELDS:
            if self.f[k].shape != (len(self.dates), len(self.symbols)):
                raise ValueError(f"{k} has the wrong shape")
        if not self.dates.is_monotonic_increasing or self.dates.has_duplicates:
            raise ValueError("dates must be strictly increasing")

    def __len__(self):
        return len(self.dates)

    @classmethod
    def from_long(cls, df: pd.DataFrame, symbols=None, start=None, end=None):
        """From a table with columns date, symbol, open, high, low, close."""
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        if symbols is not None:
            df = df[df.symbol.isin(symbols)]
        if start is not None:
            df = df[df.date >= pd.Timestamp(start)]
        if end is not None:
            df = df[df.date <= pd.Timestamp(end)]
        wide = {k: df.pivot(index="date", columns="symbol", values=k) for k in FIELDS}
        cols = list(symbols) if symbols is not None else list(wide["close"].columns)
        return cls(wide["close"].index, cols, {k: wide[k][cols].to_numpy() for k in FIELDS})

    @classmethod
    def from_csv(cls, path, **kw):
        return cls.from_long(pd.read_csv(Path(path)), **kw)

    @classmethod
    def from_closes(cls, closes: pd.DataFrame):
        """Bars where only the close is known: open, high and low are set to the close."""
        v = closes.to_numpy(dtype=float)
        return cls(closes.index, closes.columns, {k: v for k in FIELDS})

    def truncated(self, n: int) -> "Bars":
        """The first n days. Used by the look-ahead check."""
        return Bars(self.dates[:n], self.symbols, {k: self.f[k][:n] for k in FIELDS})

    def with_future_replaced(self, n: int, seed=0) -> "Bars":
        """The same first n days, followed by made-up bars. Used by the look-ahead check."""
        rng = np.random.default_rng(seed)
        out = {k: self.f[k].copy() for k in FIELDS}
        shock = rng.uniform(0.2, 5.0, size=(len(self) - n, len(self.symbols)))
        for k in FIELDS:
            out[k][n:] = out[k][n:] * shock
        return Bars(self.dates, self.symbols, out)


class History:
    """What a strategy can see at one moment: bars up to and including the current one.

    The strategy never holds the full arrays. Every method slices up to the current index
    and returns a copy, so there is no call that reaches a later date and no way to change
    the data for the next call.
    """

    def __init__(self, bars: Bars):
        self._bars = bars
        self._t = -1

    def _advance(self, t: int):
        self._t = t

    @property
    def now(self) -> pd.Timestamp:
        return self._bars.dates[self._t]

    @property
    def index(self) -> int:
        """Number of bars seen so far, minus one."""
        return self._t

    @property
    def symbols(self) -> list:
        return list(self._bars.symbols)

    def _series(self, field: str, symbol: str, n=None) -> np.ndarray:
        col = self._bars.col[symbol]
        end = self._t + 1
        start = 0 if n is None else max(0, end - n)
        return self._bars.f[field][start:end, col].copy()

    def close(self, symbol: str, n=None) -> np.ndarray:
        """The last n closes, oldest first, ending at the current bar."""
        return self._series("close", symbol, n)

    def open(self, symbol: str, n=None) -> np.ndarray:
        return self._series("open", symbol, n)

    def high(self, symbol: str, n=None) -> np.ndarray:
        return self._series("high", symbol, n)

    def low(self, symbol: str, n=None) -> np.ndarray:
        return self._series("low", symbol, n)

    def last(self, symbol: str) -> float:
        """The current close."""
        return float(self._bars.f["close"][self._t, self._bars.col[symbol]])

    def dates(self, n=None) -> pd.DatetimeIndex:
        end = self._t + 1
        return self._bars.dates[(0 if n is None else max(0, end - n)):end]
