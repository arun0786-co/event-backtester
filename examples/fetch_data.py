"""Download the daily bars used by the examples and tests into data/bars.csv.

    python examples/fetch_data.py

Adjusted open, high, low and close from Yahoo Finance. One row per date and symbol.
"""

from pathlib import Path

import pandas as pd
import yfinance as yf

SYMBOLS = {"^NSEI": "NIFTY", "TCS.NS": "TCS", "INFY.NS": "INFY", "RELIANCE.NS": "RELIANCE", "HDFCBANK.NS": "HDFCBANK"}

raw = yf.download(list(SYMBOLS), start="2007-09-17", end="2026-11-01", auto_adjust=True, progress=False)
frames = []
for ticker, name in SYMBOLS.items():
    d = pd.DataFrame({f: raw[f.capitalize()][ticker] for f in ("open", "high", "low", "close")}).dropna()
    d = d[(d > 0).all(axis=1)]
    d.insert(0, "symbol", name)
    frames.append(d)
out = pd.concat(frames).rename_axis("date").reset_index().sort_values(["date", "symbol"])
Path("data").mkdir(exist_ok=True)
out.to_csv("data/bars.csv", index=False, float_format="%.4f")
print(out.groupby("symbol").date.agg(["min", "max", "count"]))
