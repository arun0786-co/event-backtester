"""Performance numbers from an equity curve and a list of fills."""

import numpy as np
import pandas as pd


def summary(equity: pd.Series, days_per_year=252) -> dict:
    r = equity.pct_change().dropna()
    n = len(r)
    total = float(equity.iloc[-1] / equity.iloc[0])
    sd = float(r.std())
    dd = 1 - equity / equity.cummax()
    return {
        "cagr": total ** (days_per_year / n) - 1,
        "vol": sd * np.sqrt(days_per_year),
        "sharpe": float(r.mean() / sd * np.sqrt(days_per_year)) if sd > 0 else 0.0,
        "max_drawdown": float(dd.max()),
        "total_return": total - 1,
    }


def round_trips(fills: pd.DataFrame) -> pd.DataFrame:
    """Closed trades, matched first in first out per symbol. pnl is after commissions."""
    rows = []
    for symbol, g in fills.groupby("symbol", sort=False):
        lots = []                                  # open lots: [qty signed, price, date, commission per share]
        for f in g.itertuples():
            qty, per_share = f.qty, f.commission / abs(f.qty)
            while qty != 0 and lots and np.sign(lots[0][0]) != np.sign(qty):
                lot = lots[0]
                m = min(abs(qty), abs(lot[0]))
                side = np.sign(lot[0])
                rows.append({"symbol": symbol, "entry": lot[2], "exit": f.date, "qty": side * m, "entry_price": lot[1],
                             "exit_price": f.price, "pnl": side * m * (f.price - lot[1]) - m * (lot[3] + per_share)})
                lot[0] -= side * m
                qty += side * m
                if lot[0] == 0:
                    lots.pop(0)
            if qty != 0:
                lots.append([qty, f.price, f.date, per_share])
    out = pd.DataFrame(rows, columns=["symbol", "entry", "exit", "qty", "entry_price", "exit_price", "pnl"])
    if len(out):
        out["return"] = out.pnl / (out.qty.abs() * out.entry_price)
        out["days"] = (pd.to_datetime(out.exit) - pd.to_datetime(out.entry)).dt.days
    return out


def trade_stats(trips: pd.DataFrame) -> dict:
    if trips.empty:
        return {"trades": 0, "win_rate": np.nan, "avg_days": np.nan, "profit_factor": np.nan}
    wins, losses = trips.pnl[trips.pnl > 0].sum(), -trips.pnl[trips.pnl < 0].sum()
    return {"trades": len(trips), "win_rate": float((trips.pnl > 0).mean()), "avg_days": float(trips.days.mean()),
            "profit_factor": float(wins / losses) if losses > 0 else np.inf}
