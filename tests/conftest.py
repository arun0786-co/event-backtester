from pathlib import Path

import pytest

from ebt.data import Bars

BARS = Path(__file__).resolve().parent.parent / "data" / "bars.csv"


def load_bars(**kw):
    """The real price history; tests that need it skip until it has been downloaded."""
    if not BARS.exists():
        pytest.skip("needs data/bars.csv, run python examples/fetch_data.py")
    return Bars.from_csv(str(BARS), **kw)
