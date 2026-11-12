"""Check that a strategy's decisions do not depend on data from the future.

The idea: a decision made on day t must be the same whatever happens after day t. So run
the strategy twice, once on the real data and once on data where every bar after a cut
date has been replaced by made-up prices. Every order placed up to the cut must be
identical in the two runs, and so must the equity curve up to the cut. A third run on data
that simply ends at the cut must agree too.

This tests the whole path (strategy, engine, execution), not only the strategy's code.
It catches the usual ways of cheating by accident: indicators computed on the full series
before the loop, a rank or z-score normalised with full-sample statistics, a parameter
tuned on the whole history inside the strategy, an index off by one.
"""

from dataclasses import dataclass

import numpy as np

from .data import Bars
from .engine import Engine


@dataclass
class LookaheadReport:
    ok: bool
    cuts_checked: int
    first_failure: str | None


def _same(a, b) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        for u, v in zip(x, y):
            if u is None or v is None or isinstance(u, str):
                if u != v:
                    return False
            elif not np.isclose(u, v, rtol=1e-12, atol=1e-12, equal_nan=True):
                return False
    return True


def check(strategy_factory, bars: Bars, cuts=8, seed=0, **engine_kw) -> LookaheadReport:
    """strategy_factory() must return a fresh strategy each time it is called.

    If the strategy is handed data outside the engine (a DataFrame it keeps, say), build it
    inside the factory from the `bars` argument passed to the factory: factories that
    accept one argument are called with the bars of that run.
    """
    def make(b):
        try:
            return strategy_factory(b)
        except TypeError:
            return strategy_factory()

    full = Engine(bars, make(bars), **engine_kw).run()
    rng = np.random.default_rng(seed)
    n = len(bars)
    points = sorted(set(int(x) for x in rng.integers(max(2, n // 10), n - 1, size=cuts)))
    for cut in points:
        # orders placed on bars 0..cut-1 and equity at those closes use only bars 0..cut-1 ...
        want_orders = [o for o in full.orders if o[0] < cut]
        # ... except with next-bar execution, where the last of those orders fills on bar `cut`
        eq_upto = cut
        for label, b in (("future is replaced", bars.with_future_replaced(cut, seed + cut)), ("data is cut off there", bars.truncated(cut))):
            r = Engine(b, make(b), **engine_kw).run()
            got = [o for o in r.orders if o[0] < cut]
            if not _same(want_orders, got):
                return LookaheadReport(False, len(points), f"orders before {bars.dates[cut].date()} change when the {label}")
            if not np.allclose(full.equity.to_numpy()[:eq_upto], r.equity.to_numpy()[:eq_upto], rtol=1e-12, atol=1e-9):
                return LookaheadReport(False, len(points), f"equity before {bars.dates[cut].date()} changes when the {label}")
    return LookaheadReport(True, len(points), None)
