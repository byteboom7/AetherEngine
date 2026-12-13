"""Causal history features: order flow, recent changes, returns, volatility and activity.

The snapshot features in ``calculator`` describe one book. These describe how the
book got there, so they need state: every value at tick t uses only ticks at or
before t of the same instrument, within the same IST session (state resets when
the IST date changes). A "tick" is one tradeable feature update, i.e. exactly one
recorded row.

Two implementations compute the same numbers:
  * ``HistoryState.update`` - incremental, one call per live update (the engine).
  * ``derive_session`` / ``add_history`` - vectorised over a recorded session (the
    trainer and replay), from the recorded mid, snapshot features and raw book.
Running sums are accumulated in the same order in both, so window sums agree to
floating-point identity; ``tests/test_history.py`` checks the two against each other.

Features (HISTORY_FEATURES order):
    ofi1_*, ofi5_*         Cont-Kukanov-Stoikov order-flow imbalance at level 1 and
                           summed over levels 1-5, summed over the last 1/5/20 ticks
                           (t1/t5/t20) or 1/5 s, divided by the summed depth of
                           those levels over the same window (dimensionless)
    d_<feature>_*          change of a snapshot feature over the last 1/5/20 ticks or 1 s
    ret_*                  mid log-return in bps over the last 1/5/20 ticks or 1/5/30 s
    rv_5s, rv_30s          realised volatility: sqrt of summed squared tick returns (bps)
    ticks_1s, ticks_5s     updates in the last 1 / 5 s (including this one)
    age_bid, age_ask, age_mid  seconds since best bid / best ask / mid last changed
                           (or since the session's first tick)
    tod                    seconds since 09:15 IST
    spread_ticks           spread in ticks, the tick estimated as the smallest price
                           step visible in the top 5 levels
Time windows cover (t - w, t]; tick windows cover the last n rows including t and
start at the session's first row when fewer exist.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Final

import numpy as np
import polars as pl

NS: Final = 1_000_000_000
LEVELS: Final = 5  # depth levels used by multi-level OFI and the tick estimate
IST_OFFSET_NS: Final = 19_800 * NS  # IST = UTC+05:30, no DST
DAY_NS: Final = 86_400 * NS
OPEN_NS: Final = (9 * 3600 + 15 * 60) * NS

TICK_WINDOWS: Final = (1, 5, 20)
DELTA_SOURCES: Final = ("obi_l1", "band_1_imbalance", "micro_offset_bps", "obi_5")
OFI_SECONDS: Final = ((1, "1s"), (5, "5s"))
RET_SECONDS: Final = ((1, "1s"), (5, "5s"), (30, "30s"))
RV_SECONDS: Final = ((5, "5s"), (30, "30s"))
COUNT_SECONDS: Final = ((1, "1s"), (5, "5s"))
MAX_LOOKBACK_NS: Final = 30 * NS


def _names() -> tuple[str, ...]:
    names: list[str] = []
    for m in TICK_WINDOWS:
        names += [f"ofi1_t{m}", f"ofi5_t{m}"]
    for _, tag in OFI_SECONDS:
        names += [f"ofi1_{tag}", f"ofi5_{tag}"]
    for c in DELTA_SOURCES:
        names += [f"d_{c}_t{m}" for m in TICK_WINDOWS] + [f"d_{c}_1s"]
    names += [f"ret_t{m}" for m in TICK_WINDOWS] + [f"ret_{tag}" for _, tag in RET_SECONDS]
    names += [f"rv_{tag}" for _, tag in RV_SECONDS]
    names += [f"ticks_{tag}" for _, tag in COUNT_SECONDS]
    names += ["age_bid", "age_ask", "age_mid", "tod", "spread_ticks"]
    return tuple(names)


HISTORY_FEATURES: Final[tuple[str, ...]] = _names()
HISTORY_INDEX: Final[dict[str, int]] = {n: i for i, n in enumerate(HISTORY_FEATURES)}


def ist_day(recv_ns: int) -> int:
    """Days since the epoch in IST: the session key that resets history."""
    return (recv_ns + IST_OFFSET_NS) // DAY_NS


def _tod(recv_ns):
    return ((recv_ns + IST_OFFSET_NS) % DAY_NS - OPEN_NS) / NS


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else 0.0


# ---------------------------------------------------------------------------
# Vectorised, one session of one instrument
# ---------------------------------------------------------------------------

def _cks_vec(bp, bq, ap, aq):
    e = np.zeros(len(bp))
    if len(bp) > 1:
        b0, b1, q0, q1 = bp[:-1], bp[1:], bq[:-1], bq[1:]
        a0, a1, r0, r1 = ap[:-1], ap[1:], aq[:-1], aq[1:]
        e[1:] = (b1 >= b0) * q1 - (b1 <= b0) * q0 - (a1 <= a0) * r1 + (a1 >= a0) * r0
    return e


def _tick_estimate(bp: np.ndarray, ap: np.ndarray) -> np.ndarray:
    """Smallest positive price step among the spread and adjacent top-5 levels (n,)."""
    steps = [ap[:, 0] - bp[:, 0]]
    for k in range(LEVELS - 1):
        steps.append(bp[:, k] - bp[:, k + 1])
        steps.append(ap[:, k + 1] - ap[:, k])
    d = np.stack(steps, 1)
    d = np.where(d > 1e-9, d, np.inf)
    return d.min(1)


def derive_session(
    recv_ns: np.ndarray, mid: np.ndarray, snapshot: dict[str, np.ndarray],
    bid_px: np.ndarray, bid_qty: np.ndarray, ask_px: np.ndarray, ask_qty: np.ndarray,
) -> np.ndarray:
    """History features (n, len(HISTORY_FEATURES)) for one instrument's rows in one session,
    in recording order. Book arrays are (n, >= LEVELS)."""
    n = len(recv_ns)
    out = np.empty((n, len(HISTORY_FEATURES)))
    if n == 0:
        return out
    idx = np.arange(n)
    bp = bid_px[:, :LEVELS].astype(np.float64)
    bq = bid_qty[:, :LEVELS].astype(np.float64)
    ap = ask_px[:, :LEVELS].astype(np.float64)
    aq = ask_qty[:, :LEVELS].astype(np.float64)

    def first_after(w_ns):  # first row with ns > t - w
        return np.searchsorted(recv_ns, recv_ns - w_ns, side="right")

    def tick_sum(c, m):  # sum of the last m values; c is the running sum
        lo = idx - m
        return c - np.where(lo >= 0, c[np.maximum(lo, 0)], 0.0)

    def time_sum(c, w_ns):
        prev = first_after(w_ns) - 1
        return c - np.where(prev >= 0, c[np.maximum(prev, 0)], 0.0)

    def tick_lag(x, m):
        return x[np.maximum(idx - m, 0)]

    def time_lag(x, w_ns):  # last value at or before t - w, else the session's first
        return x[np.maximum(first_after(w_ns) - 1, 0)]

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

    e1 = _cks_vec(bp[:, 0], bq[:, 0], ap[:, 0], aq[:, 0])
    e5 = e1.copy()
    for k in range(1, LEVELS):
        e5 += _cks_vec(bp[:, k], bq[:, k], ap[:, k], aq[:, k])
    d1 = bq[:, 0] + aq[:, 0]
    d5 = d1.copy()
    for k in range(1, LEVELS):
        d5 += bq[:, k] + aq[:, k]
    c_e1, c_e5, c_d1, c_d5 = np.cumsum(e1), np.cumsum(e5), np.cumsum(d1), np.cumsum(d5)
    lm = np.log(mid)
    r = np.zeros(n)
    r[1:] = 1e4 * (lm[1:] - lm[:-1])
    c_r2 = np.cumsum(r * r)

    col = 0

    def put(v):
        nonlocal col
        out[:, col] = v
        col += 1

    for m in TICK_WINDOWS:
        put(ratio(tick_sum(c_e1, m), tick_sum(c_d1, m)))
        put(ratio(tick_sum(c_e5, m), tick_sum(c_d5, m)))
    for s, _ in OFI_SECONDS:
        put(ratio(time_sum(c_e1, s * NS), time_sum(c_d1, s * NS)))
        put(ratio(time_sum(c_e5, s * NS), time_sum(c_d5, s * NS)))
    for c in DELTA_SOURCES:
        x = snapshot[c].astype(np.float64)
        for m in TICK_WINDOWS:
            put(x - tick_lag(x, m))
        put(x - time_lag(x, NS))
    for m in TICK_WINDOWS:
        put(1e4 * (lm - tick_lag(lm, m)))
    for s, _ in RET_SECONDS:
        put(1e4 * (lm - time_lag(lm, s * NS)))
    for s, _ in RV_SECONDS:
        put(np.sqrt(np.maximum(time_sum(c_r2, s * NS), 0.0)))
    for s, _ in COUNT_SECONDS:
        put((idx - first_after(s * NS) + 1).astype(np.float64))
    for x in (bp[:, 0], ap[:, 0], mid):
        changed = np.ones(n, dtype=bool)
        changed[1:] = x[1:] != x[:-1]
        last = np.maximum.accumulate(np.where(changed, idx, 0))
        put((recv_ns - recv_ns[last]) / NS)
    put(_tod(recv_ns))
    tick = _tick_estimate(bp, ap)
    put(np.where(np.isfinite(tick), np.round((ap[:, 0] - bp[:, 0]) / np.where(np.isfinite(tick), tick, 1.0)), 0.0))
    assert col == len(HISTORY_FEATURES)
    return out


BOOK_COLUMNS: Final = ("bid_px", "bid_qty", "ask_px", "ask_qty")
SOURCE_COLUMNS: Final = ("recv_ns", "security_id", "mid_price", *DELTA_SOURCES, *BOOK_COLUMNS)


def top_levels() -> list[pl.Expr]:
    """Recorded book arrays cut to the LEVELS that history needs (saves memory when loading)."""
    return [pl.col(c).arr.head(LEVELS).list.to_array(LEVELS) for c in BOOK_COLUMNS]


def add_history(df: pl.DataFrame) -> pl.DataFrame:
    """Append HISTORY_FEATURES to recorded rows.

    ``df`` needs SOURCE_COLUMNS (book arrays may be cut to LEVELS with ``top_levels``)
    and must be in recording order, i.e. read from part files sorted by name; that
    order breaks ties between equal timestamps. Rows are grouped by (security_id,
    IST date) and the result comes back sorted by those, then stably by recv_ns.
    """
    day = ((pl.col("recv_ns") + IST_OFFSET_NS) // DAY_NS).alias("_day")
    df = df.with_columns(day).sort("security_id", "_day", "recv_ns", maintain_order=True)
    feats = np.empty((len(df), len(HISTORY_FEATURES)))
    keys = df.select("security_id", "_day").to_numpy()
    bounds = np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [len(df)]))
    recv = df["recv_ns"].to_numpy()
    mid = df["mid_price"].to_numpy()
    snap = {c: df[c].to_numpy() for c in DELTA_SOURCES}
    book = {c: df[c].to_numpy() for c in BOOK_COLUMNS}
    for s, e in zip(starts.tolist(), ends.tolist()):
        feats[s:e] = derive_session(
            recv[s:e], mid[s:e], {c: v[s:e] for c, v in snap.items()},
            book["bid_px"][s:e], book["bid_qty"][s:e], book["ask_px"][s:e], book["ask_qty"][s:e],
        )
    return df.drop("_day").with_columns(
        pl.Series(name, feats[:, i]) for i, name in enumerate(HISTORY_FEATURES)
    )


# ---------------------------------------------------------------------------
# Incremental, one instrument, live
# ---------------------------------------------------------------------------

def _cks(b1, q1, a1, r1, b0, q0, a0, r0) -> float:
    return ((b1 >= b0) * q1 - (b1 <= b0) * q0 - (a1 <= a0) * r1 + (a1 >= a0) * r0)


class HistoryState:
    """Per-instrument state; call ``update`` once per tradeable feature update."""

    __slots__ = ("day", "rows", "base", "ptr", "prev_book", "c_e1", "c_e5", "c_d1", "c_d5", "c_r2",
                 "first_ns", "bid_ns", "ask_ns", "mid_ns", "last_bid", "last_ask", "last_mid", "count", "out")

    # Row layout: (recv_ns, c_e1, c_e5, c_d1, c_d5, c_r2, log_mid, *DELTA_SOURCES)
    _NS, _CE1, _CE5, _CD1, _CD5, _CR2, _LM = range(7)
    _SNAP0: Final = 7
    _TIME_WINDOWS: Final = tuple(sorted({s for s, _ in OFI_SECONDS + RET_SECONDS + RV_SECONDS + COUNT_SECONDS} | {1}))

    def __init__(self) -> None:
        self.out = np.empty(len(HISTORY_FEATURES))
        self.day = None
        self._reset()

    def _reset(self) -> None:
        self.rows: deque[tuple] = deque()
        self.base = 0  # absolute index of rows[0]
        self.count = 0  # rows seen this session
        self.ptr = {s: 0 for s in self._TIME_WINDOWS}  # absolute first index with ns > t - s
        self.prev_book = None
        self.c_e1 = self.c_e5 = self.c_d1 = self.c_d5 = self.c_r2 = 0.0
        self.first_ns = self.bid_ns = self.ask_ns = self.mid_ns = 0
        self.last_bid = self.last_ask = self.last_mid = math.nan

    def _row(self, absolute: int) -> tuple:
        return self.rows[absolute - self.base]

    def update(self, recv_ns: int, mid: float, snapshot: np.ndarray, snapshot_index: dict[str, int],
               bid_px: np.ndarray, bid_qty: np.ndarray, ask_px: np.ndarray, ask_qty: np.ndarray) -> np.ndarray:
        """Advance by one tick and return the history vector (a reused buffer; copy to keep)."""
        day = ist_day(recv_ns)
        if day != self.day:
            self.day = day
            self._reset()
        bp = bid_px[:LEVELS].tolist()
        bq = [float(q) for q in bid_qty[:LEVELS].tolist()]
        ap = ask_px[:LEVELS].tolist()
        aq = [float(q) for q in ask_qty[:LEVELS].tolist()]
        lm = math.log(mid)

        d1 = bq[0] + aq[0]
        d5 = d1
        for k in range(1, LEVELS):
            d5 += bq[k] + aq[k]
        if self.prev_book is None:
            e1 = e5 = 0.0
            r = 0.0
            self.first_ns = recv_ns
        else:
            pbp, pbq, pap, paq = self.prev_book
            e1 = _cks(bp[0], bq[0], ap[0], aq[0], pbp[0], pbq[0], pap[0], paq[0])
            e5 = e1
            for k in range(1, LEVELS):
                e5 += _cks(bp[k], bq[k], ap[k], aq[k], pbp[k], pbq[k], pap[k], paq[k])
            r = 1e4 * (lm - self.rows[-1][self._LM])
        self.prev_book = (bp, bq, ap, aq)
        self.c_e1 += e1
        self.c_e5 += e5
        self.c_d1 += d1
        self.c_d5 += d5
        self.c_r2 += r * r
        snap = [float(snapshot[snapshot_index[c]]) for c in DELTA_SOURCES]
        row = (recv_ns, self.c_e1, self.c_e5, self.c_d1, self.c_d5, self.c_r2, lm, *snap)
        self.rows.append(row)
        i = self.count  # absolute index of this row
        self.count += 1

        # Advance per-window pointers to the first row with ns > t - w.
        for s in self._TIME_WINDOWS:
            p = self.ptr[s]
            cutoff = recv_ns - s * NS
            while self._row(p)[self._NS] <= cutoff:
                p += 1
            self.ptr[s] = p
        # Keep enough rows for the longest time window and tick window.
        keep_from = min(self.ptr[max(self._TIME_WINDOWS)] - 1, i - max(TICK_WINDOWS))
        while self.base < keep_from:
            self.rows.popleft()
            self.base += 1

        def tick_sum(field, m):
            lo = i - m
            return row[field] - (self._row(lo)[field] if lo >= 0 else 0.0)

        def time_sum(field, s):
            prev = self.ptr[s] - 1
            return row[field] - (self._row(prev)[field] if prev >= 0 else 0.0)

        def tick_lag(field, m):
            return self._row(max(i - m, 0))[field]

        def time_lag(field, s):
            return self._row(max(self.ptr[s] - 1, 0))[field]

        out = self.out
        c = 0
        for m in TICK_WINDOWS:
            out[c] = _ratio(tick_sum(self._CE1, m), tick_sum(self._CD1, m))
            out[c + 1] = _ratio(tick_sum(self._CE5, m), tick_sum(self._CD5, m))
            c += 2
        for s, _ in OFI_SECONDS:
            out[c] = _ratio(time_sum(self._CE1, s), time_sum(self._CD1, s))
            out[c + 1] = _ratio(time_sum(self._CE5, s), time_sum(self._CD5, s))
            c += 2
        for j in range(len(DELTA_SOURCES)):
            f = self._SNAP0 + j
            for m in TICK_WINDOWS:
                out[c] = row[f] - tick_lag(f, m)
                c += 1
            out[c] = row[f] - time_lag(f, 1)
            c += 1
        for m in TICK_WINDOWS:
            out[c] = 1e4 * (lm - tick_lag(self._LM, m))
            c += 1
        for s, _ in RET_SECONDS:
            out[c] = 1e4 * (lm - time_lag(self._LM, s))
            c += 1
        for s, _ in RV_SECONDS:
            out[c] = math.sqrt(max(time_sum(self._CR2, s), 0.0))
            c += 1
        for s, _ in COUNT_SECONDS:
            out[c] = float(i - self.ptr[s] + 1)
            c += 1
        if bp[0] != self.last_bid:
            self.last_bid, self.bid_ns = bp[0], recv_ns
        if ap[0] != self.last_ask:
            self.last_ask, self.ask_ns = ap[0], recv_ns
        if mid != self.last_mid:
            self.last_mid, self.mid_ns = mid, recv_ns
        out[c] = (recv_ns - self.bid_ns) / NS
        out[c + 1] = (recv_ns - self.ask_ns) / NS
        out[c + 2] = (recv_ns - self.mid_ns) / NS
        out[c + 3] = _tod(recv_ns)
        tick = ap[0] - bp[0] if ap[0] - bp[0] > 1e-9 else math.inf
        for k in range(LEVELS - 1):
            for step in (bp[k] - bp[k + 1], ap[k + 1] - ap[k]):
                if 1e-9 < step < tick:
                    tick = step
        out[c + 4] = float(np.round((ap[0] - bp[0]) / tick)) if math.isfinite(tick) else 0.0
        return out
