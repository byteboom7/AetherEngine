"""Microstructure feature vector X_t computed from an L2 book snapshot.

Features (in FEATURE_NAMES order):
    spread, spread_bps          best ask - best bid, absolute and relative to mid
    mid_price, micro_price      (ask0 + bid0) / 2 and the queue-weighted micro-price
    micro_offset_bps            micro-price minus mid, in bps of mid
    obi_l1, obi_5, obi_20       (bid - ask) / (bid + ask) quantity over top 1 / 5 / 20 levels
    {bid,ask}_band_{1,2,3}      resting volume within 0-0.05%, 0.05-0.15%, 0.15-0.50% of mid
    band_{1,2,3}_imbalance      (bid_band - ask_band) / (bid_band + ask_band)

Absolute price levels (mid_price, micro_price) are recorded and displayed but
excluded from MODEL_FEATURES: they drift from day to day, so a tree model
would learn price regimes rather than book shape.

``compute_features`` is stateless and gives the snapshot vector above, which is what
the recorder stores. ``FeatureCalculator`` adds the causal history features from
``history`` (order flow, recent changes, returns, activity) per instrument, giving
the live vector aligned with LIVE_FEATURE_NAMES. History features are not recorded:
the trainer and replay derive them from the recorded rows with ``history.add_history``,
which matches ``HistoryState`` row for row.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from .history import HISTORY_FEATURES, HistoryState
from .orderbook import BookKey, OrderBook

FEATURE_NAMES: Final[tuple[str, ...]] = (
    "spread", "spread_bps", "mid_price", "micro_price", "micro_offset_bps",
    "obi_l1", "obi_5", "obi_20",
    "bid_band_1", "bid_band_2", "bid_band_3",
    "ask_band_1", "ask_band_2", "ask_band_3",
    "band_1_imbalance", "band_2_imbalance", "band_3_imbalance",
)
FEATURE_INDEX: Final[dict[str, int]] = {name: i for i, name in enumerate(FEATURE_NAMES)}

SNAPSHOT_MODEL_FEATURES: Final[tuple[str, ...]] = tuple(
    n for n in FEATURE_NAMES if n not in ("mid_price", "micro_price")
)

# The live vector: the snapshot features followed by the history features.
LIVE_FEATURE_NAMES: Final[tuple[str, ...]] = FEATURE_NAMES + HISTORY_FEATURES
LIVE_FEATURE_INDEX: Final[dict[str, int]] = {name: i for i, name in enumerate(LIVE_FEATURE_NAMES)}

MODEL_FEATURES: Final[tuple[str, ...]] = SNAPSHOT_MODEL_FEATURES + HISTORY_FEATURES
MODEL_FEATURE_INDEX: Final = np.array([LIVE_FEATURE_INDEX[n] for n in MODEL_FEATURES], dtype=np.intp)

# Upper edges of the spectrum bands as a fraction of mid; anything further out is ignored.
BAND_EDGES: Final = np.array([0.0005, 0.0015, 0.0050])
OBI_LEVELS: Final = 5


def _imbalance(bid: float, ask: float) -> float:
    total = bid + ask
    return (bid - ask) / total if total > 0 else 0.0


def _spectrum(distance: np.ndarray, qty: np.ndarray) -> np.ndarray:
    # searchsorted(side="left") maps d to band i where EDGES[i-1] < d <= EDGES[i];
    # index len(EDGES) collects everything beyond the last band (incl. empty levels).
    band = np.searchsorted(BAND_EDGES, distance, side="left")
    return np.bincount(band, weights=qty, minlength=len(BAND_EDGES) + 1)[: len(BAND_EDGES)]


def compute_features(book: OrderBook) -> np.ndarray | None:
    """Return X_t aligned with FEATURE_NAMES, or None if the book is not tradeable
    (a side missing, or a locked/crossed top of book as seen in auctions)."""
    best_bid = float(book.bid_px[0])
    best_ask = float(book.ask_px[0])
    if not book.ready or best_bid <= 0.0 or best_ask <= 0.0 or best_bid >= best_ask:
        return None

    bid_qty = book.bid_qty.astype(np.float64)
    ask_qty = book.ask_qty.astype(np.float64)
    bid_q0, ask_q0 = bid_qty[0], ask_qty[0]

    mid = (best_bid + best_ask) / 2.0
    spread = best_ask - best_bid
    top_qty = bid_q0 + ask_q0
    micro = (bid_q0 * best_ask + ask_q0 * best_bid) / top_qty if top_qty > 0 else mid

    bid_bands = _spectrum((mid - book.bid_px) / mid, bid_qty)
    ask_bands = _spectrum((book.ask_px - mid) / mid, ask_qty)

    x = np.empty(len(FEATURE_NAMES), dtype=np.float64)
    x[0] = spread
    x[1] = spread / mid * 1e4
    x[2] = mid
    x[3] = micro
    x[4] = (micro - mid) / mid * 1e4
    x[5] = _imbalance(bid_q0, ask_q0)
    x[6] = _imbalance(bid_qty[:OBI_LEVELS].sum(), ask_qty[:OBI_LEVELS].sum())
    x[7] = _imbalance(bid_qty.sum(), ask_qty.sum())
    x[8:11] = bid_bands
    x[11:14] = ask_bands
    for i in range(len(BAND_EDGES)):
        x[14 + i] = _imbalance(bid_bands[i], ask_bands[i])
    return x


class FeatureCalculator:
    """Live features for every instrument: snapshot plus per-instrument history.

    Call ``compute`` once per book update, in arrival order. Untradeable books return
    None and leave the history untouched, matching the recorder, which only stores
    tradeable rows.
    """

    def __init__(self) -> None:
        self._history: dict[BookKey, HistoryState] = {}

    def compute(self, book: OrderBook, recv_ns: int | None = None) -> np.ndarray | None:
        """Live vector aligned with LIVE_FEATURE_NAMES. ``recv_ns`` defaults to
        ``book.last_update_ns``, the timestamp the recorder stores."""
        x = compute_features(book)
        if x is None:
            return None
        state = self._history.get(book.key)
        if state is None:
            state = self._history[book.key] = HistoryState()
        h = state.update(
            book.last_update_ns if recv_ns is None else recv_ns, float(x[2]), x, FEATURE_INDEX,
            book.bid_px, book.bid_qty, book.ask_px, book.ask_qty,
        )
        return np.concatenate((x, h))
