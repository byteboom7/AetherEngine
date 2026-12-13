"""History features: live (incremental) and training-time (vectorised) paths must agree, and be causal."""

from datetime import date, datetime, time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.features.calculator import FEATURE_NAMES, LIVE_FEATURE_NAMES, FeatureCalculator
from src.features.history import HISTORY_FEATURES, HISTORY_INDEX, add_history
from src.features.orderbook import BookRegistry, OrderBook
from src.pipeline.recorder import IST
from tests.synth import SynthMarket

H = HISTORY_INDEX
REAL_DATA = Path(__file__).resolve().parents[1] / "data"


def _ns(day: date, hh: int, mm: int, ss: float = 0.0) -> int:
    return int(datetime.combine(day, time(hh, mm), tzinfo=IST).timestamp() * 1e9) + int(ss * 1e9)


def _replay_live(frame: pl.DataFrame) -> np.ndarray:
    """Feed recorded rows, in order, through the live calculator via real OrderBooks."""
    calc = FeatureCalculator()
    books: dict[int, OrderBook] = {}
    cols = {c: frame[c].to_numpy() for c in ("bid_px", "bid_qty", "ask_px", "ask_qty")}
    out = []
    for i, (ns, sid) in enumerate(zip(frame["recv_ns"].to_list(), frame["security_id"].to_list())):
        book = books.setdefault(sid, OrderBook(1, sid))
        book.bid_px[:], book.bid_qty[:] = cols["bid_px"][i], cols["bid_qty"][i]
        book.ask_px[:], book.ask_qty[:] = cols["ask_px"][i], cols["ask_qty"][i]
        book.bid_ns = book.ask_ns = ns
        x = calc.compute(book)
        assert x is not None, "recorded rows are tradeable by construction"
        out.append(x.copy())
    return np.array(out)


def _assert_agree(live: np.ndarray, derived: pl.DataFrame) -> None:
    ref = derived.select(LIVE_FEATURE_NAMES).to_numpy()
    assert live.shape == ref.shape
    # Snapshot part is the same function; history uses identical accumulation order.
    err = np.abs(live - ref) / np.maximum(1.0, np.abs(ref))
    worst = {n: float(e) for n, e in zip(LIVE_FEATURE_NAMES, err.max(axis=0)) if e > 1e-9}
    assert not worst, f"live and derived features differ: {worst}"


def _synthetic_frame() -> pl.DataFrame:
    """Two instruments interleaved over two IST sessions, recorded like the engine does."""
    rows = []
    books = BookRegistry()
    calc = FeatureCalculator()
    live = []
    rng = np.random.default_rng(3)
    markets = {1333: SynthMarket(1, 1333), 2885: SynthMarket(2, 2885, mid=250.0)}
    for day in (date(2026, 10, 20), date(2026, 10, 21)):
        ns = _ns(day, 9, 15)
        for _ in range(1500):
            sid = 1333 if rng.random() < 0.6 else 2885
            for update in markets[sid].updates(ns):
                book = books.apply(update)
            x = calc.compute(book)
            if x is not None:
                live.append(x.copy())
                rows.append({
                    "recv_ns": book.last_update_ns, "security_id": sid,
                    **{n: x[i] for i, n in enumerate(FEATURE_NAMES)},
                    "bid_px": book.bid_px.copy(), "bid_qty": book.bid_qty.copy(),
                    "ask_px": book.ask_px.copy(), "ask_qty": book.ask_qty.copy(),
                })
            ns += int((rng.exponential(0.3) + 0.001) * 1e9)
    frame = pl.DataFrame(rows).with_columns(
        pl.col(c).list.to_array(20) for c in ("bid_px", "bid_qty", "ask_px", "ask_qty")
    )
    return frame, np.array(live)


def test_live_calculator_matches_training_derivation_on_synthetic_sessions():
    frame, live = _synthetic_frame()
    derived = add_history(frame.with_row_index("row")).sort("row")
    _assert_agree(live, derived)


@pytest.mark.slow
@pytest.mark.skipif(not REAL_DATA.is_dir(), reason="no recorded sessions in data/")
def test_live_calculator_matches_training_derivation_on_recorded_session():
    """A real recorded session (first ~25 minutes, a few instruments), replayed row by row."""
    day = sorted(p for p in REAL_DATA.iterdir() if p.is_dir())[-1]
    files = sorted(day.glob("*.parquet"))[:25]
    frame = pl.read_parquet(files)
    sids = frame["security_id"].unique().sort().to_list()[:4]
    frame = frame.filter(pl.col("security_id").is_in(sids)).with_row_index("row")
    live = _replay_live(frame)
    derived = add_history(frame).sort("row")
    _assert_agree(live, derived)


def test_history_is_causal_and_per_instrument():
    frame, _ = _synthetic_frame()
    frame = frame.with_row_index("row")
    base = add_history(frame).sort("row").select(HISTORY_FEATURES).to_numpy()
    cut = len(frame) // 3
    # Scramble every later row of one instrument and drop every later row of the other.
    later = pl.col("row") >= cut
    scrambled = frame.with_columns(
        pl.when(later).then(pl.col("mid_price") * 1.01).otherwise(pl.col("mid_price")).alias("mid_price"),
        pl.when(later).then(-pl.col("obi_l1")).otherwise(pl.col("obi_l1")).alias("obi_l1"),
    ).filter(~(later & (pl.col("security_id") == 2885)))
    again = add_history(scrambled).sort("row").select(HISTORY_FEATURES).to_numpy()
    np.testing.assert_array_equal(again[:cut], base[:cut])
    # Removing one instrument entirely leaves the other's history unchanged.
    alone = add_history(frame.filter(pl.col("security_id") == 1333)).sort("row")
    mask = (frame["security_id"] == 1333).to_numpy()
    np.testing.assert_array_equal(alone.select(HISTORY_FEATURES).to_numpy(), base[mask])


def test_history_resets_at_ist_session_boundary():
    frame, live = _synthetic_frame()
    ns = frame["recv_ns"].to_numpy()
    sid = frame["security_id"].to_numpy()
    day2 = _ns(date(2026, 10, 21), 0, 0)
    for s in (1333, 2885):
        first = np.flatnonzero((sid == s) & (ns >= day2))[0]
        h = live[first, len(FEATURE_NAMES):]
        assert h[H["ticks_5s"]] == 1 and h[H["ret_30s"]] == 0 and h[H["ofi1_t20"]] == 0
        assert h[H["age_mid"]] == 0 and h[H["d_obi_l1_t20"]] == 0


def test_order_flow_imbalance_by_hand():
    """CKS OFI at L1: bid queue grows by 50, then the ask price drops a tick (new ask qty 80)."""
    def update(side, px, qty, ns):
        prices = [px - i * 0.05 for i in range(20)] if side == "bid" else [px + i * 0.05 for i in range(20)]
        return {"kind": "depth", "side": side, "exchange_segment": 1, "security_id": 7, "sequence": 0,
                "recv_ns": ns, "prices": prices, "quantities": [qty] + [100] * 19, "orders": [1] * 20}

    t0 = _ns(date(2026, 10, 20), 10, 0)
    books, calc = BookRegistry(), FeatureCalculator()
    books.apply(update("bid", 100.00, 100, t0))
    calc.compute(books.apply(update("ask", 100.10, 200, t0)))
    x1 = calc.compute(books.apply(update("bid", 100.00, 150, t0 + 10**8)))
    x2 = calc.compute(books.apply(update("ask", 100.05, 80, t0 + 2 * 10**8)))
    o = len(FEATURE_NAMES)
    # tick 1: e = +50 (bid queue grew); depth 150 + 200
    assert x1[o + H["ofi1_t1"]] == pytest.approx(50 / 350)
    # tick 2: ask improved -> e = -80; window of 5 ticks covers all three rows: (0 + 50 - 80) / (300 + 350 + 230)
    assert x2[o + H["ofi1_t1"]] == pytest.approx(-80 / 230)
    assert x2[o + H["ofi1_t5"]] == pytest.approx(-30 / 880)
    assert x2[o + H["ticks_1s"]] == 3
    assert x2[o + H["age_bid"]] == pytest.approx(0.2) and x2[o + H["age_ask"]] == 0
    assert x2[o + H["spread_ticks"]] == 1
