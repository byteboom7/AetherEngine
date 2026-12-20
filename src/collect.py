"""Unattended recorder for one NSE session; meant to be started by a scheduler.

    python -m src.collect

Waits for 09:15 IST, fetches the day's Dhan token, records 20-level depth to
``data/<IST date>/`` until 15:30 and exits. A stalled feed or rejected session is
restarted with a fresh token.

On holidays Dhan still accepts the connection and sends a few stale quotes, so
nothing is written until the update rate looks like an open market.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from datetime import time as clock
from pathlib import Path
from typing import Final

from .feed.binary_parser import FeedMessage
from .feed.token_api import TokenError
from .feed.websocket_client import DepthFeedClient, FeedConfig, FeedFatalError
from .main import Engine, _flusher, _status_logger
from .pipeline.recorder import IST, ParquetRecorder

logger = logging.getLogger("collector")

MARKET_OPEN: Final = clock(9, 15)
MARKET_CLOSE: Final = clock(15, 30)


@dataclass(frozen=True, slots=True)
class Settings:
    data_dir: Path
    opens: datetime
    closes: datetime
    live_rows: int = 500  # rows that prove the market is open (40 symbols give ~100/s)
    live_within_s: float = 600.0  # give up as a holiday after this long connected without them
    stall_s: float = 120.0
    retry_s: float = 15.0  # doubles per consecutive failure
    max_retry_s: float = 300.0
    max_failures: int = 10
    poll_s: float = 1.0


def _now() -> datetime:
    return datetime.now(IST)


async def _wait_until(when: datetime) -> None:
    # Short sleeps against the wall clock, so a suspended PC doesn't overshoot.
    while (left := (when - _now()).total_seconds()) > 0:
        await asyncio.sleep(min(left, 30.0))


async def collect(cfg: Settings) -> int:
    """Record one session and return the rows written (0 if the market was closed)."""
    if _now() >= cfg.closes:
        logger.info("Session already over (closes %s); nothing to do", cfg.closes)
        return 0
    if _now() < cfg.opens:
        logger.info("Waiting for market open at %s", cfg.opens)
        await _wait_until(cfg.opens)

    queue: asyncio.Queue[FeedMessage] = asyncio.Queue(maxsize=10_000)
    recorder = ParquetRecorder(cfg.data_dir)
    engine = Engine(queue, None, recorder)
    workers = [asyncio.create_task(engine.run(), name="engine")]
    live = False
    connected_s = 0.0
    failures = 0

    def check_workers() -> None:
        for task in workers:
            if task.done():
                task.result()  # re-raises the crash
                raise RuntimeError(f"{task.get_name()} stopped unexpectedly")

    try:
        while _now() < cfg.closes:
            client: DepthFeedClient | None = None
            feed: asyncio.Task | None = None
            status: asyncio.Task | None = None
            rows_before = engine.feature_updates
            try:
                # Re-read on every restart: the old token may have been replaced.
                config = await asyncio.to_thread(FeedConfig.from_env)
                client = DepthFeedClient(config, queue)
                feed = asyncio.create_task(client.run(), name="feed")
                status = asyncio.create_task(_status_logger(engine, client.stats, 60.0))
                logger.info("Connecting for %d instruments", len(config.instruments))
                last_poll = last_frame = time.monotonic()
                seen_frames = 0
                while _now() < cfg.closes:
                    await asyncio.wait({feed}, timeout=cfg.poll_s)
                    check_workers()
                    if feed.done():
                        feed.result()
                        raise FeedFatalError("Feed ended unexpectedly")
                    now = time.monotonic()
                    if client.stats.connected:
                        connected_s += now - last_poll
                    last_poll = now
                    if client.stats.frames != seen_frames:
                        seen_frames, last_frame = client.stats.frames, now
                    if not live and engine.feature_updates >= cfg.live_rows:
                        live = True
                        workers.append(asyncio.create_task(_flusher(recorder, 60.0), name="flusher"))
                        logger.info("Market is live; recording to %s", cfg.data_dir)
                    if not live and connected_s >= cfg.live_within_s:
                        logger.info("Only %d updates so far: market looks closed, nothing saved",
                                    engine.feature_updates)
                        return 0
                    if live and now - last_frame >= cfg.stall_s:
                        raise FeedFatalError(f"No data for {cfg.stall_s:.0f}s")
            except (FeedFatalError, TokenError) as exc:
                if isinstance(exc, TokenError) and exc.fatal:
                    raise
                failures = 1 if engine.feature_updates - rows_before >= cfg.live_rows else failures + 1
                if failures >= cfg.max_failures:
                    raise
                delay = min(cfg.retry_s * 2 ** (failures - 1), cfg.max_retry_s)
                logger.warning("%s; retrying with a fresh token in %.0fs", exc, delay)
            else:
                break
            finally:
                if status is not None:
                    status.cancel()
                if client is not None and feed is not None:
                    await client.stop()
                    await asyncio.wait({feed}, timeout=5)
                    feed.cancel()
                    await asyncio.gather(feed, return_exceptions=True)
            # Outside the handler so the old connection is closed before waiting.
            left = (cfg.closes - _now()).total_seconds()
            await asyncio.sleep(max(0.0, min(delay, left)))
            check_workers()
    finally:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        if live:
            engine.drain()
            await recorder.flush()  # also waits for a write already in progress
            logger.info("Saved %d rows in %d files", recorder.rows_written, recorder.files_written)
    if not live:
        logger.warning("Session ended before the market looked live; nothing saved")
    return recorder.rows_written


def _keep_awake() -> None:
    """Stop Windows idle sleep while this process runs; the screen may still turn off."""
    if sys.platform == "win32":
        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(es_continuous | es_system_required))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    args = parser.parse_args()

    today = _now().date()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.FileHandler(args.log_dir / f"collector-{today}.log", encoding="utf-8")
    ]
    if sys.stderr is not None:  # None under pythonw
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO, handlers=handlers, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    _keep_awake()
    try:
        asyncio.run(collect(Settings(
            data_dir=args.data_dir,
            opens=datetime.combine(today, MARKET_OPEN, IST),
            closes=datetime.combine(today, MARKET_CLOSE, IST),
        )))
    except KeyboardInterrupt:
        logger.info("Interrupted")
    except (FeedFatalError, TokenError, ValueError) as exc:
        logger.error("Collection failed: %s", exc)
        sys.exit(1)
    except Exception:
        logger.exception("Collector crashed")
        sys.exit(1)


if __name__ == "__main__":
    main()
