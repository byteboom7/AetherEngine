"""Token API client and the unattended collector, against local mock servers."""

import asyncio
import json
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import polars as pl
import pytest
from websockets.asyncio.server import serve

import src.feed.websocket_client as wc
from src.collect import Settings, collect
from src.feed.token_api import TokenError, fetch_token
from src.pipeline.recorder import IST
from tests.conftest import mock_dhan
from tests.synth import SynthMarket, disconnect_packet


@contextmanager
def token_server(*statuses):
    """Answers with each status in turn, then 200 with a new token (tok1, tok2, ...) each time."""
    pending, keys, issued = list(statuses), [], []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            keys.append(self.headers["x-api-key"])
            status = pending.pop(0) if pending else 200
            body = {"error": "no"}
            if status == 200:
                issued.append(f"tok{len(issued) + 1}")
                body = {"clientId": "1000", "accessToken": issued[-1], "expiresAt": "2030-01-01T00:00:00.000Z"}
            self.send_response(status)
            self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/", keys
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def env(monkeypatch):
    # Set to empty rather than deleted, so load_dotenv cannot refill them from a real .env.
    monkeypatch.setenv("DHAN_CLIENT_ID", "")
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", "")
    monkeypatch.setenv("DHAN_INSTRUMENTS", "NSE_EQ:1333")
    monkeypatch.setenv("PROFNITT_API_KEY", "key")

    def point_at(token_url, feed_url):
        monkeypatch.setenv("PROFNITT_TOKEN_URL", token_url)
        monkeypatch.setattr(wc, "DEPTH_ENDPOINT", feed_url)
    return point_at


def settings(tmp_path, seconds, **kw):
    now = datetime.now(IST)
    defaults = dict(live_rows=20, live_within_s=30.0, retry_s=0.05, poll_s=0.05)
    return Settings(tmp_path, now, now + timedelta(seconds=seconds), **(defaults | kw))


def test_fetch_token_retries_503_and_hides_token():
    with token_server(503, 500) as (url, keys):
        token = fetch_token(url, "key")
    assert (token.client_id, token.access_token) == ("1000", "tok1")
    assert keys == ["key"] * 3
    assert "tok1" not in repr(token)


def test_bad_api_key_fails_at_once():
    with token_server(401) as (url, keys):
        with pytest.raises(TokenError) as err:
            fetch_token(url, "secret-key")
    assert err.value.fatal and len(keys) == 1 and "secret-key" not in str(err.value)


def test_explicit_dhan_token_wins(env, monkeypatch):
    monkeypatch.setenv("DHAN_CLIENT_ID", "7")
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", "mine")
    with token_server() as (url, keys):
        env(url, "ws://unused")
        config = wc.FeedConfig.from_env()
    assert (config.client_id, config.access_token, keys) == ("7", "mine", [])


def test_records_until_close(env, tmp_path):
    async def scenario():
        async with mock_dhan() as (feed_url, received):
            with token_server() as (url, _):
                env(url, feed_url)
                return await collect(settings(tmp_path, 2)), received

    rows, received = asyncio.run(scenario())
    assert rows > 20
    assert len(pl.read_parquet(list(tmp_path.rglob("*.parquet")))) == rows
    assert [m["RequestCode"] for m in received] == [23, 12]


def test_holiday_trickle_is_not_saved(env, tmp_path):
    async def scenario():
        async with mock_dhan(hz=4) as (feed_url, _):
            with token_server() as (url, _):
                env(url, feed_url)
                return await collect(settings(tmp_path, 30, live_rows=1000, live_within_s=0.5))

    assert asyncio.run(asyncio.wait_for(scenario(), 10)) == 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["rejected", "stalled"])
def test_restarts_with_a_fresh_token(env, tmp_path, failure):
    paths = []

    async def handler(ws):
        paths.append(ws.request.path)
        await ws.recv()
        market = SynthMarket(7)
        first = len(paths) == 1
        if first and failure == "rejected":
            await ws.send(disconnect_packet(807))
            await ws.wait_closed()
            return
        sent = 0
        while not (first and sent == 40):
            await ws.send(market.frame())
            sent += 1
            await asyncio.sleep(0.01)
        await ws.wait_closed()

    async def scenario():
        async with serve(handler, "127.0.0.1", 0) as server:
            with token_server() as (url, _):
                env(url, f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/")
                return await collect(settings(tmp_path, 4, stall_s=0.5))

    assert asyncio.run(scenario()) > 20
    assert len(paths) == 2 and "token=tok1" in paths[0] and "token=tok2" in paths[1]


def test_does_nothing_after_close(env, tmp_path):
    assert asyncio.run(collect(settings(tmp_path, -1))) == 0
