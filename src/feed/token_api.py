"""Fetches the shared Dhan access token from the ProfNITT token API.

The token is regenerated at about 07:00 IST every day. It is only ever held in
memory: never log it or write it to disk.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Final

ATTEMPTS: Final = 4
MAX_RETRY_WAIT_S: Final = 30.0


class TokenError(RuntimeError):
    """No token could be fetched. ``fatal`` means retrying with this API key cannot help."""

    def __init__(self, message: str, fatal: bool = False) -> None:
        super().__init__(message)
        self.fatal = fatal


@dataclass(frozen=True, slots=True)
class DhanToken:
    client_id: str
    access_token: str = field(repr=False)


def _retry_wait(header: str | None) -> float:
    try:
        return min(max(float(header or 5), 0.0), MAX_RETRY_WAIT_S)
    except ValueError:
        return 5.0


def fetch_token(url: str, api_key: str, timeout_s: float = 30.0) -> DhanToken:
    """Blocking fetch; retries network errors and 5xx, honouring Retry-After."""
    request = urllib.request.Request(
        url, headers={"x-api-key": api_key, "Accept": "application/json", "User-Agent": "python-client"}
    )
    problem = ""
    for attempt in range(ATTEMPTS):
        wait = 5.0
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                data = json.load(response)
            return DhanToken(str(data["clientId"]), data["accessToken"])
        except urllib.error.HTTPError as exc:
            problem = f"Token API returned HTTP {exc.code}"
            if exc.code < 500:
                raise TokenError(f"{problem}; check PROFNITT_API_KEY", fatal=True) from None
            wait = _retry_wait(exc.headers.get("Retry-After"))
        except OSError as exc:  # DNS, refused, timeout
            problem = f"Token API unreachable: {exc}"
        except (ValueError, KeyError, TypeError):
            problem = "Token API sent an unexpected response"
        if attempt < ATTEMPTS - 1:
            time.sleep(wait)
    raise TokenError(problem)
