"""Local replay clock. No live credentials and no order transport."""

from __future__ import annotations

import os
import time

import httpx
from prometheus_client import start_http_server

from stack import metrics as met


def tick(client: httpx.Client) -> None:
    for attempt in range(3):
        try:
            with met.upstream.time():
                r = client.post('/internal/tick')
            if r.status_code not in (502, 503, 504) or attempt == 2:
                r.raise_for_status()
                return
        except httpx.TransportError:
            if attempt == 2:
                raise
        time.sleep(0.15 * 2**attempt)


def main() -> None:
    met.configure()
    start_http_server(9101)
    url = os.getenv('MS_API_URL', 'http://127.0.0.1:8000')
    with httpx.Client(base_url=url, timeout=10, trust_env=False) as client:
        while True:
            try:
                with met.collector.time():
                    tick(client)
            except httpx.HTTPError as ex:
                met.log.warning('clock_error', error=type(ex).__name__)
                time.sleep(2)
            time.sleep(0.25)


if __name__ == '__main__':
    main()
