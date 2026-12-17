"""Finite local workload, one client, no API credentials and no external market requests."""

from __future__ import annotations

import os
import time

from locust import HttpUser, constant_pacing, task
from locust.exception import StopUser
from ms_windows import CASES, CYCLES, Windows

SCENARIO = os.environ.get('MS_LOAD_SCENARIO', 'isolated')
if SCENARIO == 'sliding' and int(os.environ.get('MS_MAX_DELAY_MS', '300000')) < 300_000:
    raise ValueError('Sliding mode needs the default five-minute delivery limit')


class SyntheticUser(HttpUser):
    wait_time = constant_pacing(2)
    host = 'http://api:8000'

    def on_start(self) -> None:
        if self.host != 'http://api:8000':
            raise ValueError('This test is limited to the local Compose service')
        self.windows = Windows(SCENARIO)
        self.index = 0

    @task
    def predict(self) -> None:
        cycle, offset = divmod(self.index, len(CASES))
        if cycle == CYCLES:
            raise StopUser
        self.index += 1
        case = CASES[offset]
        now = time.time_ns() // 1_000_000
        # If the next close has not happened yet, wait for the real UTC boundary.
        close = self.windows.next_close(case, now)
        while close > now:
            time.sleep((close - now) / 1000)
            now = time.time_ns() // 1_000_000
        packet = self.windows.request(case, cycle, now)
        expected = {'warmup': 'SKIP', 'duplicate': 'SKIP', 'invalid': 'ERROR'}.get(case, 'OK')
        with self.client.post(
            '/predict',
            json=packet,
            name=f'/predict · {case}',
            allow_redirects=False,
            catch_response=True,
            timeout=(3, 30),
        ) as response:
            if response.status_code != 200:
                response.failure(f'HTTP {response.status_code}')
                return
            try:
                rows = response.json()
            except ValueError:
                response.failure('Invalid JSON response')
                return
            if (
                not isinstance(rows, list)
                or len(rows) != len(packet['items'])
                or any(not isinstance(row, dict) or row.get('status') != expected for row in rows)
            ):
                response.failure(f'Expected {len(packet["items"])} rows with status {expected}')
                return
            reasons = {'warmup': 'gap_detected', 'invalid': 'invalid_matrix', 'duplicate': 'duplicate'}
            if case in reasons and rows[0].get('reason') != reasons[case]:
                response.failure(f'Unexpected reason for {case}')
                return
            for item, row in zip(packet['items'], rows, strict=True):
                if row.get('symbol') != item['symbol']:
                    response.failure('Response order or symbol mismatch')
                    return
                if expected == 'OK' and row.get('windowEndTimestamp') != item['windowEndTimestamp']:
                    response.failure('Unexpected prediction minute')
                    return
                if expected != 'OK':
                    if any(k in row for k in ('predicted_turn_event', 'predicted_turn_state')):
                        response.failure('Unexpected signal for rejected window')
                        return
                    continue
                if row.get('predicted_turn_state') not in ('BUY_HOLD', 'SELL_HOLD', 'NEUTRAL'):
                    response.failure('Missing state')
                    return
                if row.get('event_reason') != 'zero_atr' and row.get('predicted_turn_event') not in (
                    'TURN_UP',
                    'TURN_DOWN',
                    'NO_TURN',
                ):
                    response.failure('Missing event')
                    return
