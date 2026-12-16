"""Small synthetic input generator, shared by Locust and the no-network checks."""

from __future__ import annotations

import json
from pathlib import Path
from secrets import token_hex
from typing import Any

MINUTE = 60_000
CYCLES = 6
CASES = ('1', 'duplicate', 'warmup', 'invalid', '32', '250', '1000')
HERE = Path(__file__).parent
SOURCE = HERE / 'request.json'
if not SOURCE.exists():
    SOURCE = HERE.parent / 'experiment/delivery/mock/request.json'
FIXTURE = json.loads(SOURCE.read_text())
READY = FIXTURE['items'][0]
BARS = [[round(n, 5) for n in row] for row in READY['features']]
# The fixture ends at a trough. Five consecutive future closes allow that event to mature.
for k in range(1, CYCLES):
    opening = BARS[-1][4]
    price = round(opening + 0.1, 5)
    BARS.append([0.0, opening, price, opening, price, float(10 * k)])

Payload = dict[str, Any]


class Windows:
    def __init__(self, mode: str) -> None:
        if mode not in ('isolated', 'sliding'):
            raise ValueError('MS_LOAD_SCENARIO must be isolated or sliding')
        self.sliding = mode == 'sliding'
        self.prefix = 'LOAD' + token_hex(8).upper()
        self.closed: dict[str, int] = {}
        self.last: Payload = {}

    def next_close(self, case: str, now: int) -> int:
        latest = now // MINUTE * MINUTE
        if not self.sliding or not case.isdecimal():
            return latest
        if case in self.closed:
            return self.closed[case] + MINUTE
        # Leave at least 12 seconds before the five-minute cutoff, including for the duplicate.
        offset = 4 if now - latest < 48_000 else 3
        return latest - offset * MINUTE

    def request(self, case: str, cycle: int, now: int) -> Payload:
        if case == 'duplicate':
            return self.last
        if case not in CASES or cycle not in range(CYCLES):
            raise ValueError('Unexpected workload')
        close = self.next_close(case, now)
        if not 0 <= now - close <= 5 * MINUTE:
            raise ValueError('Window outside the delivery period')
        self.closed[case] = close
        shift = cycle if self.sliding and case.isdecimal() else 0
        item = {
            **READY,
            'windowStartTimestamp': close - 64 * MINUTE,
            'windowEndTimestamp': close - MINUTE,
            'features': BARS[shift : shift + 64],
        }
        if case == 'warmup':
            item.update(state='WARMUP', reason='gap_detected', features=[], pointsCollected=0)
        elif case == 'invalid':
            item['features'] = []
        count = int(case) if case.isdecimal() else 1
        series = f'{self.prefix}{CASES.index(case)}{cycle - shift}'
        items = [dict(item, symbol=f'{series}{i:03X}') for i in range(count)]
        self.last = {**FIXTURE, 'generatedAt': now, 'items': items}
        return self.last
