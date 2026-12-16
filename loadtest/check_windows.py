"""Portable checks of the bounded Locust packet sequence, without HTTP or Locust."""

from __future__ import annotations

import json
import unittest

from ms_windows import CASES, CYCLES, MINUTE, Payload, Windows

START = 1_792_713_600_000


class WindowTest(unittest.TestCase):
    def test_sliding_boundaries(self) -> None:
        for phase in (0, 1, 47_999, 48_000, 59_999):
            with self.subTest(phase=phase):
                source = Windows('sliding')
                previous: dict[str, Payload] = {}
                seen: set[tuple[str, int]] = set()
                now = START + phase
                for cycle in range(CYCLES):
                    for case in CASES:
                        now = max(now, source.next_close(case, now))
                        packet = source.request(case, cycle, now)
                        self.assertLessEqual(packet['generatedAt'], now)
                        first = packet['items'][0]
                        end = first['windowEndTimestamp']
                        self.assertEqual(end - first['windowStartTimestamp'], 63 * MINUTE)
                        self.assertGreaterEqual(packet['generatedAt'], end + MINUTE)
                        self.assertLessEqual(now - end - MINUTE, 5 * MINUTE)
                        if case == 'duplicate':
                            self.assertIs(packet, previous['1'])
                        elif case.isdecimal():
                            self.assertEqual(len(packet['items']), int(case))
                            self.assertEqual(len(first['features']), 64)
                            if case in previous:
                                old = previous[case]['items'][0]
                                self.assertEqual(old['symbol'], first['symbol'])
                                self.assertEqual(old['windowEndTimestamp'] + MINUTE, end)
                                self.assertEqual(old['features'][1:], first['features'][:-1])
                            previous[case] = packet
                            seen.update(
                                (item['symbol'], item['windowEndTimestamp']) for item in packet['items']
                            )
                        now += 2_000
                self.assertEqual(len(seen), 7698)
                self.assertEqual(len({symbol for symbol, _ in seen}), 1283)
                self.assertLess(now - START - phase, 90_000)

    def test_no_future_and_no_stale(self) -> None:
        source = Windows('sliding')
        packet = source.request('1', 0, START)
        close = packet['items'][0]['windowEndTimestamp'] + MINUTE
        for now in (close + MINUTE - 1, close + 6 * MINUTE + 1):
            with self.assertRaises(ValueError):
                source.request('1', 1, now)

    def test_isolated_and_payload_budget(self) -> None:
        for mode in ('isolated', 'sliding'):
            source = Windows(mode)
            first = source.request('1000', 0, START)
            second = source.request('1000', 1, START + 15_000)
            self.assertLess(len(json.dumps(first).encode()), 8 * 1024**2)
            equal = first['items'][0]['symbol'] == second['items'][0]['symbol']
            self.assertEqual(equal, mode == 'sliding')


if __name__ == '__main__':
    unittest.main()
