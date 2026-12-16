"""Portable integration and failure checks for the current 1m mock, with synthetic data only."""

from __future__ import annotations

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ds64 import DEFAULT_MAX_DELAY_MS, Payload
from labels_v1 import MINUTE_MS
from mock_receiver import EVENTS, EXTERNAL, MockReceiver

FIXTURES = Path(__file__).parent / 'experiment/delivery/mock'


class MockTest(unittest.TestCase):
    def setUp(self) -> None:
        self.body: Payload = json.loads((FIXTURES / 'request.json').read_text())
        self.now: int = self.body['generatedAt']
        self.item: Payload = self.body['items'][0]
        self.req: Payload = dict(self.body, items=[self.item])
        self.mock = MockReceiver()
        self.addCleanup(self.mock.close)

    def test_synthetic_snapshot(self) -> None:
        got = self.mock.score_envelope(self.body, now_ms=self.now)
        expected = json.loads((FIXTURES / 'response.json').read_text())
        self.assertEqual(len(got), 3)
        for key in ('event_probabilities', 'state_probabilities'):
            actual_p, expected_p = got[0].pop(key), expected[0].pop(key)
            self.assertEqual(set(actual_p), set(expected_p))
            self.assertAlmostEqual(sum(actual_p.values()), 1)
            for name, value in actual_p.items():
                self.assertAlmostEqual(value, expected_p[name], places=10)
        self.assertEqual(got, expected)

    def test_contract(self) -> None:
        self.assertEqual(self.mock.score_envelope(dict(self.req, items=[]), now_ms=self.now), [])
        for change in (
            {'featureColumns': self.req['featureColumns'][::-1]},
            {'timeframe': '5m'},
            {'contractVersion': 'obsolete'},
            {'lookbackSteps': 63},
            {'generatedAt': '2026-10-23'},
            {'generatedAt': self.now + 1},
            {'items': [None]},
        ):
            self.assertEqual(
                self.mock.score_envelope({**self.req, **change}, now_ms=self.now)[0]['status'],
                'ERROR',
            )
        bad = [
            dict(self.item, windowStartTimestamp=self.item['windowStartTimestamp'] - MINUTE_MS),
            dict(self.item, features=self.item['features'][:-1]),
            dict(self.item, reason='gap_detected'),
            dict(self.item, pointsCollected=63),
            dict(self.item, expectedPoints=65),
            dict(self.item, symbol=''),
        ]
        for idx, value in ((0, float('nan')), (1, -3), (3, 0), (5, -1), (2, True)):
            row = deepcopy(self.item)
            row['features'][-1][idx] = value
            bad.append(row)
        warm = dict(self.item, state='WARMUP', reason='gap_detected')
        flat = dict(self.item, features=[[0, 1, 1, 1, 1, 0]] * 64)
        packet = dict(self.req, items=[*bad, warm, flat, self.item, self.item])
        out = self.mock.score_envelope(packet, now_ms=self.now)
        self.assertEqual([r['status'] for r in out], ['ERROR'] * len(bad) + ['SKIP', 'OK', 'SKIP', 'SKIP'])
        self.assertEqual(out[-3]['event_reason'], 'zero_atr')
        self.assertEqual(out[-1]['reason'], 'duplicate')
        for r in out:
            if r['status'] != 'OK':
                self.assertLessEqual(set(r), {'status', 'contractVersion', 'symbol', 'reason'})

    def test_boundaries(self) -> None:
        for generated, received, reason in (
            (-1, -1, 'open_bar'),
            (-1, 60_000, 'open_bar'),
            (0, DEFAULT_MAX_DELAY_MS + 1, 'model_delay_exceeded'),
            (0, 14 * MINUTE_MS + 1, 'stale_data'),
        ):
            packet = dict(self.req, generatedAt=self.now + generated)
            out = self.mock.score_envelope(packet, now_ms=self.now + received)
            self.assertEqual((out[0]['status'], out[0]['reason']), ('SKIP', reason))
        latest = self.now + DEFAULT_MAX_DELAY_MS
        self.assertEqual(self.mock.score_envelope(self.req, now_ms=latest)[0]['status'], 'OK')
        with closing(MockReceiver(max_delay_ms=20 * MINUTE_MS)) as other:
            end = self.item['windowEndTimestamp']
            late = other.score_envelope(self.req, now_ms=end + 15 * MINUTE_MS + 1)
            self.assertEqual(late[0]['reason'], 'stale_data')
            self.assertEqual(other.score_envelope(self.req, now_ms=end + 15 * MINUTE_MS)[0]['status'], 'OK')
        with self.assertRaises(ValueError):
            MockReceiver(max_delay_ms=-1)

    def test_receipt_and_model_clocks(self) -> None:
        with closing(MockReceiver(clock_ms=lambda: self.now + 210)) as mock:
            row = mock.score_envelope(self.req, now_ms=self.now + 200)[0]
            self.assertEqual(row['ageFromCloseMs'], 200)
            self.assertEqual(row['generatedAt'], self.now)
            self.assertEqual(row['windowCloseTimestamp'], self.now)
            self.assertEqual(row['receivedAt'], self.now + 200)
            self.assertEqual(row['createdAt'], self.now + 210)

    def test_input_only(self) -> None:
        original = self.mock.score_envelope(self.req, now_ms=self.now)[0]
        changed = deepcopy(self.req)
        for row in changed['items'][0]['features']:
            row[0] = 123456
        with closing(MockReceiver()) as other:
            self.assertEqual(other.score_envelope(changed, now_ms=self.now)[0], original)
        zero_volume = deepcopy(self.item)
        zero_volume['features'][-1][-1] = 0
        zero_volume['symbol'] = '001DEMO'
        packet = dict(self.req, items=[zero_volume])
        result = self.mock.score_envelope(packet, now_ms=self.now)[0]
        self.assertEqual(result['symbol'], '001DEMO')
        self.assertNotEqual(result['processingId'], original['processingId'])

    def test_no_partial_success(self) -> None:
        with patch.object(self.mock.direction, 'predict', side_effect=ValueError('bad input')):
            row = self.mock.score_envelope(self.req, now_ms=self.now)[0]
            self.assertEqual(row['reason'], 'model_error')
            self.assertNotIn('event_probabilities', row)
        with patch.object(
            self.mock.turn,
            'predict',
            return_value={'probabilities': [1, 1, 1], 'classes': [-1, 0, 1], 'prediction': 0},
        ):
            self.assertEqual(
                self.mock.score_envelope(self.req, now_ms=self.now)[0]['reason'], 'model_error'
            )
        ok = self.mock.score_envelope(self.req, now_ms=self.now)[0]
        self.assertEqual(tuple(ok['event_probabilities']), EVENTS)
        self.assertEqual(tuple(ok['state_probabilities']), tuple(EXTERNAL.values()))
        self.mock.close()
        self.assertEqual(self.mock.score_envelope(self.req, now_ms=self.now)[0]['reason'], 'receipt_error')

    def test_restart_parallel_replay(self) -> None:
        with TemporaryDirectory() as path:
            db = str(Path(path) / 'dedup.sqlite')
            with closing(MockReceiver(db_path=db)) as first, closing(MockReceiver(db_path=db)) as second:
                with ThreadPoolExecutor(max_workers=3) as pool:
                    jobs = [
                        pool.submit(mock.score_envelope, self.req, now_ms=self.now)
                        for mock in (first, second, first)
                    ]
                self.assertCountEqual([j.result()[0]['status'] for j in jobs], ['OK', 'SKIP', 'SKIP'])
            with closing(MockReceiver(db_path=db)) as restarted:
                self.item['features'][-1][4] += 0.02
                self.assertEqual(
                    restarted.score_envelope(self.req, now_ms=self.now)[0]['reason'], 'duplicate'
                )


if __name__ == '__main__':
    unittest.main()
