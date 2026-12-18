"""Portable replay parity checks. Synthetic candles, in-memory receiver, no historical cache."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from mock_receiver import MockReceiver
from score_period import Payload, predict_chunk, read_archive, score

MINUTE = 60_000
DAY = 1440 * MINUTE
MIDNIGHT = int(pd.Timestamp('2020-06-02', tz='UTC').value // 1_000_000)
START = MIDNIGHT - 74 * MINUTE
FIELDS = ['rd_value', 'open', 'high', 'low', 'close', 'volume']


def synthetic(symbol: str, length: int) -> pd.DataFrame:
    """An uninterrupted triangular wave, a second contract with one gap, and a flat control."""
    i = np.arange(length, dtype='int64')
    phase = i + (4 if symbol == 'Q' else 0)
    close = 112.0 - np.abs(phase % 18 - 9) * 0.5 + (phase * 11 % 7) * 0.125
    width = np.full(length, 0.125)
    volume = (i * 13 % 19).astype(float)
    if symbol == 'ZERO':
        close.fill(5)
        width.fill(0)
        volume.fill(0)
    opening = np.r_[close[0], close[:-1]]
    bars = pd.DataFrame(
        {
            'symbol': symbol,
            'timestamp': START + i * MINUTE,
            'rd_value': i * 0.125,
            'open': opening,
            'high': np.maximum(close, opening) + width,
            'low': np.minimum(close, opening) - width,
            'close': close,
            'volume': volume,
        }
    )
    return bars.drop(75) if symbol == 'Q' else bars


def envelope(window: pd.DataFrame) -> Payload:
    end = int(window.timestamp.iloc[-1])
    item = {
        'symbol': window.symbol.iloc[-1],
        'state': 'READY',
        'reason': None,
        'pointsCollected': len(window),
        'expectedPoints': 64,
        'windowStartTimestamp': int(window.timestamp.iloc[0]),
        'windowEndTimestamp': end,
        'features': window[FIELDS].to_numpy(float).tolist(),
    }
    return {
        'contractVersion': 'model-window-64x6-v1',
        'timeframe': '1m',
        'lookbackSteps': 64,
        'featureColumns': FIELDS,
        'generatedAt': end + MINUTE,
        'items': [item],
    }


class PeriodTest(unittest.TestCase):
    def setUp(self) -> None:
        self.receiver = MockReceiver(legacy=True)
        self.addCleanup(self.receiver.close)
        self.bars = pd.concat(
            [synthetic('001', 135), synthetic('Q', 155), synthetic('ZERO', 76)],
            ignore_index=True,
        )

    def test_batch_and_independent_envelopes(self) -> None:
        self.assertEqual(self.receiver.turn.name, 'turn_aligned')
        batch = predict_chunk(self.bars, self.receiver).set_index(['symbol', 'ts'], verify_integrity=True)
        # 64 consecutive history bars and five confirmation bars, independently enumerated.
        eligible = {'001': range(63, 130), 'Q': [*range(63, 70), *range(139, 150)], 'ZERO': range(63, 71)}
        expected = {(s, START + i * MINUTE) for s, offsets in eligible.items() for i in offsets}
        self.assertEqual(set(batch.index), expected)
        self.assertIn(('001', MIDNIGHT), expected)
        self.assertEqual(set(batch.candidate), {-1, 0, 1})
        self.assertEqual(set(batch.turn), {-1, 0, 1})
        self.assertEqual(set(batch.direction), {-1, 0, 1})
        for symbol, raw in self.bars.groupby('symbol'):
            history = raw.set_index('timestamp', drop=False)
            for i in eligible[symbol]:
                end = START + i * MINUTE
                row = batch.loc[(symbol, end)]
                window = history.loc[end - 63 * MINUTE : end]
                (result,) = self.receiver.score_envelope(envelope(window), now_ms=end + MINUTE)
                self.assertEqual(result['contractVersion'], 'marketscreener-mock-1m-v2')
                self.assertNotIn('decision', result)
                self.assertEqual(result['status'], 'OK')
                state = ('SELL_HOLD', 'NEUTRAL', 'BUY_HOLD')[int(row.direction) + 1]
                self.assertEqual(result['predicted_turn_state'], state)
                if symbol == 'ZERO':
                    self.assertEqual(row.ty, 9)
                    self.assertEqual(result['event_reason'], 'zero_atr')
                    self.assertIsNone(result['predicted_turn_event'])
                    self.assertIsNone(result['event_probabilities'])
                    self.assertIn(state, result['state_probabilities'])
                    continue
                self.assertEqual((result['symbol'], result['windowEndTimestamp']), (symbol, end))
                self.assertEqual(result['price'], window.close.iloc[-1])
                event = ('TURN_DOWN', 'NO_TURN', 'TURN_UP')[int(row.turn) + 1]
                self.assertEqual(result['predicted_turn_event'], event)
                p = result['state_probabilities']
                q = result['event_probabilities']
                np.testing.assert_allclose(
                    [
                        p['SELL_HOLD'],
                        p['NEUTRAL'],
                        p['BUY_HOLD'],
                        q['TURN_DOWN'],
                        q['NO_TURN'],
                        q['TURN_UP'],
                    ],
                    [
                        row.down,
                        1 - row.down - row.up,
                        row.up,
                        row.prob if row.candidate == -1 else 0,
                        1 - row.prob,
                        row.prob if row.candidate == 1 else 0,
                    ],
                    rtol=1e-11,
                    atol=1e-12,
                )

    def test_future_and_outside_history(self) -> None:
        raw = synthetic('001', 135)
        original = predict_chunk(raw, self.receiver).set_index('ts')
        end = int(original.loc[(original.ty != 0) & (original.index >= MIDNIGHT)].index[0])
        modified = raw.copy()
        # Reverse the confirming swing into a continuation. The label must change.
        value = 200.0 if original.loc[end, 'ty'] == -1 else 40.0
        modified.loc[raw.timestamp > end, ['open', 'high', 'low', 'close']] = value
        modified.loc[raw.timestamp > end, 'volume'] = 9999
        altered = predict_chunk(modified, self.receiver).set_index('ts')
        self.assertNotEqual(altered.loc[end, 'ty'], original.loc[end, 'ty'])
        predictions = ['direction', 'up', 'down', 'turn', 'prob', 'candidate']
        pd.testing.assert_frame_equal(
            original.loc[:end, predictions], altered.loc[:end, predictions], check_exact=True
        )
        modified.loc[raw.timestamp < end - 63 * MINUTE, ['open', 'high', 'low', 'close']] = 999
        modified['rd_value'] = -1e5
        outside = predict_chunk(modified, self.receiver).set_index('ts')
        pd.testing.assert_series_equal(
            original.loc[end, predictions], outside.loc[end, predictions], check_exact=True
        )

    def test_unsorted_chunk(self) -> None:
        # Interleave symbols and reverse minute order, retaining the non-sequential source index.
        shuffled = self.bars.sort_values(['timestamp', 'symbol'], ascending=False)
        expected = predict_chunk(self.bars, self.receiver)
        actual = predict_chunk(shuffled, self.receiver)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    def test_archive_and_support(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'two_dates.zip'
            with ZipFile(path, 'w') as archive:
                rows = self.bars.iloc[::-1].assign(signal_barrier=999)
                for day, group in rows.groupby(rows.timestamp // DAY, sort=False):
                    archive.writestr(f'{day}.csv', group.to_csv(index=False))
            loaded = read_archive(path, MIDNIGHT - DAY, MIDNIGHT + DAY)
            pd.testing.assert_frame_equal(loaded, self.bars)
            with self.assertRaisesRegex(ValueError, 'missing entire UTC dates'):
                read_archive(path, MIDNIGHT - DAY, MIDNIGHT + 2 * DAY)
        report = score(loaded, self.receiver)
        json.dumps(report, allow_nan=False)
        self.assertEqual(set(report['days']), {'2020-06-01', '2020-06-02'})
        overall = report['overall']
        self.assertEqual(overall['direction']['direction']['n'], 93)
        self.assertEqual(overall['joint_skipped_zero_atr'], 8)
        self.assertEqual(overall['direction_joint']['n'], 85)
        self.assertEqual(overall['turn']['turn']['n'], 85)
        self.assertEqual(report['excluded_support'], len(self.bars) - 93)
        self.assertTrue(predict_chunk(loaded.iloc[:68], self.receiver).empty)
        with self.assertRaisesRegex(ValueError, 'no complete windows'):
            score(loaded.iloc[:68], self.receiver)


if __name__ == '__main__':
    unittest.main()
