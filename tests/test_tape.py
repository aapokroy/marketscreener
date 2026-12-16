"""Portable tape and multi-timeframe replay tests with synthetic OHLCV only."""

from __future__ import annotations

import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from lab21.demo_decision import _model, _probabilities, decisions
from labels_v1 import DAY_MS, MINUTE_MS
from stack.tape import export, from_archive, load_tape
from window64 import COLUMNS


class TapeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tape = load_tape()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_synthetic_round_trip(self) -> None:
        self.assertEqual(len(self.tape), 3)
        grid = next(iter(self.tape.values())).timestamp.to_numpy()
        self.assertEqual(len(grid), 650)
        self.assertTrue((np.diff(grid) == MINUTE_MS).all())
        self.assertEqual(grid[0] % MINUTE_MS, 0)
        path = self.root / 'replay.json'
        export(self.tape, path)
        loaded = load_tape(path)
        with self.assertRaises(FileExistsError):
            export(self.tape, path)
        for symbol, frame in self.tape.items():
            self.assertTrue(symbol.startswith('DEMO'))
            self.assertTrue(frame.symbol.eq(symbol).all())
            self.assertEqual(list(frame), ['symbol', 'timestamp', *COLUMNS])
            np.testing.assert_array_equal(frame.timestamp, grid)
            np.testing.assert_array_equal(frame.open.iloc[1:], frame.close.iloc[:-1])
            self.assertGreater(frame.close.diff().min() * -1, 0)
            self.assertGreater(frame.close.diff().max(), 0)
            pd.testing.assert_frame_equal(frame, loaded[symbol], check_exact=True)

    def test_common_interval(self) -> None:
        archive = self.root / 'data.zip'
        with ZipFile(archive, 'w') as stream:
            for i, symbol in enumerate(['001', 'Z']):
                frame = self.tape[f'DEMO{i + 1}'].iloc[:152].copy()
                frame['symbol'] = symbol
                frame['timestamp'] += DAY_MS - 100 * MINUTE_MS
                frame['signal_barrier'] = 'excluded'
                frame.loc[59, 'volume'] = 0.0
                frame = frame.drop([11 + i * 36])
                for day, block in frame.groupby(frame.timestamp // DAY_MS):
                    label = pd.Timestamp(day * DAY_MS, unit='ms', tz='UTC').date()
                    stream.writestr(f'raw/path/{label}/{symbol}.csv', block.iloc[::-1].to_csv(index=False))
        day = date(2026, 10, 22)
        selected = from_archive(archive, ['001', 'Z'], day, 90)
        self.assertEqual(list(selected), ['001', 'Z'])
        for frame in selected.values():
            self.assertEqual(len(frame), 90)
            self.assertEqual(frame.timestamp.iloc[0] % DAY_MS, DAY_MS - 52 * MINUTE_MS)
            self.assertTrue((frame.timestamp.diff().dropna() == MINUTE_MS).all())
            self.assertEqual(frame.volume.iloc[11], 0)
            self.assertNotIn('signal_barrier', frame)
        with self.assertRaisesRegex(ValueError, 'no_continuous_common_interval'):
            from_archive(archive, ['001', 'Z'], day, 105)
        with self.assertRaisesRegex(ValueError, 'no data'):
            from_archive(archive, ['001', 'MISSING'], day, 90)
        with self.assertRaisesRegex(ValueError, 'distinct'):
            from_archive(archive, ['001', '001'], day, 90)

    def test_invalid_tapes(self) -> None:
        path = self.root / 'replay.json'
        export(self.tape, path)
        source = path.read_text()
        data = json.loads(source)
        data['series']['X' * 101] = data['series'].pop('DEMO1')
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'invalid_symbol'):
            load_tape(path)
        data = json.loads(source)
        for series in data['series'].values():
            for row in series:
                row[0] += 253402300800000
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'invalid_timestamps'):
            load_tape(path)
        for pos, value in [(0, 1), (1, float('nan')), (2, 0), (3, -2), (4, 0), (5, False), (6, -1)]:
            data = json.loads(source)
            data['series']['DEMO2'][8][pos] = value
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_tape(path)
        for symbol in ('DEMO1', 'DEMO2'):
            data = json.loads(source)
            for row in data['series'][symbol]:
                row[0] += MINUTE_MS
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'unsynchronized'):
                load_tape(path)

    def test_decisions(self) -> None:
        # All 15 UTC offsets and several symbols in interleaved order.
        frames = list(self.tape.values())
        windows = [frames[i % 3].iloc[i : i + 64] for i in range(30)]
        model = _model()
        self.assertIs(model, _model())
        probs, valid = _probabilities(windows, model)
        self.assertTrue(valid.all())
        calls = decisions(windows)
        for i, w in enumerate(windows):
            scalar = model.score(w, int(w.timestamp.iloc[-1]) + MINUTE_MS)
            self.assertEqual(calls[i], scalar['decision'])
            np.testing.assert_array_equal(probs[i], scalar['probabilities'])
        self.assertEqual(decisions([]), [])
        self.assertEqual(decisions([w.assign(rd_value=-999) for w in windows[::-1]]), calls[::-1])
        zero = windows[0].copy()
        zero[['open', 'high', 'low', 'close']] = 1.0
        self.assertEqual(decisions([windows[0], zero, windows[1]]), [calls[0], None, calls[1]])
        gap = windows[0].copy()
        gap.loc[10, 'timestamp'] += MINUTE_MS
        with self.assertRaises(ValueError):
            decisions([gap])

    def test_rolling_time(self) -> None:
        raw = self.tape['DEMO1']
        windows = [raw.iloc[i : i + 64] for i in range(520)]
        decisions(windows[:1])
        start = perf_counter()
        batch = decisions(windows[:500])
        print(f'500 warm decisions in {perf_counter() - start:.3f} s')
        self.assertEqual(len(batch), 500)
        self.assertEqual(set(batch), {'BUY', 'SELL', None})
        self.assertEqual(decisions(windows), batch + decisions(windows[500:]))


if __name__ == '__main__':
    unittest.main()
