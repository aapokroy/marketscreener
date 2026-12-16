"""Replay a stream of closed minute bars, independently from the 1m API."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from labels_v1 import MINUTE_MS
from mock_receiver import EVENTS, EXTERNAL
from prepare import OUT, save
from stack.tape import from_archive
from tf_bars import DEST, TF, aggregate
from tf_local import Higher, History
from train import predict

Record = dict[str, Any]


def forecast(history: History, symbol: str, size: int, now: int) -> Record:
    tag = TF[size]
    try:
        bars = history.closed(symbol, size, now)
    except ValueError as error:
        if str(error) != 'insufficient_history_or_gap':
            raise
        return {'status': 'WARMUP', 'reason': str(error), 'required': 64}
    if size > 60:
        return {'status': 'UNAVAILABLE', 'reason': 'no_validated_model'}
    result = Higher('late', size, 'full').score(bars, now)
    meta = json.loads((DEST / f'{tag}_metrics.json').read_text())['late']['full']
    result['state'] = list(EXTERNAL.values())[int(np.argmax(result['direction']))]
    result['event'] = EVENTS[int(predict(np.array([result['turn']]), meta['turn']['cut'])[0]) + 1]
    return dict(status='OK', **result)


def check(archive: Path) -> Record:
    b = from_archive(archive, ['ASTR'], date(2026, 10, 25), 4320)['ASTR']
    now = int(b.timestamp.iat[-1] + MINUTE_MS)
    report: Record = {}
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'history.sqlite'
        stream = History(path)
        for start in range(0, len(b), 60):
            chunk = b.iloc[start : start + 60]
            stream.ingest(chunk.drop(index=4200, errors='ignore'), int(chunk.timestamp.iat[-1]) + MINUTE_MS)
        stream.close()
        stream = History(path)
        for size in (5, 15, 60):
            assert forecast(stream, 'ASTR', size, now)['status'] == 'WARMUP'
        stream.ingest(b.iloc[[4200]], now)
        stream.ingest(b.tail(64), now)
        stream.close()
        stream = History(path)
        for size, tag in TF.items():
            count = min(64, len(b) // size)
            pd.testing.assert_frame_equal(
                stream.closed('ASTR', size, now, count),
                aggregate(b, size).tail(count).reset_index(drop=True),
                check_dtype=False,
            )
            start = perf_counter()
            result = forecast(stream, 'ASTR', size, now)
            elapsed = (perf_counter() - start) * 1000
            assert result['status'] == ('OK' if size <= 60 else 'WARMUP')
            if size <= 60:
                batch = Higher('late', size, 'full').score(aggregate(b, size).tail(count), now)
                for task in ('turn', 'direction'):
                    np.testing.assert_allclose(batch[task], result[task], atol=1e-12, rtol=0)
            report[tag] = dict(result, cold_ms=round(elapsed, 2), verified_bins=count)
        stream.close()
    return report


if __name__ == '__main__':
    sample = check(Path(sys.argv[1]))
    (OUT / 'validation').mkdir(exist_ok=True)
    save(OUT / 'validation/higher.json', sample)
    print(json.dumps(sample, indent=2))
