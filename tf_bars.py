"""Complete UTC bins only. Timestamps denote the start of each source minute."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

import numpy as np
import pandas as pd

from audit_rd import DAYS, WORK as RAW
from continuous_data import midnight
from labels_v1 import MINUTE_MS
from prepare import CACHE, OUT, save

DEST = OUT / 'multiframe'
WORK = CACHE / 'multiframe'
TF = {5: '5m', 15: '15m', 60: '1h', 240: '4h', 1440: '1D'}
SHORT = {5: 12, 15: 3}
AGG = dict(
    open=('open', 'first'),
    high=('high', 'max'),
    low=('low', 'min'),
    close=('close', 'last'),
    volume=('volume', 'sum'),
    rd_open=('rd_value', 'first'),
    rd_high=('rd_value', 'max'),
    rd_low=('rd_value', 'min'),
    rd_close=('rd_value', 'last'),
    points=('timestamp', 'size'),
)


def aggregate(raw: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """A missing minute cannot be replaced by another row with the same timestamp."""
    if minutes not in TF:
        raise ValueError('unknown timeframe')
    if raw.duplicated(['symbol', 'timestamp']).any() or (raw.timestamp % MINUTE_MS != 0).any():
        raise ValueError('duplicate or off-grid minute')
    if not np.isfinite(raw[['rd_value', 'open', 'high', 'low', 'close', 'volume']].to_numpy(float)).all():
        raise ValueError('non-finite inputs')
    interval = minutes * MINUTE_MS
    raw = raw.sort_values(['symbol', 'timestamp'])
    bucket = (raw.timestamp // interval * interval).rename('start')
    bins = raw.groupby(['symbol', bucket], sort=False).agg(**AGG).reset_index()
    bins['available'] = bins.start + interval
    bins['complete'] = bins.points == minutes
    # Expose the count for diagnostics, never a partial candle.
    bins.loc[~bins.complete, [k for k in AGG if k != 'points']] = np.nan
    return bins


def build() -> None:
    DEST.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    result: dict[str, Any] = {}
    for size, tf in TF.items():
        parts = []
        for day in DAYS:
            raw = pd.read_pickle(RAW / f'raw_{day}.pkl')
            assert raw.timestamp.between(midnight(day), midnight(day) + 86400000 - 1).all()
            parts.append(aggregate(raw, size))
        frame = pd.concat(parts, ignore_index=True).sort_values(['symbol', 'start'], ignore_index=True)
        path = WORK / f'{tf}.pkl'
        frame.to_pickle(path)
        # Keep the local archive portable without pickle or third-party columnar engines.
        frame.to_csv(DEST / f'{tf}.csv.gz', index=False, compression={'method': 'gzip', 'compresslevel': 1})
        complete = frame.loc[frame.complete]
        runs = (
            complete.symbol.ne(complete.symbol.shift()) | complete.start.diff().ne(size * MINUTE_MS)
        ).cumsum()
        lengths = runs.value_counts()
        result[tf] = dict(
            full=len(complete),
            incomplete=int((~frame.complete).sum()),
            longest=int(lengths.max()),
            nonoverlap_69=int((lengths // 69).sum()),
            symbols=complete.symbol.nunique(),
            sha256=sha256((DEST / f'{tf}.csv.gz').read_bytes()).hexdigest(),
        )
        print(tf, result[tf])
        save(DEST / 'coverage.json', result)
        del parts, frame, complete
    save(
        DEST / 'schema.json',
        dict(
            source=json.loads((OUT / 'dataset-manifest.json').read_text())['sha256'],
            sizes=TF,
            version='multi-1',
            timestamp='UTC ms, start inclusive, available exclusive, after observed close',
            complete='All source minutes present, unique and on grid',
            aggregation=AGG,
            rd_for_model=False,
        ),
    )


if __name__ == '__main__':
    build()
