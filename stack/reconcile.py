"""Read-only comparison of published v1 snapshots with a daily export. No quote is replaced."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sqlalchemy import Connection, and_, select

from labels_v1 import DAY_MS, HISTORY, MINUTE_MS
from stack import schema as s
from stack.db import Record, connect
from stack.engine import Engine
from stack.storage import frame
from stack.tape import FIELDS, _validate
from window64 import COLUMNS

# Suppress parser round-off only. Tick size cannot be inferred from this file.
RELATIVE_TOLERANCE = 1e-12


def read_prices(path: Path, start: int, symbols: set[str]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    with ZipFile(path) as archive:
        for entry in archive.infolist():
            name = PurePosixPath(entry.filename)
            if name.suffix != '.csv' or name.stem not in symbols:
                continue
            try:
                midnight = (date.fromisoformat(name.parent.name) - date(1970, 1, 1)).days * DAY_MS
            except ValueError:
                continue
            if midnight not in (start - DAY_MS, start):
                continue
            with archive.open(entry) as csv:
                data = pd.read_csv(
                    csv, usecols=['symbol', *FIELDS], dtype={'symbol': str}, keep_default_na=False
                )
            ordered = data[['symbol', *FIELDS]]
            _validate(name.stem, ordered)
            if not ordered.timestamp.between(midnight, midnight + DAY_MS - 1).all():
                raise ValueError('file_date_mismatch')
            parts.append(ordered)
    if not parts:
        raise ValueError('no_matching_archive_files')
    return pd.concat(parts, ignore_index=True).set_index(['symbol', 'timestamp'], verify_integrity=True)[
        COLUMNS
    ]


def reconcile(c: Connection, model: Engine, path: Path, day: date, *, demo: bool = False) -> Record:
    start = (day - date(1970, 1, 1)).days * DAY_MS
    run = c.execute(select(s.replay.c.run)).scalar_one() if demo else 'api'
    a, b = s.snapshots.c, s.predictions.c
    scope = and_(a.run == run, a.version == model.version, a.ts >= start, a.ts < start + DAY_MS)
    symbols = set(c.scalars(select(a.symbol).where(scope).distinct()))
    if not symbols:
        raise ValueError('no_snapshots_for_day_and_model')
    prices = read_prices(path, start, symbols)
    stmt = (
        select(a.symbol, a.ts, a.matrix, b.event, b.state)
        .select_from(
            s.snapshots.join(
                s.predictions,
                and_(a.run == b.run, a.symbol == b.symbol, a.ts == b.ts, a.version == b.version),
            )
        )
        .where(scope)
        .order_by(a.symbol, a.ts)
    )
    counts: Counter[str] = Counter(
        dict.fromkeys(
            [
                'windows',
                'compared',
                'missing_window',
                'missing_rows',
                'changed_rd_rows',
                'changed_ohlcv_rows',
                'changed_last_ohlcv',
                'changed_last_close',
                'changed_earlier_ohlcv',
                'revised_to_skip',
                'state_flips',
                'event_flips',
                'either_flips',
            ],
            0,
        )
    )
    offsets = np.arange(1 - HISTORY, 1, dtype='int64') * MINUTE_MS
    data = prices.to_numpy(dtype=float)
    for rows in c.execute(stmt.execution_options(yield_per=256)).partitions(256):
        counts['windows'] += len(rows)
        timestamps = np.asarray([row.ts for row in rows], dtype='int64')[:, None] + offsets
        keys = pd.MultiIndex.from_arrays(
            [
                np.repeat([row.symbol for row in rows], HISTORY),
                timestamps.ravel(),
            ]
        )
        index = prices.index.get_indexer(keys).reshape(-1, HISTORY)
        complete = (index >= 0).all(axis=1)
        counts['missing_rows'] += int((index < 0).sum())
        counts['missing_window'] += int((~complete).sum())
        if not complete.any():
            continue
        selected = [rows[i] for i in np.flatnonzero(complete)]
        final = data[index[complete]]
        original = np.asarray([row.matrix for row in selected], dtype=float)
        changed = ~np.isclose(original, final, atol=0, rtol=RELATIVE_TOLERANCE)
        ohlcv = changed[:, :, 1:].any(axis=2)
        counts['compared'] += len(selected)
        counts['changed_rd_rows'] += int(changed[:, :, 0].sum())
        counts['changed_ohlcv_rows'] += int(ohlcv.sum())
        counts['changed_last_ohlcv'] += int(ohlcv[:, -1].sum())
        counts['changed_last_close'] += int(changed[:, -1, 4].sum())
        counts['changed_earlier_ohlcv'] += int(ohlcv[:, :-1].any(axis=1).sum())
        revised = []
        originals = []
        for i in np.flatnonzero(ohlcv.any(axis=1)):
            row = selected[i]
            revised.append(frame(row.symbol, row.ts, final[i].tolist()))
            originals.append((row.event, row.state))
        for output, (event, state) in zip(model.predict(revised), originals, strict=True):
            revised_event = output['predicted_turn_event']
            if event is not None and revised_event is None:
                counts['revised_to_skip'] += 1
            event_flip = event is not None and revised_event is not None and revised_event != event
            state_flip = output['predicted_turn_state'] != state
            counts['event_flips'] += int(event_flip)
            counts['state_flips'] += int(state_flip)
            counts['either_flips'] += int(event_flip or state_flip)
    with path.open('rb') as f:
        digest = file_digest(f, 'sha256').hexdigest()
    return {
        'scope': 'demo' if demo else 'api',
        'day_utc': day.isoformat(),
        'version': model.version,
        'archive_sha256': digest,
        'rtol': RELATIVE_TOLERANCE,
        'row_unit': 'one observation per complete window and offset; overlapping minutes repeat',
        'counts': dict(counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--day', required=True, type=date.fromisoformat)
    parser.add_argument(
        '--demo', action='store_true', help='Use active replay instead of incoming API snapshots'
    )
    args = parser.parse_args()
    db = connect()
    with db.connect() as c:
        if c.dialect.name == 'postgresql':
            c.exec_driver_sql('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
        else:
            c.exec_driver_sql('PRAGMA query_only=ON')
            c.exec_driver_sql('BEGIN')
        report = reconcile(c, Engine(), args.archive, args.day, demo=args.demo)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
