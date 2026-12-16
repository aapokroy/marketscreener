"""One transaction for first-published signals, changing quotes and the local receiver."""

from __future__ import annotations

import json
from collections.abc import Sequence
from hashlib import sha256
from itertools import chain
from typing import Any

import pandas as pd
from psycopg.types.json import Json
from sqlalchemy import Connection, Table, delete, select
from sqlalchemy.dialects import postgresql, sqlite

from labels_v1 import MINUTE_MS as M
from mock_receiver import OUTPUT_CONTRACT, public_result, rejected, utc_ms
from stack import metrics as met
from stack import schema as s
from stack.db import Record
from window64 import COLUMNS


def _copy_candles(c: Connection, rows: list[Record]) -> None:
    # Keep COPY and the merge on the same connection, inside the caller's transaction.
    with c.connection.driver_connection.cursor() as cur:
        cur.execute('CREATE TEMP TABLE incoming (LIKE candles) ON COMMIT DROP')
        with cur.copy(
            'COPY incoming (run,symbol,ts,values6,generated_at,received_at,revised) FROM STDIN'
        ) as cp:
            for r in rows:
                cp.write_row(
                    (
                        r['run'],
                        r['symbol'],
                        r['ts'],
                        Json(r['values6']),
                        r['generated_at'],
                        r['received_at'],
                        r['revised'],
                    )
                )
        cur.execute("""
            INSERT INTO candles SELECT * FROM incoming
            ON CONFLICT (run, symbol, ts) DO UPDATE SET
                values6 = excluded.values6, generated_at = excluded.generated_at,
                received_at = excluded.received_at, revised = excluded.revised
        """)
        cur.execute('DROP TABLE pg_temp.incoming')


def put(c: Connection, table: Table, rows: list[Record], *, replace: bool = False) -> None:
    if not rows:
        return
    dialect = postgresql if c.dialect.name == 'postgresql' else sqlite
    if dialect is postgresql and table is s.bars and replace and len(rows) >= 500:
        _copy_candles(c, rows)
        return
    stmt = dialect.insert(table)
    if replace:
        stmt = stmt.on_conflict_do_update(
            index_elements=list(table.primary_key),
            set_={k: stmt.excluded[k] for k in rows[0] if not table.c[k].primary_key},
        )
    c.execute(stmt, rows)


def digest(value: Any) -> str:
    return sha256(json.dumps(value, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def frame(symbol: str, ts: int, matrix: list[list[float]]) -> pd.DataFrame:
    df = pd.DataFrame(matrix, columns=COLUMNS, dtype=float)
    df.insert(0, 'timestamp', range(ts - 63 * M, ts + M, M))
    df.insert(0, 'symbol', symbol)
    return df


def candles(
    c: Connection,
    run: str,
    changes: dict[tuple[str, int], Record],
    intermediate: Sequence[Record] = (),
) -> None:
    if not changes:
        return
    symbols = {k[0] for k in changes}
    lo, hi = min(k[1] for k in changes), max(k[1] for k in changes)
    prev = {
        (r.symbol, r.ts): r._mapping
        for r in c.execute(
            select(s.bars).where(
                s.bars.c.run == run, s.bars.c.symbol.in_(symbols), s.bars.c.ts.between(lo, hi)
            )
        )
    }
    updates: dict[tuple[str, int], Record] = {}
    edits = []
    jobs = {
        r.symbol: dict(r._mapping)
        for r in c.execute(select(s.dirty).where(s.dirty.c.run == run, s.dirty.c.symbol.in_(symbols)))
    }
    # Replay every revision per candle, but upsert only the final value for each key.
    for row in chain(intermediate, changes.values()):
        symbol, t = key = (row['symbol'], row['ts'])
        arrived = row['received_at']
        old = updates.get(key) or prev.get(key)
        if old is not None:
            if row['generated_at'] < old['generated_at']:
                continue
            if old['values6'] == row['values6']:
                if row['generated_at'] > old['generated_at']:
                    updates[key] = dict(row, received_at=old['received_at'], revised=old['revised'])
                continue
            edits.append(
                {
                    'run': run,
                    'symbol': symbol,
                    'ts': t,
                    'received_at': row['received_at'],
                    'before': old['values6'],
                    'after': row['values6'],
                }
            )
            if old['values6'][0] != row['values6'][0]:
                met.increment(met.revisions.labels('RD'))
            if old['values6'][1:] != row['values6'][1:]:
                met.increment(met.revisions.labels('OHLCV'))
        # candles.received_at records arrival of HLC, the only values used by label_bars.
        # The revision log retains actual arrival of all six fields.
        price_changed = old is None or old['values6'][2:5] != row['values6'][2:5]
        if not price_changed:
            arrived = old['received_at']
        updates[key] = dict(row, revised=old is not None, received_at=arrived)
        if price_changed:
            # New candles may confirm an earlier label. A correction can affect later ATR values.
            right = t + 63 * M
            job = jobs.setdefault(symbol, {'run': run, 'symbol': symbol, 'lo': t - 5 * M, 'hi': right})
            job.update(lo=min(job['lo'], t - 5 * M), hi=max(job['hi'], right))
    put(c, s.bars, list(updates.values()), replace=True)
    put(c, s.revisions, edits)
    put(c, s.dirty, list(jobs.values()), replace=True)
    for symbol in {row['symbol'] for row in edits if row['before'][2:5] != row['after'][2:5]}:
        job = jobs[symbol]
        c.execute(
            delete(s.labels).where(
                s.labels.c.run == run,
                s.labels.c.symbol == symbol,
                s.labels.c.ts.between(job['lo'], job['hi']),
            )
        )


def persist(
    c: Connection,
    run: str,
    windows: list[pd.DataFrame],
    primary: list[Record | None],
    baseline: list[Record | None],
    generated: list[int],
    received: list[int],
) -> list[Record]:
    if not windows:
        return []
    keys = [(str(w.symbol.iloc[0]), int(w.timestamp.iloc[-1])) for w in windows]
    existing = {
        (r.symbol, r.ts, r.version)
        for r in c.execute(
            select(s.predictions.c.symbol, s.predictions.c.ts, s.predictions.c.version).where(
                s.predictions.c.run == run,
                s.predictions.c.symbol.in_({k[0] for k in keys}),
                s.predictions.c.ts.in_({k[1] for k in keys}),
            )
        )
    }
    updates: dict[tuple[str, int], Record] = {}
    intermediate: list[Record] = []
    snapshots, outputs, preds, attempts = [], [], [], []
    for i, ((sym, ts), data, main, alt, gen, recv) in enumerate(
        zip(keys, windows, primary, baseline, generated, received, strict=True)
    ):
        created = utc_ms() if run == 'api' else recv
        if created < recv:
            outputs.append(rejected('invalid_clock', symbol=sym))
            continue
        matrix = data[COLUMNS].to_numpy().tolist()
        for j, bar in enumerate(matrix):
            t = ts + (j - 63) * M
            k = (sym, t)
            previous = updates.get(k)
            if previous is not None:
                if previous['generated_at'] > gen:
                    continue
                if previous['values6'] == bar:
                    previous['generated_at'] = gen
                    continue
                intermediate.append(previous)
            updates[k] = {
                'run': run,
                'symbol': sym,
                'ts': t,
                'values6': bar,
                'generated_at': gen,
                'received_at': recv,
            }
        if main is None:
            outputs.append(rejected('zero_atr', skip=True, symbol=sym))
            continue
        if (sym, ts, main['model_version']) in existing:
            outputs.append(rejected('duplicate', skip=True, symbol=sym))
            continue

        common = {'run': run, 'symbol': sym, 'ts': ts}
        snapshots.append(
            dict(
                **common,
                version=main['model_version'],
                matrix=matrix,
                digest=digest(matrix),
                generated_at=gen,
                received_at=recv,
            )
        )
        for p in (main, alt):
            if p is None:
                continue
            version = p['model_version']
            if (sym, ts, version) in existing:
                continue
            existing.add((sym, ts, version))
            identity = [sym, '1m', ts, version] if run == 'api' else [run, sym, '1m', ts, version]
            pid = sha256(json.dumps(identity).encode()).hexdigest()
            result = dict(
                **p,
                status='OK',
                contractVersion=OUTPUT_CONTRACT,
                processingId=pid,
                symbol=sym,
                timeframe='1m',
                windowEndTimestamp=ts,
                windowCloseTimestamp=ts + M,
                generatedAt=gen,
                receivedAt=recv,
                createdAt=created,
                ageFromCloseMs=recv - ts - M,
                price=matrix[-1][4],
            )
            if p is main:
                info = result['decision_info']
                if p['predicted_turn_event'] is not None and created >= info['label_available_at']:
                    result['decision'] = None
                    info['reason'] = 'expired_horizon'
            event, state = p['predicted_turn_event'], p['predicted_turn_state']
            preds.append(
                dict(
                    **common,
                    snapshot_version=main['model_version'],
                    version=version,
                    event=event,
                    state=state,
                    event_prob=1 - p['event_probabilities']['NO_TURN'] if event is not None else None,
                    state_prob=p['state_probabilities'][state],
                    processing_id=pid,
                    created_at=created,
                    result=result,
                )
            )
            if p is main:
                outputs.append(public_result(result))
                attempts.append({'processing_id': pid, 'created_at': created, 'status': 'mock_accepted'})
    candles(c, run, updates, intermediate)
    for table, rows in (
        (s.snapshots, snapshots),
        (s.predictions, preds),
        (s.deliveries, attempts),
    ):
        put(c, table, rows)
    return outputs


def observations(
    c: Connection,
    run: str,
    items: list[Any],
    outputs: list[Record],
    generated: list[int],
    received: list[int],
) -> None:
    rows = []
    for item, out, gen, recv in zip(items, outputs, generated, received, strict=True):
        src = item if isinstance(item, dict) else {}
        sym = src.get('symbol')
        ts = src.get('windowEndTimestamp')
        valid = type(ts) is int and 0 <= ts <= 253402300799999
        rows.append(
            {
                'run': run,
                'symbol': sym if isinstance(sym, str) and len(sym) <= 100 and sym.isprintable() else None,
                'ts': ts if valid else None,
                'received_at': recv,
                'generated_at': gen,
                'status': out['status'],
                'reason': out.get('reason'),
                'digest': digest(src['features']) if out['status'] == 'OK' else None,
            }
        )
        if valid:
            met.age.observe((recv - ts - M) / 1000)
        if out['status'] == 'OK':
            if src['features'][-1][-1] == 0:
                met.increment(met.zero)
            met.increment(met.delivery.labels('mock_accepted'))
            for field in ('event', 'state'):
                label = out['predicted_turn_' + field]
                if label is not None:
                    met.increment(met.predictions.labels(field, label))
                else:
                    met.increment(met.secondary_skips.labels(field, out['event_reason']))
            if out['decision_info']['reason'] in (None, 'below_cut', 'no_turn'):
                met.increment(met.predictions.labels('decision', out['decision'] or 'NONE'))
            if reason := out['decision_info']['reason']:
                met.increment(met.secondary_skips.labels('decision', reason))
        met.increment(met.windows.labels(out['status'], out.get('reason', 'none')))
    put(c, s.observations, rows)
