"""Generate a synthetic demo locally or export a common, continuous slice of the supplied ZIP."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd

from labels_v1 import DAY_MS, HISTORY, MINUTE_MS
from window64 import COLUMNS

VERSION = 'demo-tape-1m-v1'
FIELDS = ['timestamp', *COLUMNS]
Tape = dict[str, pd.DataFrame]


def _validate(symbol: str, bars: pd.DataFrame) -> None:
    if (
        not isinstance(symbol, str)
        or len(symbol) > 100
        or not symbol.strip()
        or symbol != symbol.strip()
        or not symbol.isprintable()
        or not bars.symbol.eq(symbol).all()
    ):
        raise ValueError('invalid_symbol')
    if (
        list(bars) != ['symbol', *FIELDS]
        or bars.timestamp.dtype.kind != 'i'
        or not bars.timestamp.between(0, 253402300799999).all()
        or (bars.timestamp % MINUTE_MS != 0).any()
        or bars.timestamp.duplicated().any()
    ):
        raise ValueError('invalid_timestamps')
    if (
        any(dtype.kind not in 'iuf' for dtype in bars[COLUMNS].dtypes)
        or not np.isfinite(bars[COLUMNS].to_numpy(float)).all()
        or (bars.low <= 0).any()
        or (bars.volume < 0).any()
        or not bars.open.between(bars.low, bars.high).all()
        or not bars.close.between(bars.low, bars.high).all()
    ):
        raise ValueError('invalid_ohlcv')


def _synchronized(tape: Tape) -> Tape:
    if not tape:
        raise ValueError('empty_tape')
    grid = next(iter(tape.values())).timestamp.to_numpy()
    if len(grid) < HISTORY or np.any(np.diff(grid) != MINUTE_MS):
        raise ValueError('insufficient_or_discontinuous_history')
    for symbol, bars in tape.items():
        _validate(symbol, bars)
        if not np.array_equal(grid, bars.timestamp.to_numpy()):
            raise ValueError('unsynchronized_tape')
    return tape


def _synthetic() -> Tape:
    """Independent paths of intraminute prices with persistent drift and volatility bursts."""
    n = 650
    t = np.arange(n)
    start = int(pd.Timestamp('2026-10-22', tz='UTC').value // 1_000_000)
    tape: Tape = {}
    for i, (price, sigma, volume) in enumerate(
        [(0.002, 0.0016, 780_000), (45.0, 0.001, 240), (60_000.0, 0.00052, 4)]
    ):
        symbol = f'DEMO{i + 1}'
        rng = np.random.default_rng(550 + i)
        phase = t + i * 57
        drift = sigma * (0.32 * np.sin(phase / 24) + 0.16 * np.cos(phase / 53))
        burst = np.exp(-0.5 * ((phase % 204 - 117) / 13) ** 2)
        scale = sigma * (0.65 + 1.8 * burst + 0.2 * np.cos(phase / 48))
        # Eight increments inside each minute, with continuity at the open.
        delta = drift[:, None] / 8 + rng.normal(size=(n, 8)) * scale[:, None] / np.sqrt(8)
        path = price * np.exp(np.cumsum(delta).reshape(n, 8))
        close = path[:, -1]
        opening = np.r_[price, close[:-1]]
        tape[symbol] = pd.DataFrame(
            {
                'symbol': symbol,
                'timestamp': start + t * MINUTE_MS,
                'rd_value': 0.0,
                'open': opening,
                'high': np.maximum(path.max(axis=1), opening),
                'low': np.minimum(path.min(axis=1), opening),
                'close': close,
                'volume': volume
                * (0.4 + np.abs(delta.sum(axis=1)) / sigma + burst)
                * rng.lognormal(0, 0.35, n),
            }
        )
    return tape


def load_tape(path: Path | None = None) -> Tape:
    """Validate all UTC minute keys, including explicit timestamps for every row."""
    if path is None:
        return _synchronized(_synthetic())
    payload = json.loads(path.read_text(encoding='utf-8'))
    if (
        not isinstance(payload, dict)
        or payload.get('version') != VERSION
        or payload.get('columns') != FIELDS
        or not isinstance(payload.get('series'), dict)
    ):
        raise ValueError('invalid_tape')
    tape: Tape = {}
    for symbol, rows in payload['series'].items():
        if (
            not isinstance(rows, list)
            or not rows
            or any(
                not isinstance(row, list)
                or len(row) != len(FIELDS)
                or type(row[0]) is not int
                or any(type(value) not in (int, float) for value in row[1:])
                for row in rows
            )
        ):
            raise ValueError('invalid_tape_rows')
        bars = pd.DataFrame(rows, columns=FIELDS)
        bars[COLUMNS] = bars[COLUMNS].astype(float)
        bars.insert(0, 'symbol', symbol)
        tape[symbol] = bars
    return _synchronized(tape)


def from_archive(path: Path, symbols: list[str], day: date, minutes: int) -> Tape:
    """Earliest full interval that starts on the requested day. It may span UTC midnight."""
    if minutes < HISTORY:
        raise ValueError('at_least_64_minutes_required')
    if not symbols or not all(symbols) or len(set(symbols)) != len(symbols):
        raise ValueError('expected_distinct_symbols')
    start = (day - date(1970, 1, 1)).days * DAY_MS
    stop = start + DAY_MS + (minutes - 1) * MINUTE_MS
    parts: dict[str, list[pd.DataFrame]] = {symbol: [] for symbol in symbols}
    with ZipFile(path) as archive:
        for entry in archive.infolist():
            name = PurePosixPath(entry.filename)
            if name.suffix != '.csv' or name.stem not in parts:
                continue
            try:
                file_day = date.fromisoformat(name.parent.name)
            except ValueError:
                continue
            midnight = (file_day - date(1970, 1, 1)).days * DAY_MS
            if not start <= midnight < stop:
                continue
            with archive.open(entry) as csv:
                bars = pd.read_csv(
                    csv, usecols=['symbol', *FIELDS], dtype={'symbol': str}, keep_default_na=False
                )
            bars = bars[['symbol', *FIELDS]]
            _validate(name.stem, bars)
            if not bars.timestamp.between(midnight, midnight + DAY_MS - 1).all():
                raise ValueError('file_date_mismatch')
            parts[name.stem].append(bars.loc[bars.timestamp < stop])
    indexed: Tape = {}
    common: pd.Index | None = None
    for symbol, files in parts.items():
        if not files:
            raise ValueError(f'no data for {symbol}')
        frame = pd.concat(files, ignore_index=True).sort_values('timestamp')
        frame[COLUMNS] = frame[COLUMNS].astype(float)
        indexed[symbol] = frame.set_index('timestamp', drop=False, verify_integrity=True)
        index = indexed[symbol].index
        common = index if common is None else common.intersection(index, sort=False)
    if common is None or len(common) < minutes:
        raise ValueError('insufficient_common_minutes')
    keys = common.to_numpy()
    runs = np.split(keys, np.flatnonzero(np.diff(keys) != MINUTE_MS) + 1)
    for run in runs:
        if len(run) >= minutes and run[0] < start + DAY_MS:
            return _synchronized(
                {s: bars.loc[run[:minutes]].reset_index(drop=True) for s, bars in indexed.items()}
            )
    raise ValueError('no_continuous_common_interval')


def export(tape: Tape, path: Path) -> None:
    series = {
        symbol: list(bars[FIELDS].itertuples(index=False, name=None))
        for symbol, bars in _synchronized(tape).items()
    }
    encoded = json.dumps({'version': VERSION, 'columns': FIELDS, 'series': series}, allow_nan=False)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(encoded + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Export a local, synchronized tape from MarketScreener CSVs'
    )
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--symbols', required=True)
    parser.add_argument('--day', type=date.fromisoformat, required=True)
    parser.add_argument('--minutes', type=int, default=720)
    args = parser.parse_args()
    tape = from_archive(args.archive, [s.strip() for s in args.symbols.split(',')], args.day, args.minutes)
    export(tape, args.output)
    first = next(iter(tape.values()))
    print(
        ', '.join(tape),
        len(first),
        'minutes starting',
        pd.Timestamp(first.timestamp.iloc[0], unit='ms', tz='UTC'),
    )


if __name__ == '__main__':
    main()
