"""Verify the supplied archive and build partitioned data for the 1m experiment."""

from __future__ import annotations

import argparse
import json
import tempfile
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from features import features
from labels_v1 import HISTORY, MINUTE_MS, RADIUS, label_bars

ROOT = Path(__file__).parent
OUT = ROOT / 'experiment'
REPORTS = OUT / 'reports'
ART = OUT / 'artifacts'
CACHE = Path(tempfile.gettempdir()) / 'marketscreener-oct26-1m-v1'
SPLITS = {'train': list(range(1, 16)), 'validation': list(range(17, 22)), 'test': list(range(22, 28))}


def save(path: Path, data: object) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def split_days() -> list[int]:
    return [day for days in SPLITS.values() for day in days]


def minute_runs(bars: pd.DataFrame) -> pd.Series:
    start = bars.symbol.ne(bars.symbol.shift()) | bars.timestamp.diff().ne(MINUTE_MS)
    return start.cumsum()


def window_support(bars: pd.DataFrame) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Check the 64-bar history and five future bars independently on each contiguous run."""
    run = minute_runs(bars)
    history = run.eq(run.shift(HISTORY - 1, fill_value=0))
    future = run.eq(run.shift(-RADIUS, fill_value=0))
    return history.to_numpy(), future.to_numpy()


def partition(day: int) -> str:
    return next(name for name, days in SPLITS.items() if day in days)


def build(archive: Path) -> None:
    for directory in (CACHE, ART, REPORTS):
        directory.mkdir(exist_ok=True, parents=True)
    manifest = []
    with ZipFile(archive) as z:
        files = [p for p in z.namelist() if p.endswith('.csv')]
        if len(files) != len(set(files)):
            raise ValueError('Duplicate CSV file in archive')
        days = sorted({int(name.split('/')[2][-2:]) for name in files})
        assert days == split_days()
        for day in days:
            date = f'2026-10-{day:02d}'
            midnight = pd.Timestamp(date, tz='UTC').value // 1_000_000
            parts = []
            for name in sorted(p for p in files if f'/{date}/' in p):
                data = z.read(name)
                part = pd.read_csv(
                    BytesIO(data),
                    dtype={'symbol': str},
                    keep_default_na=False,
                    usecols=['timestamp', 'symbol', 'open', 'high', 'low', 'close', 'volume'],
                )
                assert part.symbol.eq(Path(name).stem).all() and part.timestamp.is_monotonic_increasing
                assert part.timestamp.between(midnight, midnight + 86_400_000 - 1).all()
                manifest.append(
                    {
                        'file': name,
                        'bytes': len(data),
                        'rows': len(part),
                        'sha256': sha256(data).hexdigest(),
                    }
                )
                parts.append(part)
            df = pd.concat(parts, ignore_index=True)
            assert np.isfinite(df[['open', 'volume']]).all().all() and df.volume.ge(0).all()
            assert df.open.between(df.low, df.high).all()
            labels = label_bars(df)
            df['run'] = minute_runs(df).astype('int32') + day * 10000
            result = []
            for run_id, run in df.groupby('run', sort=False):
                if len(run) < HISTORY + RADIUS:
                    continue
                start = HISTORY - 1
                stop = len(run) - RADIUS
                feat = features(run)
                c = run.close.to_numpy()
                prev = np.r_[c[0], c[:-1]]
                tr = np.maximum(run.high.to_numpy(), prev) - np.minimum(run.low.to_numpy(), prev)
                scale = pd.Series(tr).rolling(30).mean().shift().to_numpy()
                block = feat.iloc[start:stop].astype('float32').reset_index(drop=True)
                block['scale'] = scale[start:stop]
                block['run'] = run_id
                block['symbol'] = run.symbol.iloc[0]
                block['ts'] = run.timestamp.to_numpy()[start:stop]
                block['close'] = c[start:stop]
                for lag in range(1, 6):
                    block[f'next_{lag}'] = c[start + lag : stop + lag]
                for field in ('direction', 'turn'):
                    block[field] = labels.loc[run.index[start:stop], field].to_numpy(
                        dtype='int8', na_value=9
                    )
                result.append(block)
            table = pd.concat(result, ignore_index=True)
            assert np.isfinite(table[feat.columns]).all().all()
            table.to_pickle(CACHE / f'{day}.pkl')
            if day == 1:
                save(
                    OUT / 'feature-schema.json',
                    dict(
                        columns=list(feat),
                        history=64,
                        timeframe='1m',
                        delay_columns=['right_low', 'right_high', 'right_last'],
                        version='1.0.0',
                    ),
                )
            print(date, len(df), len(table), flush=True)
    save(
        OUT / 'dataset-manifest.json',
        dict(
            source=archive.name,
            sha256=sha256(archive.read_bytes()).hexdigest(),
            splits=SPLITS,
            files=manifest,
        ),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    build(parser.parse_args().archive)
