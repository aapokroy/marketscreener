"""Stateless 64-minute dry run and an isolated persistent archive for long history studies."""

from __future__ import annotations

import json
import sqlite3
from hashlib import sha256
from operator import index
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from continuous_data import past_moments
from features import inside_window
from labels_v1 import MINUTE_MS
from tf_bars import DEST, SHORT, TF, aggregate
from tf_models import compact
from window64 import COLUMNS


def verified(path: Path, _legacy_digest: str | None = None) -> CatBoostClassifier:
    """Keep the loader callable from older notebooks with two arguments."""
    return CatBoostClassifier().load_model(str(path))


class History:
    """Fixture-only store. Append or backfill actual closed minutes, never fill gaps."""

    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path)
        self.db.execute(
            'CREATE TABLE IF NOT EXISTS bars(symbol TEXT,timestamp INTEGER,rd_value REAL,'
            'open REAL,high REAL,low REAL,close REAL,volume REAL,received_at INTEGER,'
            'PRIMARY KEY(symbol,timestamp))'
        )
        if 'received_at' not in {row[1] for row in self.db.execute('PRAGMA table_info(bars)')}:
            # Legacy rows have no known receipt time. Only an identical replay can date them.
            self.db.execute('ALTER TABLE bars ADD COLUMN received_at INTEGER')

    def close(self) -> None:
        self.db.close()

    def ingest(self, bars: pd.DataFrame, as_of: int) -> None:
        as_of = index(as_of)
        selected = bars[['symbol', 'timestamp', *COLUMNS]]
        if (selected.timestamp + MINUTE_MS > as_of).any() or selected.timestamp.dtype.kind != 'i':
            raise ValueError('unclosed_minute')
        if (selected.timestamp % MINUTE_MS != 0).any() or selected.duplicated(
            ['symbol', 'timestamp']
        ).any():
            raise ValueError('bad_grid')
        if (
            not np.isfinite(selected[COLUMNS].to_numpy(float)).all()
            or (selected.volume < 0).any()
            or (selected.low <= 0).any()
            or not (
                selected.open.between(selected.low, selected.high)
                & selected.close.between(selected.low, selected.high)
            ).all()
        ):
            raise ValueError('invalid_ohlcv')
        with self.db:
            for row in selected.itertuples(index=False, name=None):
                prior = self.db.execute(
                    'SELECT * FROM bars WHERE symbol=? AND timestamp=?', row[:2]
                ).fetchone()
                if prior is None:
                    self.db.execute('INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?)', (*row, as_of))
                elif prior[:-1] != row:
                    raise ValueError('historical_revision')
                elif prior[-1] is None:
                    self.db.execute(
                        'UPDATE bars SET received_at=? WHERE symbol=? AND timestamp=? AND received_at IS NULL',
                        (as_of, *row[:2]),
                    )

    def closed(self, symbol: str, size: int, as_of: int, count: int = 64) -> pd.DataFrame:
        if size not in TF or count < 1:
            raise ValueError('invalid_history_request')
        as_of = index(as_of)
        end = as_of // (size * MINUTE_MS) * (size * MINUTE_MS)
        begin = end - count * size * MINUTE_MS
        raw = pd.read_sql_query(
            'SELECT * FROM bars WHERE symbol=? AND timestamp>=? AND timestamp<? '
            'AND received_at<=? ORDER BY timestamp',
            self.db,
            params=(symbol, begin, end, as_of),
        )
        if len(raw) != count * size:
            raise ValueError('insufficient_history_or_gap')
        data = aggregate(raw, size)
        if len(data) != count or not data.complete.all() or data.available.iloc[-1] != end:
            raise ValueError('incomplete_history')
        return data


class Higher:
    def __init__(self, fold: str, size: int, mode: str) -> None:
        self.size = size
        self.mode = mode
        self.count = SHORT[size] if mode == 'short' else 64
        tf = TF[size]
        metrics = json.loads((DEST / f'{tf}_metrics.json').read_text())[fold]
        if mode not in metrics:
            raise ValueError('model_unavailable')
        self.models = {}
        self.versions = {}
        for task in ['direction', 'turn']:
            path = DEST / f'{fold}_{tf}_{mode}_{task}.cbm'
            self.models[task] = verified(path)
            self.versions[task] = sha256(path.read_bytes()).hexdigest()[:16]

    def score(self, bars: pd.DataFrame, as_of: int) -> dict[str, Any]:
        step = self.size * MINUTE_MS
        x = bars.tail(self.count).reset_index(drop=True)
        if (
            len(x) != self.count
            or not x.complete.all()
            or x.symbol.nunique() != 1
            or x.available.iloc[-1] != as_of // step * step
            or (np.diff(x.available) != step).any()
            or not (x.start + step == x.available).all()
        ):
            raise ValueError('not_ready')
        if self.mode == 'short':
            design = compact(x, self.count).tail(1)
        else:
            design = pd.concat([inside_window(x).tail(1), past_moments(x).tail(1)], axis=1)
        result: dict[str, Any] = dict(available=int(x.available.iloc[-1]), versions=self.versions)
        for task, model in self.models.items():
            if list(design) != model.feature_names_ or not np.isfinite(design.to_numpy()).all():
                raise ValueError('invalid_features')
            result[task] = model.predict_proba(design, thread_count=1)[0].tolist()
        return result
