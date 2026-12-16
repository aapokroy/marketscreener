import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labels_v1 import MINUTE_MS as M
from tf_bars import aggregate
from tf_local import History


@pytest.fixture
def minutes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'symbol': 'A',
            'timestamp': np.arange(5) * M,
            'rd_value': 0.0,
            'open': 10.0,
            'high': 15.0,
            'low': 9.0,
            'close': 10.0 + np.arange(5),
            'volume': 1.0,
        },
    )


def test_backfill_is_visible_only_from_receipt(tmp_path: Path, minutes: pd.DataFrame) -> None:
    path = tmp_path / 'history.db'
    receipt = np.int64(8 * M + 17)
    with closing(History(path)) as history:
        history.ingest(minutes.drop(index=2), 5 * M)
        history.ingest(minutes.iloc[[2]], receipt)
        history.ingest(minutes, 9 * M)
        history.ingest(minutes, 5 * M)
    with closing(History(path)) as history:
        for before in (5 * M, receipt - 1):
            with pytest.raises(ValueError, match='insufficient_history_or_gap'):
                history.closed('A', 5, before, count=1)
        actual = history.closed('A', 5, receipt, count=1)
        pd.testing.assert_frame_equal(actual, aggregate(minutes, 5))
        assert actual.available.item() == 5 * M


def test_legacy_rows_need_an_identical_replay(tmp_path: Path, minutes: pd.DataFrame) -> None:
    path = tmp_path / 'legacy.db'
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            'CREATE TABLE bars(symbol TEXT,timestamp INTEGER,rd_value REAL,open REAL,'
            'high REAL,low REAL,close REAL,volume REAL,PRIMARY KEY(symbol,timestamp))',
        )
        db.executemany('INSERT INTO bars VALUES (?,?,?,?,?,?,?,?)', minutes.itertuples(index=False))
    with closing(History(path)) as history:
        with pytest.raises(ValueError, match='insufficient_history_or_gap'):
            history.closed('A', 5, 6 * M, count=1)
        revised = minutes.copy()
        revised.loc[4, 'close'] = 13.5
        with pytest.raises(ValueError, match='historical_revision'):
            history.ingest(revised, 6 * M)
        history.ingest(minutes.tail(1), 6 * M)
        history.ingest(minutes, 7 * M)
    with closing(History(path)) as history:
        with pytest.raises(ValueError, match='insufficient_history_or_gap'):
            history.closed('A', 5, 6 * M, count=1)
        pd.testing.assert_frame_equal(history.closed('A', 5, 7 * M, count=1), aggregate(minutes, 5))
