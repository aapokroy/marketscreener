"""Only labels whose complete observed support exists can be materialized."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from prometheus_client import start_http_server
from sqlalchemy import Connection, delete, select
from sqlalchemy.exc import SQLAlchemyError

from continuous_data import LABEL_VERSION
from labels_v1 import HISTORY, RADIUS, _previous_atr, label_bars
from labels_v1 import MINUTE_MS as M
from mock_receiver import EVENTS, STATES
from stack import metrics as met
from stack import schema as s
from stack.db import connect, write
from stack.storage import put
from window64 import COLUMNS


def joint_labels(bars: pd.DataFrame, turns: pd.Series) -> dict[int, str]:
    """Evaluate the exact joint target only where label_bars established valid support."""
    high, low, close = bars[['high', 'low', 'close']].to_numpy(dtype=float).T
    i = np.flatnonzero(turns.notna())
    # _previous_atr aligns its first element to the end of the first full history.
    atr = _previous_atr(high, low, close)[i - (HISTORY - 1)]
    move = close[i + RADIUS] - close[i]
    side = turns.iloc[i].to_numpy(dtype=np.int8)
    hits = (side != 0) & (move * side >= atr)
    actions = np.where(hits, np.where(side > 0, 'BUY', 'SELL'), 'NONE')
    return dict(zip(i.tolist(), actions.tolist(), strict=True))


def evaluate(c: Connection, limit: int | None = 64) -> int:
    jobs = c.execute(select(s.dirty).order_by(s.dirty.c.lo).limit(limit)).all()
    total = 0
    for run, symbol, lo, hi in jobs:
        t = s.bars.c
        rows = c.execute(
            select(t.ts, t.values6, t.received_at)
            .where(t.run == run, t.symbol == symbol, t.ts.between(lo - 63 * M, hi + 5 * M))
            .order_by(t.ts)
        ).all()
        if len(rows) >= 69:
            x = pd.DataFrame([r.values6 for r in rows], columns=COLUMNS)
            x['timestamp'] = [r.ts for r in rows]
            x['symbol'] = symbol
            y = label_bars(x, cross_midnight=True)
            decisions = joint_labels(x, y.turn)
            arrived = np.array([r.received_at for r in rows], dtype='int64')
            available = np.lib.stride_tricks.sliding_window_view(arrived, 69).max(axis=1)
            confirmed = []
            for i in np.flatnonzero(y.direction.notna() & x.timestamp.between(lo, hi)):
                confirmed.append(
                    {
                        'run': run,
                        'symbol': symbol,
                        'ts': rows[i].ts,
                        'version': LABEL_VERSION,
                        'actual_decision': decisions.get(i),
                        'actual_state': STATES[int(y.direction.iat[i]) + 1],
                        'actual_event': EVENTS[int(y.turn.iat[i]) + 1] if pd.notna(y.turn.iat[i]) else None,
                        'available_at': max(
                            int(available[i - 63]), int(y.label_available_timestamp.iat[i])
                        ),
                    }
                )
            put(c, s.labels, confirmed, replace=True)
            total += len(confirmed)
        c.execute(delete(s.dirty).where(s.dirty.c.run == run, s.dirty.c.symbol == symbol))
    met.increment(met.mature, total)
    return total


def main() -> None:
    met.configure()
    start_http_server(9102)
    db = connect()
    while True:
        try:
            with write(db) as c:
                count = evaluate(c)
            if count:
                met.log.info('evaluated', n=count)
        except SQLAlchemyError as ex:
            met.log.error('evaluation_failed', error=type(ex).__name__)
        time.sleep(1)


if __name__ == '__main__':
    main()
