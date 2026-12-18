"""Only labels whose complete observed support exists can be materialized."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from prometheus_client import start_http_server
from sqlalchemy import Connection, delete, select
from sqlalchemy.exc import SQLAlchemyError

from continuous_data import LABEL_VERSION
from labels_v1 import MINUTE_MS as M
from labels_v1 import label_bars
from mock_receiver import EVENTS, STATES
from stack import metrics as met
from stack import schema as s
from stack.db import connect, write
from stack.decision import ACTIONS, actual
from stack.storage import put
from window64 import COLUMNS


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
            arrived = np.array([r.received_at for r in rows], dtype='int64')
            available = np.lib.stride_tricks.sliding_window_view(arrived, 69).max(axis=1)
            confirmed = []
            anchors = np.flatnonzero(y.direction.notna() & x.timestamp.between(lo, hi))
            for i, action in zip(anchors, actual(x, anchors), strict=True):
                confirmed.append(
                    {
                        'run': run,
                        'symbol': symbol,
                        'ts': rows[i].ts,
                        'version': LABEL_VERSION,
                        'actual_state': STATES[int(y.direction.iat[i]) + 1],
                        'actual_event': EVENTS[int(y.turn.iat[i]) + 1] if pd.notna(y.turn.iat[i]) else None,
                        'decision_5m': ACTIONS[action + 1] if action != 9 else None,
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
