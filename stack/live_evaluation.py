"""Read-only evaluation of first-published API predictions against the latest confirmed labels."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import f1_score
from sqlalchemy import and_, select
from sqlalchemy.engine import Engine

from continuous_data import LABEL_VERSION
from labels_v1 import MINUTE_MS as M
from labels_v1 import RADIUS
from mock_receiver import EVENTS, STATES, utc_ms
from stack import schema as s
from stack.decision import ACTIONS


def _ratio(n: int, denominator: int) -> float | None:
    return n / denominator if denominator else None


def _signals(
    rows: pd.DataFrame,
    pred: str,
    truth: str,
    neutral: str,
    eligible: pd.Series,
    classes: tuple[str, ...],
) -> dict[str, object]:
    """Micro counts on scored windows. Each instrument has equal weight in the FP/hour mean."""
    known = rows[truth].isin(classes)
    scored = rows.loc[eligible & rows.labeled & known]
    sent = scored[pred].ne(neutral)
    hit = sent & scored[pred].eq(scored[truth])
    fp = (sent & ~hit).groupby(scored.symbol).mean()
    signals, hits = int(sent.sum()), int(hit.sum())
    opportunities = int(scored[truth].ne(neutral).sum())
    n = int(eligible.sum())
    issued = int((eligible & rows[pred].ne(neutral)).sum())
    return {
        'eligible': n,
        'issued': issued,
        'issued_rate': _ratio(issued, n),
        'unknown': int((eligible & rows.labeled & ~known).sum()),
        'windows': len(scored),
        'coverage': _ratio(len(scored), n),
        'symbols': len(fp),
        'symbols_covered': int(scored.loc[sent, 'symbol'].nunique()),
        'signals': signals,
        'opportunities': opportunities,
        'hits': hits,
        'false_positives': signals - hits,
        'precision': _ratio(hits, signals),
        'recall': _ratio(hits, opportunities),
        'ticker_fp_hour': float(60 * fp.mean()) if len(fp) else None,
    }


def evaluate_live(
    db: Engine,
    model_version: str,
    start_ms: int,
    end_ms: int,
    *,
    max_latency_ms: int | None = None,
    symbols: set[str] | None = None,
    as_of_ms: int | None = None,
) -> dict[str, object]:
    """Select by receipt in [start_ms, end_ms), then score labels available by the checkpoint.

    Latency starts at the anchor close, with an exclusive optional upper bound. Issuance
    includes eligible predictions still awaiting labels. Quality uses only scored windows.
    """
    if start_ms > end_ms or (max_latency_ms is not None and max_latency_ms < 0):
        raise ValueError('invalid_evaluation_interval')
    now = utc_ms() if as_of_ms is None else as_of_ms
    p, x, y = s.predictions.c, s.snapshots.c, s.labels.c
    snapshots = and_(p.run == x.run, p.symbol == x.symbol, p.ts == x.ts, p.snapshot_version == x.version)
    labels = and_(p.run == y.run, p.symbol == y.symbol, p.ts == y.ts, y.version == LABEL_VERSION)
    query = (
        select(
            p.symbol,
            p.ts,
            p.created_at,
            x.received_at,
            p.state,
            p.event,
            p.result['decision'].as_string().label('action'),
            p.result['decision_reason'].as_string().label('reason'),
            y.available_at,
            y.actual_state,
            y.actual_event,
            y.decision_5m,
        )
        .select_from(s.predictions.join(s.snapshots, snapshots).outerjoin(s.labels, labels))
        .where(
            p.run == 'api',
            p.version == model_version,
            p.snapshot_version == p.version,
            x.received_at >= start_ms,
            x.received_at < end_ms,
        )
    )
    if symbols is not None:
        query = query.where(p.symbol.in_(symbols))
    data = pd.read_sql_query(query, db)
    # ts is the opening time. Neither late creation nor a late label revision extends the horizon.
    close = data.ts + M
    latency = data.created_at - close
    valid = (close <= data.received_at) & (data.received_at <= data.created_at)
    expired = valid & ((latency >= RADIUS * M) | data.reason.eq('expired'))
    keep = valid & ~expired
    if max_latency_ms is not None:
        keep &= latency < max_latency_ms
    rows = data.loc[keep].copy()
    target = rows.ts + (RADIUS + 1) * M
    rows['labeled'] = (rows.available_at >= target) & (rows.available_at <= now)
    direction = rows.loc[rows.labeled & rows.state.isin(STATES) & rows.actual_state.isin(STATES)]
    turn = rows.event.isin(EVENTS)
    decision = turn & (
        (rows.reason.isin(['no_turn', 'below_threshold']) & rows.action.isna())
        | (rows.reason.eq('signal') & rows.action.isin(['BUY', 'SELL']))
    )
    rows['action'] = rows.action.fillna('NONE')
    return {
        'model_version': model_version,
        'label_version': LABEL_VERSION,
        'start_ms': start_ms,
        'end_ms': end_ms,
        'as_of_ms': now,
        'max_latency_ms': max_latency_ms,
        'predictions': len(data),
        'invalid_time': int((~valid).sum()),
        'expired': int(expired.sum()),
        'over_latency': int((valid & ~expired & ~keep).sum()),
        'prospective': len(rows),
        'symbols': int(rows.symbol.nunique()),
        'zero_atr': int(rows.event.isna().sum()),
        'pending': int((target > now).sum()),
        'overdue_unlabeled': int(((target <= now) & ~rows.labeled).sum()),
        'labeled': int(rows.labeled.sum()),
        'direction': {
            'windows': len(direction),
            'unknown': int(rows.labeled.sum()) - len(direction),
            'macro_f1': float(
                f1_score(
                    direction.actual_state,
                    direction.state,
                    labels=STATES,
                    average='macro',
                    zero_division=0,
                )
            )
            if len(direction)
            else None,
        },
        'turn': _signals(rows, 'event', 'actual_event', 'NO_TURN', turn, EVENTS),
        'decision': _signals(rows, 'action', 'decision_5m', 'NONE', decision, ACTIONS),
    }
