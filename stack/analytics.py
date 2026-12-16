"""Read-only projection of an active run plus version-specific annotations."""

from __future__ import annotations

from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Connection, and_, select

from continuous_data import LABEL_VERSION
from labels_v1 import MINUTE_MS as M
from mock_receiver import utc_ms
from stack import schema as s
from stack.db import Record, write
from stack.policy import DECISION_POLICY as LEGACY_POLICY
from stack.policy import displayed_decision
from stack.runtime import Runtime
from stack.secondary import DECISION_POLICY
from stack.storage import frame, put

Mode = Literal['api', 'demo']


class Selection(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    symbol: str = Field(min_length=1, max_length=100)
    ts: int = Field(ge=0, le=253402300799999)
    version: str = Field(min_length=1, max_length=100)


class Review(Selection):
    run: str | None = Field(default=None, min_length=1, max_length=40)
    review: Literal['correct', 'wrong', 'unsure'] | None
    comment: str = Field(default='', max_length=2000)


class Control(BaseModel):
    model_config = ConfigDict(extra='forbid')
    action: Literal['play', 'pause', 'speed', 'restart', 'step']
    speed: float | None = Field(default=None, ge=0.25, le=30)


def active(c: Connection, rt: Runtime, mode: Mode | None, expected: str | None = None) -> str:
    run = 'api' if mode == 'api' or not rt.demo else c.execute(select(s.replay.c.run)).scalar_one()
    if expected is not None and run != expected:
        raise HTTPException(409, 'run_changed')
    return run


def meta(rt: Runtime, mode: Mode | None = None) -> Record:
    with rt.db.connect() as c:
        run = 'api'
        replay = None
        if rt.demo and mode != 'api':
            r = c.execute(select(s.replay)).mappings().one()
            run = r.run
            symbols = list(rt.tape)
            replay = {
                'start': int(rt.grid[0]),
                'end': int(rt.grid[-1]),
                'cursor': int(rt.grid[r.position]),
                'speed': r.speed,
                'playing': r.playing,
            }
            source = 'Синтетические свечи' if rt.synthetic else 'Архив MarketScreener'
        else:
            symbols = list(
                c.scalars(
                    select(s.bars.c.symbol)
                    .where(s.bars.c.run == 'api')
                    .distinct()
                    .order_by(s.bars.c.symbol)
                )
            )
            source = 'Входящие окна API'
        return {
            'symbols': symbols,
            'profile': rt.profile,
            'decision_policy': DECISION_POLICY,
            'versions': rt.versions,
            'source': source,
            'replay': replay,
            'mode': 'api' if run == 'api' else 'demo',
            'demo_available': rt.demo,
            'run': run,
        }


def bar(t: int, values: list[float]) -> Record:
    rd, o, h, low, cl, v = values
    return {'ts': t, 'open': o, 'high': h, 'low': low, 'close': cl, 'volume': v, 'rd': rd}


def series(
    rt: Runtime,
    mode: Mode | None,
    symbol: str,
    version: str,
    limit: int,
    end: int | None,
    expected_run: str | None = None,
) -> Record:
    if version not in rt.versions:
        raise HTTPException(404, 'unknown_model')
    b, p, truth, d, r = s.bars.c, s.predictions.c, s.labels.c, s.decisions.c, s.reviews.c
    tables = s.bars
    for other in (s.predictions, s.labels, s.decisions, s.reviews):
        t = other.c
        on = and_(b.run == t.run, b.symbol == t.symbol, b.ts == t.ts)
        if 'version' in t and other in (s.predictions, s.reviews):
            on = and_(on, t.version == version)
        if other is s.labels:
            on = and_(on, t.version == LABEL_VERSION)
        tables = tables.outerjoin(other, on)
    with rt.db.connect() as c:
        run = active(c, rt, mode, expected_run)
        query = (
            select(
                b.ts,
                b.values6,
                b.revised,
                p.event,
                p.state,
                p.event_prob,
                p.state_prob,
                truth.actual_event,
                truth.actual_state,
                truth.actual_decision,
                d.decision,
                p.result['decision_info'].label('decision_info'),
                p.result['decision'].as_string().label('joint_decision'),
                r.review,
            )
            .select_from(tables)
            .where(b.run == run, b.symbol == symbol)
        )
        if end is not None:
            query = query.where(b.ts <= end)
        rows = c.execute(query.order_by(b.ts.desc()).limit(limit)).all()
        return {
            'rows': [
                dict(
                    **bar(x.ts, x.values6),
                    revised=x.revised,
                    event=x.event,
                    state=x.state,
                    event_prob=x.event_prob,
                    state_prob=x.state_prob,
                    actual_event=x.actual_event,
                    actual_state=x.actual_state,
                    actual_decision=x.actual_decision if x.decision_info else None,
                    decision_info=x.decision_info,
                    decision=x.joint_decision
                    if x.decision_info
                    else displayed_decision(x.event, x.decision),
                    review=x.review,
                )
                for x in reversed(rows)
            ]
        }


def key_of(run: str, q: Selection) -> Record:
    return {'run': run, 'symbol': q.symbol, 'ts': q.ts, 'version': q.version}


def detail(rt: Runtime, mode: Mode | None, q: Selection, expected_run: str | None = None) -> Record:
    with rt.db.connect() as c:
        run = active(c, rt, mode, expected_run)
        key = key_of(run, q)
        pred = c.execute(select(s.predictions).filter_by(**key)).mappings().first()
        if not pred or q.version not in rt.versions:
            raise HTTPException(404, 'prediction_missing')
        snap = (
            c.execute(select(s.snapshots).filter_by(**dict(key, version=pred.snapshot_version)))
            .mappings()
            .one()
        )
        decision = (
            c.execute(select(s.decisions).filter_by(run=run, symbol=q.symbol, ts=q.ts)).mappings().first()
        )
        actual = c.execute(
            select(s.labels).filter_by(run=run, symbol=q.symbol, ts=q.ts, version=LABEL_VERSION)
        ).first()
        review = c.execute(select(s.reviews).filter_by(**key)).mappings().first()
        rows = c.execute(
            select(s.bars)
            .filter_by(run=run, symbol=q.symbol)
            .where(s.bars.c.ts.between(q.ts - 63 * M, q.ts))
            .order_by(s.bars.c.ts)
        ).all()
    window = frame(q.symbol, q.ts, snap.matrix)
    with rt.lock:
        info = rt.engine.inspect(window, baseline=q.version == rt.engine.baseline_version)
    decision_info = pred.result.get('decision_info')
    return dict(
        **info,
        actual_decision=actual.actual_decision if actual and decision_info else None,
        decision_info=decision_info,
        raw_decision=decision.decision if decision else None,
        decision=pred.result.get('decision')
        if decision_info
        else (displayed_decision(pred.event, decision.decision) if decision else None),
        decision_version=decision_info['version']
        if decision_info
        else (decision.version if decision else None),
        decision_policy=decision_info['policy'] if decision_info else (LEGACY_POLICY if decision else None),
        received_at=snap.received_at,
        created_at=pred.created_at,
        generated_at=snap.generated_at,
        window=[bar(q.ts + (i - 63) * M, v) for i, v in enumerate(snap.matrix)],
        latest=[bar(x.ts, x.values6) for x in rows],
        event_probabilities=pred.result['event_probabilities'],
        state_probabilities=pred.result['state_probabilities'],
        label_available_at=actual.available_at if actual else None,
        review=review.review if review else None,
        comment=review.comment if review else '',
    )


def review(rt: Runtime, mode: Mode | None, q: Review) -> Record:
    with write(rt.db) as c:
        key = key_of(active(c, rt, mode, q.run), q)
        if not c.scalar(select(s.predictions.c.version).filter_by(**key)):
            raise HTTPException(404, 'prediction_missing')
        put(
            c,
            s.reviews,
            [dict(**key, review=q.review, comment=q.comment, updated_at=utc_ms())],
            replace=True,
        )
    return {'ok': True}
