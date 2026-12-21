"""Synthetic API predictions in an isolated SQLite database, without candles or model artifacts."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy import Engine, create_engine

from continuous_data import LABEL_VERSION
from labels_v1 import MINUTE_MS as M
from stack import live_evaluation
from stack import schema as s
from stack.live_evaluation import evaluate_live


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    monkeypatch.setattr(live_evaluation, 'utc_ms', lambda: 10 * M)
    engine = create_engine('sqlite://')
    s.metadata.create_all(engine)
    yield engine
    engine.dispose()


def add(
    db: Engine,
    minute: int,
    symbol: str = 'A',
    *,
    state: str = 'FLAT',
    actual: str = 'FLAT',
    event: str | None = 'NO_TURN',
    truth: str | None = 'NO_TURN',
    action: str | None = None,
    outcome: str | None = 'NONE',
    reason: str = 'no_turn',
    latency: int = 0,
    run: str = 'api',
    version: str = 'main',
    label: str | None = LABEL_VERSION,
) -> None:
    key = {'run': run, 'symbol': symbol, 'ts': minute * M}
    result = {'decision': action, 'decision_reason': reason, 'price': 123.456}
    with db.begin() as c:
        c.execute(
            s.snapshots.insert(), dict(**key, version='main', received_at=(minute + 1) * M, matrix=[])
        )
        c.execute(
            s.predictions.insert(),
            dict(
                **key,
                version=version,
                snapshot_version='main',
                event=event,
                state=state,
                created_at=(minute + 1) * M + latency,
                result=result,
            ),
        )
        if label:
            c.execute(
                s.labels.insert(),
                dict(
                    **key,
                    version=label,
                    actual_state=actual,
                    actual_event=truth,
                    decision_5m=outcome,
                    available_at=(minute + 6) * M,
                ),
            )


def test_strict_sign_and_minute_and_equal_symbol_weights(db: Engine) -> None:
    add(
        db,
        0,
        state='UP',
        actual='UP',
        event='TURN_UP',
        truth='TURN_UP',
        action='BUY',
        outcome='BUY',
        reason='signal',
    )
    add(
        db,
        1,
        state='UP',
        actual='DOWN',
        event='TURN_DOWN',
        truth='TURN_UP',
        action='SELL',
        outcome='BUY',
        reason='signal',
    )
    add(db, 2, state='DOWN', actual='DOWN', truth='TURN_DOWN', outcome='SELL')
    add(db, 0, 'B')
    report: dict[str, Any] = evaluate_live(db, 'main', M, 4 * M)
    assert '123.456' not in json.dumps(report, allow_nan=False)
    assert report['symbols'] == 2
    assert evaluate_live(db, 'main', M, 4 * M, symbols={'B'})['predictions'] == 1
    assert evaluate_live(db, 'main', M, 4 * M, symbols=set())['predictions'] == 0
    assert report['direction']['macro_f1'] == pytest.approx(7 / 9)
    for key in ('turn', 'decision'):
        score = report[key]
        assert score['windows'] == 4
        assert score['hits'] == score['false_positives'] == score['symbols_covered'] == 1
        assert score['signals'] == 2 and score['opportunities'] == 3
        assert score['precision'] == 1 / 2 and score['recall'] == 1 / 3
        assert score['ticker_fp_hour'] == 10  # (60/3 + 0/1) / 2


def test_label_availability_and_zero_atr(db: Engine) -> None:
    add(db, 0, event=None, truth=None, outcome=None, reason='zero_atr')
    add(db, 1, truth=None, outcome=None)  # ATR changed in the revised history.
    add(db, 2, event='TURN_UP', reason='below_threshold')
    add(db, 3, label='obsolete')
    add(db, 4, label=None)
    add(db, 5, event='TURN_UP', action='BUY', reason='signal', label=None)
    report: dict[str, Any] = evaluate_live(db, 'main', M, 7 * M)
    assert report['prospective'] == 6
    assert report['zero_atr'] == report['pending'] == 1
    assert report['overdue_unlabeled'] == 2
    assert report['labeled'] == report['direction']['windows'] == 3
    assert report['direction']['macro_f1'] == pytest.approx(1 / 3)
    assert report['turn']['precision'] == 0
    score = report['decision']
    assert score['eligible'] == 5
    assert score['unknown'] == score['windows'] == score['issued'] == 1
    assert score['coverage'] == score['issued_rate'] == 1 / 5
    assert score['signals'] == 0
    assert score['precision'] is score['recall'] is None


def test_receipt_boundaries_creation_deadline_and_primary_only(db: Engine) -> None:
    add(db, 0)
    add(db, 1, latency=M - 1)
    add(db, 2, latency=M)
    add(db, 3, latency=5 * M)
    add(db, 4, latency=-1)
    add(db, 5, run='demo')
    add(db, 6, version='baseline')
    add(db, 7)
    full = evaluate_live(db, 'main', 2 * M, 8 * M)
    assert full['predictions'] == 4 and full['prospective'] == 2
    assert full['expired'] == full['invalid_time'] == 1
    strict = evaluate_live(db, 'main', 2 * M, 8 * M, max_latency_ms=M)
    assert strict['prospective'] == strict['over_latency'] == 1
    empty: dict[str, Any] = evaluate_live(db, 'baseline', 0, 10 * M)
    assert empty['predictions'] == 0
    assert empty['direction']['macro_f1'] is empty['turn']['ticker_fp_hour'] is None
    assert empty['decision']['issued_rate'] is None
    json.dumps(empty, allow_nan=False)


def test_fixed_label_cutoff_also_applies_to_subsets(db: Engine) -> None:
    add(db, 0)
    add(db, 1)
    for symbols in (None, {'A'}):
        report = evaluate_live(db, 'main', 0, 4 * M, symbols=symbols, as_of_ms=6 * M)
        assert report['labeled'] == report['pending'] == 1
        assert report['turn']['windows'] == report['direction']['windows'] == 1
        assert report['decision']['windows'] == 1
