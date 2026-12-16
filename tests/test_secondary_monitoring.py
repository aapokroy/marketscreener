"""Secondary counters and dashboard SQL against an isolated, migrated SQLite store."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from alembic.config import Config
from prometheus_client import REGISTRY, CollectorRegistry, Counter
from sqlalchemy import Connection, Engine, inspect

from alembic import command
from deployment.stack.check import DASHBOARDS, fixture_sql, queries
from labels_v1 import MINUTE_MS as M
from mock_receiver import SKIPS as WINDOW_SKIPS
from mock_receiver import WARMUP
from prepare import ROOT
from stack import metrics
from stack.db import Record, connect, migrate, write
from stack.runtime import Runtime
from stack.schema import labels, predictions, replay
from stack.storage import observations

T = 1_792_713_600_000
TARGET = T - 2 * M
MAIN = 'v/aaaaaaa1'
SKIPS = {
    'decision': ('no_turn', 'below_cut', 'expired_horizon'),
}


@pytest.fixture
def store() -> Iterator[Engine]:
    db = connect('sqlite:///:memory:')
    migrate(db)
    with db.begin() as c:
        # The only PostgreSQL-specific function in the secondary queries formats short version IDs.
        c.connection.driver_connection.create_function('split_part', 3, lambda v, sep, i: v.split(sep)[i])
    yield db
    db.dispose()


def panel(c: Connection, num: int, minute: int, source: str = 'api') -> list[tuple[object, ...]]:
    sql = next(sql for uid, i, sql in queries(source, minute, minute) if uid == 'ms-quality' and i == num)
    return [tuple(row) for row in c.exec_driver_sql(sql)]


def result(
    event: str | None = 'TURN_UP',
    decision: str | None = 'BUY',
    reason: str | None = None,
    *,
    late: bool = False,
    version: str = 'c/bbbbbbb2',
) -> Record:
    return {
        'confirmation': {
            'version': version,
            'target_ts': TARGET,
            'event': event,
            'reason': None if event else 'zero_atr',
            'retrospective': late,
        },
        'decision': decision,
        'decision_info': {'version': 'd/ccccccc3', 'reason': reason},
    }


def insert(
    c: Connection,
    symbol: str,
    data: Record,
    truth: str | None,
    *,
    run: str = 'api',
    version: str = MAIN,
    snapshot_version: str = MAIN,
) -> None:
    c.execute(
        predictions.insert().values(
            run=run,
            symbol=symbol,
            ts=T,
            version=version,
            snapshot_version=snapshot_version,
            result=data,
        )
    )
    if truth is not None:
        c.execute(labels.insert().values(run=run, symbol=symbol, ts=TARGET, actual_event=truth))


def test_upgrade_over_historical_rows_then_downgrade() -> None:
    db = connect('sqlite:///:memory:')
    config = Config(str(ROOT / 'alembic.ini'))
    config.attributes['engine'] = db
    command.upgrade(config, '001')
    with db.begin() as c:
        insert(c, 'old', {'decision': 'SELL'}, 'TURN_DOWN')
        insert(c, 'empty', {'confirmation': None, 'decision_info': None}, None)
        insert(c, 'baseline', result(), None, version='baseline')
    tables = inspect(db).get_table_names()
    migrate(db)
    assert inspect(db).get_table_names() == tables
    with db.begin() as c:
        assert c.exec_driver_sql('SELECT count(*) FROM ms_secondary').scalar_one() == 0
        assert c.exec_driver_sql('SELECT count(*) FROM ms_decision_quality').scalar_one() == 0
        columns = c.exec_driver_sql('SELECT * FROM ms_secondary').keys()
        assert not {'result', 'confirmation_version', 'target_ts'}.intersection(columns)
    command.downgrade(config, '003')
    assert set(inspect(db).get_view_names()) == {'ms_observations', 'ms_quality', 'ms_secondary'}
    assert 'actual_decision' in {row['name'] for row in inspect(db).get_columns('labels')}
    command.downgrade(config, '001')
    assert set(inspect(db).get_view_names()) == {'ms_observations', 'ms_quality'}
    with db.connect() as c:
        assert c.exec_driver_sql('SELECT count(*) FROM ms_quality').scalar_one() == 3
    db.dispose()


def test_target_not_request_time_and_active_replay(store: Engine) -> None:
    with store.begin() as c:
        c.execute(
            replay.insert().values(
                id=1,
                run='active',
                fingerprint='x',
                position=0,
                playing=False,
                speed=1,
                updated=T,
            )
        )
        for run, truth, action in [
            ('active', 'TURN_DOWN', 'SELL'),
            ('past', 'NO_TURN', 'NONE'),
            ('api', 'TURN_UP', 'BUY'),
        ]:
            insert(c, 'A', result(), truth, run=run)
            c.execute(
                labels.insert().values(
                    run=run, symbol='A', ts=T, actual_event='NO_TURN', actual_decision=action
                )
            )
        c.execute(labels.update().where(labels.c.ts == TARGET).values(actual_decision='SELL'))
        assert c.exec_driver_sql('SELECT count(*) FROM ms_secondary').scalar_one() == 2
        assert panel(c, 9, TARGET) == []
        assert panel(c, 9, T) == [('aaaaaaa', 'ccccccc', 0, 1, 1, 0, 0, 0, 100)]
        assert panel(c, 10, TARGET) == []
        assert panel(c, 10, T)[0][-4:] == (1, 1, 1, 1)
        assert panel(c, 10, T, 'demo')[0][-4:] == (0, 0, 0, 0)
        c.execute(replay.update().values(run='past'))
        assert panel(c, 10, T, 'demo')[0][-4:] == (0, 0, None, 0)
        c.execute(labels.delete().where(labels.c.run == 'api', labels.c.ts == TARGET))
        assert panel(c, 10, T)[0][-4:] == (1, 1, 1, 1)


def test_decision_classes_expiry_and_version_isolation(store: Engine) -> None:
    with store.begin() as c:
        for symbol, decision, reason, truth in (
            ('buy', 'BUY', None, 'BUY'),
            ('wrong', 'BUY', None, 'SELL'),
            ('extra', 'BUY', None, 'NONE'),
            ('sell', 'SELL', None, 'SELL'),
            ('no_event', None, 'no_turn', 'BUY'),
            ('low', None, 'below_cut', 'BUY'),
            ('none', None, 'no_turn', 'NONE'),
            ('late', None, 'expired_horizon', 'BUY'),
            ('unlabeled', 'SELL', None, None),
        ):
            insert(c, symbol, result(decision=decision, reason=reason), None)
            c.execute(labels.insert().values(run='api', symbol=symbol, ts=T, actual_decision=truth))
        insert(c, 'pending', result(), None)
        # Both head version and primary version distinguish rows. Historical outputs lack a decision ID.
        other = result(decision=None, reason='no_turn')
        other['decision_info']['version'] = 'd/ddddddd4'
        insert(c, 'other', other, None)
        c.execute(labels.insert().values(run='api', symbol='other', ts=T, actual_decision='NONE'))
        insert(c, 'buy', result(), None, version='v/eeeeeee5', snapshot_version='v/eeeeeee5')
        insert(c, 'buy', {'decision': 'SELL'}, None, version='v/history', snapshot_version='v/history')
        rows = panel(c, 10, T)
        assert rows[:4] == [
            ('aaaaaaa', 'ccccccc', 'BUY + SELL', 7, 5, 4, 2, 0.5, 0.4, 0.4444),
            ('aaaaaaa', 'ccccccc', 'BUY', 7, 3, 3, 1, 0.3333, 0.3333, 0.3333),
            ('aaaaaaa', 'ccccccc', 'SELL', 7, 2, 1, 1, 1, 0.5, 0.6667),
            ('aaaaaaa', 'ccccccc', 'NONE', 7, 2, 3, 1, 0.3333, 0.5, 0.4),
        ]
        assert len(rows) == 12
        assert rows[4] == ('aaaaaaa', 'ddddddd', 'BUY + SELL', 1, 0, 0, 0, None, None, 0)
        assert rows[7] == ('aaaaaaa', 'ddddddd', 'NONE', 1, 1, 1, 1, 1, 1, 1)
        assert rows[8] == ('eeeeeee', 'ccccccc', 'BUY + SELL', 1, 1, 1, 1, 1, 1, 1)
        assert panel(c, 9, T)[0][3] == 9  # Expired windows are excluded.


def test_signed_f1_missing_maturity_skips_and_decision_denominator(store: Engine) -> None:
    with store.begin() as c:
        insert(c, 'hit', result(), 'TURN_UP')
        insert(c, 'wrong', result('TURN_DOWN', 'SELL'), 'TURN_UP')
        insert(c, 'miss', result('NO_TURN', None, 'no_turn'), 'TURN_DOWN')
        insert(c, 'fp', result('TURN_UP', None, 'below_cut'), 'NO_TURN')
        insert(c, 'none', result('NO_TURN', None, 'no_turn'), 'NO_TURN')
        insert(c, 'pending', result('TURN_UP', None, 'below_cut'), None)
        insert(c, 'zero', result(None, None, 'zero_atr'), 'TURN_UP')
        insert(c, 'late', result('TURN_UP', None, 'expired_horizon', late=True), 'TURN_UP')
        other = result('NO_TURN', None, 'no_turn', version='c/ddddddd4')
        other.pop('decision_info')
        insert(c, 'other', other, 'NO_TURN')
        assert panel(c, 9, T) == [('aaaaaaa', 'ccccccc', 1, 6, 1, 1, 4, 1, 33.33)]


def counters() -> dict[tuple[str, str], float]:
    counts = {}
    for family, field, groups in (
        ('ms_secondary_skips_total', 'reason', SKIPS),
        (
            'ms_predictions_total',
            'label',
            {'decision': ('BUY', 'SELL', 'NONE')},
        ),
    ):
        for task, registered in groups.items():
            for value in registered:
                n = REGISTRY.get_sample_value(family, {'task': task, field: value})
                assert n is not None
                counts[task, value] = n
    return counts


def test_skip_reasons_visible_before_first_request(store: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    registry = CollectorRegistry()
    windows = Counter('ms_windows', 'Validation and acceptance', ['status', 'reason'], registry=registry)
    monkeypatch.setattr(metrics, 'windows', windows)
    Runtime(store, 'minimal')
    for reason in {*WINDOW_SKIPS, *WARMUP, 'duplicate', 'warmup'}:
        labels = {'status': 'SKIP', 'reason': reason}
        assert registry.get_sample_value('ms_windows_total', labels) == 0
    skipped = {'status': 'SKIP', 'reason': 'model_delay_exceeded'}
    with write(store) as c:
        observations(c, 'api', [{'symbol': 'A'}], [skipped], [T], [T])
    assert registry.get_sample_value('ms_windows_total', skipped) == 1


def test_publish_on_commit_and_do_not_count_a_duplicate(store: Engine) -> None:
    replies = [
        result(),
        result('TURN_DOWN', 'SELL'),
        result('NO_TURN', None, 'below_cut'),
        result(None, None, 'no_turn'),
        result('TURN_UP', None, 'expired_horizon', late=True),
    ]
    for row in replies:
        row.update(status='OK', predicted_turn_event='NO_TURN', predicted_turn_state='NEUTRAL')
    replies.append({'status': 'SKIP', 'reason': 'duplicate'})
    items = [
        {'symbol': str(i), 'windowEndTimestamp': T, 'features': [[0, 1, 1, 1, 1, 1]]}
        for i in range(len(replies))
    ]
    times = [T + M] * len(items)
    before = counters()
    with pytest.raises(ValueError, match='rollback'), write(store) as c:
        observations(c, 'api', items, replies, times, times)
        raise ValueError('rollback')
    assert counters() == before
    with write(store) as c:
        observations(c, 'api', items, replies, times, times)
        assert counters() == before
    for key, value in counters().items():
        assert value - before[key] == (2 if key == ('decision', 'NONE') else 1)


def test_secondary_graphs_cover_registered_reasons() -> None:
    panels = json.loads((DASHBOARDS / 'service.json').read_text())['panels']
    expressions = [target['expr'] for panel in panels for target in panel['targets']]
    for task, reasons in SKIPS.items():
        assert any('ms_predictions_total' in q and f'task="{task}"' in q for q in expressions)
        for reason in reasons:
            assert any(
                'ms_secondary_skips_total' in q and f'task="{task}",reason="{reason}"' in q
                for q in expressions
            )
    assert 'WITH ms_secondary' in fixture_sql()
