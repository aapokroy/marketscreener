"""Integration with real models and temporary SQLite. No outbound traffic or wall-clock sleeps."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from check_period import envelope, synthetic
from labels_v1 import MINUTE_MS as M
from mock_receiver import MockReceiver
from stack import analytics, api, runtime, storage
from stack import schema as s
from stack.db import Record, write
from stack.evaluator import evaluate
from stack.tape import load_tape


@dataclass
class Clock:
    ms: int

    def now(self) -> int:
        return self.ms


@pytest.fixture
def clock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Clock:
    monkeypatch.setenv('MS_DATABASE_URL', 'sqlite:///' + str(tmp_path / 'market.db'))
    monkeypatch.setenv('MS_MODE', 'minimal')
    monkeypatch.setenv('MS_MAX_DELAY_MS', str(5 * M))
    monkeypatch.delenv('MS_TAPE', raising=False)
    frozen = Clock(envelope(synthetic('001', 64))['generatedAt'])
    for module in (api, runtime, storage, analytics):
        monkeypatch.setattr(module, 'utc_ms', frozen.now)
    return frozen


@pytest.fixture
def client(clock: Clock) -> Iterator[TestClient]:
    with TestClient(api.create_app()) as app:
        yield app


def post(client: TestClient, packet: Record) -> list[Record]:
    response = client.post('/predict', json=packet)
    assert response.status_code == 200, response.text
    return response.json()


def rows(client: TestClient, version: str, symbol: str = '001', **params: int) -> list[Record]:
    r = client.get('/api/series', params={'symbol': symbol, 'version': version, **params})
    assert r.status_code == 200, r.text
    return r.json()['rows']


def detail(client: TestClient, key: Record) -> Record:
    r = client.get('/api/detail', params=key)
    assert r.status_code == 200, r.text
    return r.json()


def test_contract_and_boundaries(client: TestClient, clock: Clock) -> None:
    assert client.get('/health').json() == {'status': 'OK'}
    ready = client.get('/ready').json()
    assert ready['status'] == 'READY' and ready['max_delay_ms'] == 5 * M
    assert ready['output_contract'] == 'marketscreener-mock-1m-v3'
    assert client.get('/api/meta').json()['symbols'] == []
    assert client.post('/api/replay', json={'action': 'play'}).status_code == 422
    assert client.post('/internal/tick').status_code == 404
    assert client.post('/predict', content='{}').status_code == 415
    assert (
        client.post('/predict', content='{', headers={'content-type': 'application/json'}).status_code
        == 400
    )
    assert client.post('/predict', json={'items': [{}] * 1025}).status_code == 413
    good = envelope(synthetic('001', 64))
    now = clock.ms
    for bad in [
        {},
        {**good, 'generatedAt': now + 1},
        {**good, 'featureColumns': good['featureColumns'][::-1]},
    ]:
        assert client.post('/predict', json=bad).status_code == 422
    for generated, delay, reason in [
        (-1, 500, 'open_bar'),
        (0, 5 * M + 1, 'model_delay_exceeded'),
        (0, 14 * M + 1, 'stale_data'),
    ]:
        clock.ms = now + delay
        (result,) = post(client, {**good, 'generatedAt': now + generated})
        assert (result['status'], result['reason']) == ('SKIP', reason)
        assert 'event_probabilities' not in result
    assert rows(client, ready['model_version']) == []
    item = good['items'][0]
    inactive = {'symbol': 'WAIT', 'state': 'WARMUP', 'reason': 'gap_detected'}
    broken = {**item, 'windowStartTimestamp': item['windowStartTimestamp'] - M}
    zero = envelope(synthetic('ZERO', 64))['items'][0]
    clock.ms = now + 5 * M
    packet = {**good, 'items': [None, inactive, broken, zero, item, item]}
    out = post(client, packet)
    assert [r['status'] for r in out] == ['ERROR', 'SKIP', 'ERROR', 'OK', 'OK', 'SKIP']
    assert [r.get('reason') for r in out] == [
        'invalid_item',
        'gap_detected',
        'gap_or_invalid_bounds',
        None,
        None,
        'duplicate',
    ]
    assert out[3]['event_reason'] == 'zero_atr'
    assert out[3]['event_probabilities'] is out[3]['predicted_turn_event'] is None
    assert set(out[3]['state_probabilities']) == {'SELL_HOLD', 'NEUTRAL', 'BUY_HOLD'}
    assert out[3]['predicted_turn_state'] in out[3]['state_probabilities']
    assert out[4]['decision_reason'] == 'expired' and out[4]['decision'] is None
    assert out[4]['decision_threshold'] == ready['decision_threshold']
    assert out[4]['decision_model_version'] == ready['decision_model_version']
    assert all('decision' not in r for r in out if r['status'] != 'OK')
    with closing(MockReceiver()) as reference:
        engine = client.app.state.runtime.engine
        assert reference.model_version == engine.version
        original = reference.score_envelope(good, now_ms=clock.ms)[0]
        assert out[4] == original
    assert all('processingId' not in r for r in out if r['status'] != 'OK')
    assert 'ms_windows_total' in client.get('/metrics').text


def test_revisions_shap_and_process_restart(clock: Clock) -> None:
    packet = envelope(synthetic('001', 64))
    with TestClient(api.create_app()) as client:
        (first,) = post(client, packet)
        version = first['model_version']
        key = {'symbol': '001', 'version': version, 'ts': first['windowEndTimestamp']}
        initial = detail(client, key)
        assert initial['window'] == initial['latest']
        assert initial['gate']
        assert len(initial['window']) == 64
        logit = initial['base_values']['event'] + sum(initial['shap']['event'].values())
        assert 1 / (1 + math.exp(-logit)) == pytest.approx(1 - first['event_probabilities']['NO_TURN'])
        assert 'rd_value' not in initial['features']
        clock.ms += 100
        revised = deepcopy(packet)
        revised['generatedAt'] = clock.ms
        last = revised['items'][0]['features'][-1]
        last[0] += 0.5
        last[4] = last[3]
        assert post(client, revised)[0]['reason'] == 'duplicate'
        after = detail(client, key)
        for field in (
            'window',
            'features',
            'shap',
            'event_probabilities',
            'state_probabilities',
            'decision',
            'decision_probability',
            'decision_reason',
            'decision_threshold',
            'decision_model_version',
            'received_at',
        ):
            assert after[field] == initial[field]
        assert after['latest'][-1]['close'] == last[4] != first['price']
        assert after['latest'][-1]['rd'] == last[0]
        series = rows(client, version, limit=1)
        assert series[0]['revised'] and series[0]['event'] == first['predicted_turn_event']
    with TestClient(api.create_app()) as restarted:
        assert post(restarted, packet)[0]['reason'] == 'duplicate'
        assert detail(restarted, key)['latest'] == after['latest']


@pytest.mark.parametrize(('symbol', 'i', 'side'), [('DEMO1', 87, 'BUY'), ('DEMO2', 111, 'SELL')])
@pytest.mark.parametrize('delay', [-1, 0])
def test_decision_expiry_at_creation(
    client: TestClient,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    symbol: str,
    i: int,
    side: str,
    delay: int,
) -> None:
    bars = load_tape(None)[symbol]
    packet = envelope(bars.iloc[i - 63 : i + 1])
    t = int(bars.timestamp.iat[i])
    clock.ms = t + M + 250
    created = t + 6 * M + delay
    with monkeypatch.context() as patch, closing(MockReceiver(clock_ms=lambda: created)) as mock:
        patch.setattr(storage, 'utc_ms', lambda: created)
        (out,) = post(client, packet)
        assert [out] == mock.score_envelope(packet, now_ms=clock.ms)
        for duplicate in (post(client, packet), mock.score_envelope(packet, now_ms=clock.ms)):
            assert duplicate[0]['reason'] == 'duplicate' and 'decision' not in duplicate[0]
    assert out['generatedAt'] == t + M and out['receivedAt'] == clock.ms and out['createdAt'] == created
    assert out['predicted_turn_event'] == ('TURN_UP' if side == 'BUY' else 'TURN_DOWN')
    if delay < 0:
        assert out['decision'] == side and out['decision_reason'] == 'signal'
        assert out['decision_probability'] >= out['decision_threshold']
    else:
        assert out['decision'] is out['decision_probability'] is None
        assert out['decision_reason'] == 'expired'
    key = {'symbol': symbol, 'ts': t, 'version': out['model_version']}
    saved = detail(client, key)
    assert saved['decision'] == out['decision'] and saved['decision_reason'] == out['decision_reason']
    assert saved['actual_decision'] is None
    clock.ms = t + 6 * M
    post(client, envelope(bars.iloc[i - 58 : i + 6]))
    saved = detail(client, key)
    assert saved['actual_decision'] in ('BUY', 'SELL', 'NONE')
    assert saved['decision_available_at'] == t + 6 * M
    with client.app.state.runtime.db.connect() as c:
        assert c.scalar(text('SELECT count(*) FROM ms_decision_quality')) == int(delay < 0)


def test_decision_error_does_not_claim_id(
    client: TestClient, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    packet = envelope(synthetic('001', 64))

    def failed(item: Record) -> Record:
        raise ValueError('bad model')

    with closing(MockReceiver()) as mock:
        with monkeypatch.context() as patch:
            patch.setattr(client.app.state.runtime.engine.decision, 'predict', failed)
            patch.setattr(mock.decision, 'predict', failed)
            (error,) = post(client, packet)
            assert [error] == mock.score_envelope(packet, now_ms=clock.ms)
            assert error['reason'] == 'model_error' and 'decision' not in error
            assert client.get('/api/meta').json()['symbols'] == []
        (ok,) = post(client, packet)
        assert ok['status'] == 'OK' and [ok] == mock.score_envelope(packet, now_ms=clock.ms)


def test_round_trip_revision_in_one_packet(client: TestClient) -> None:
    packet = envelope(synthetic('001', 64))
    original = packet['items'][0]
    change = deepcopy(original)
    before, after = original['features'][-1], change['features'][-1]
    after[0] += 1
    after[4] = after[3]
    results = post(client, {**packet, 'items': [original, change, original]})
    assert [r.get('reason') for r in results] == [None, 'duplicate', 'duplicate']
    last = rows(client, results[0]['model_version'], limit=1)[0]
    assert last['revised'] and last['close'] == results[0]['price']
    with client.app.state.runtime.db.connect() as c:
        edits = c.execute(select(s.revisions).order_by(s.revisions.c.id)).all()
        assert [(r.before, r.after) for r in edits] == [(before, after), (after, before)]


def test_clock_regresses_before_publication(
    client: TestClient, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    packet = envelope(synthetic('001', 64))
    with monkeypatch.context() as patch:
        patch.setattr(storage, 'utc_ms', lambda: clock.ms - 1)
        result = post(client, packet)[0]
        assert result['status'] == 'ERROR' and result['reason'] == 'invalid_clock'
    with client.app.state.runtime.db.connect() as c:
        for table in (s.bars, s.revisions, s.snapshots, s.predictions, s.deliveries):
            assert c.execute(select(table)).first() is None
    assert post(client, packet)[0]['status'] == 'OK'


def test_older_revision_cannot_roll_back_identical_refresh(client: TestClient, clock: Clock) -> None:
    packet = envelope(synthetic('001', 64))
    generated = clock.ms
    clock.ms += 500
    (first,) = post(client, {**packet, 'generatedAt': generated + 1})
    assert post(client, {**packet, 'generatedAt': generated + 3})[0]['reason'] == 'duplicate'
    packet['items'][0]['features'][-1][4] -= 0.01
    assert post(client, {**packet, 'generatedAt': generated + 2})[0]['reason'] == 'duplicate'
    (row,) = rows(client, first['model_version'], limit=1)
    assert row['close'] == first['price'] and not row['revised']


def test_delayed_label_and_price_correction(client: TestClient, clock: Clock) -> None:
    # The trough at 23:58 is confirmed only after five more consecutive closes.
    bars = synthetic('001', 78)
    t = int(bars.timestamp.iloc[72])
    clock.ms = t + M
    (first,) = post(client, envelope(bars.iloc[9:73]))
    key = {'symbol': '001', 'ts': t, 'version': first['model_version']}
    before = detail(client, key)
    assert before['label_available_at'] is None
    assert before['actual_decision'] is before['decision_available_at'] is None
    clock.ms = t + 3 * M
    (second,) = post(client, envelope(bars.iloc[11:75]))
    assert 'confirmation' not in second
    clock.ms = t + 5 * M
    post(client, envelope(bars.iloc[13:77]))
    assert rows(client, key['version'], limit=1, end=t)[0]['actual_event'] is None
    assert detail(client, key)['label_available_at'] is None
    clock.ms = t + 6 * M + 7500
    packet = envelope(bars.iloc[14:78])
    post(client, packet)
    confirmed = detail(client, key)
    assert confirmed['label_available_at'] == clock.ms
    assert confirmed['decision_available_at'] == clock.ms
    assert confirmed['actual_decision'] == 'BUY'
    # The target can be outside the displayed slice, even while the issue bar is still pending.
    visible = rows(client, key['version'], limit=1, end=t + 2 * M)[0]
    assert visible['actual_event'] is None
    assert rows(client, key['version'], limit=1, end=t)[0]['actual_event'] == 'TURN_UP'
    assert confirmed['window'] == before['window']
    assert confirmed['latest'][-1]['ts'] == t
    assert confirmed['event_probabilities'] == before['event_probabilities']
    assert all(row['actual_event'] is None for row in rows(client, key['version'], limit=5))
    clock.ms += 1000
    packet['generatedAt'] = clock.ms
    packet['items'][0]['features'][-5][1:5] = [100.0] * 4
    assert post(client, packet)[0]['reason'] == 'duplicate'
    assert rows(client, key['version'], limit=1, end=t)[0]['actual_event'] == 'NO_TURN'
    after = detail(client, key)
    assert after['label_available_at'] == clock.ms
    assert after['actual_decision'] == 'BUY'  # Scored independently of the event label.
    clock.ms += 1000
    packet['generatedAt'] = clock.ms
    packet['items'][0]['features'][-1][1:5] = [100.0] * 4
    assert post(client, packet)[0]['reason'] == 'duplicate'
    after = detail(client, key)
    assert after['actual_decision'] == 'SELL'
    assert after['decision_available_at'] == clock.ms
    assert after['decision'] == first['decision']
    assert rows(client, key['version'], limit=1, end=t)[0]['actual_decision'] == 'SELL'
    with client.app.state.runtime.db.connect() as c:
        row = c.execute(text('SELECT * FROM ms_decision_quality')).one()
    assert row.version == key['version'] and row.actual_decision == 'SELL'
    assert row.decision == (first['decision'] or 'NONE')


def test_demo_clock_notes_and_isolation(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('MS_MODE', 'demo')
    app = api.create_app()
    with TestClient(app) as c:
        meta = c.get('/api/meta').json()
        primary, second = meta['versions']
        symbol = meta['symbols'][0]
        cursor = meta['replay']['cursor']
        assert not meta['replay']['playing']
        assert c.get('/api/meta?mode=api').json()['symbols'] == []
        assert c.get('/api/series', params={'symbol': symbol, 'version': 'absent'}).status_code == 404
        visible = rows(c, primary, symbol)
        assert visible[-1]['ts'] == cursor
        assert visible[-6]['actual_event'] is not None
        assert all(r['actual_event'] is None for r in visible[-5:])
        assert any(r['revised'] for r in visible)
        key = {'version': primary, 'symbol': symbol, 'ts': cursor}
        assert c.get('/api/detail', params={**key, 'ts': cursor + M}).status_code == 404
        note = {**key, 'review': 'unsure', 'comment': 'Проверить форму отскока'}
        for bad in [{**note, 'review': 'other'}, {**note, 'comment': 'x' * 2001}]:
            assert c.post('/api/review', json=bad).status_code == 422
        assert c.post('/api/review', json=note).json() == {'ok': True}
        assert detail(c, key)['comment'] == note['comment']
        assert detail(c, {**key, 'version': second})['review'] is None
        assert c.get('/api/detail', params={**key, 'mode': 'api'}).status_code == 404
        assert rows(c, primary, symbol, limit=1)[0]['review'] == 'unsure'
        assert c.post('/api/review', json={**key, 'review': None}).status_code == 200
        cleared = detail(c, key)
        assert cleared['review'] is None and cleared['comment'] == ''
        assert c.post('/api/review', json={**note, 'review': 'correct'}).status_code == 200
        assert rows(c, primary, symbol, limit=1)[0]['review'] == 'correct'
        assert c.post('/api/replay', json={'action': 'speed', 'speed': 31}).status_code == 422

        def control(action: str, **kwargs: float) -> Record:
            r = c.post('/api/replay', json={'action': action, **kwargs})
            assert r.status_code == 200, r.text
            return r.json()['replay']

        assert control('speed', speed=4)['speed'] == 4
        assert control('play')['playing']
        clock.ms += 1000
        assert c.post('/internal/tick').status_code == 200
        assert control('pause')['cursor'] == cursor + 4 * M
        clock.ms += 5000
        c.post('/internal/tick')
        assert control('step')['cursor'] == cursor + 5 * M
        with write(app.state.runtime.db) as conn:
            evaluate(conn)
        assert detail(c, key)['label_available_at'] == cursor + 6 * M
        assert rows(c, primary, symbol, limit=1)[0]['ts'] == cursor + 5 * M
        assert control('restart')['cursor'] == cursor
        assert c.get('/api/meta').json()['run'] != meta['run']
        assert detail(c, key)['review'] is None


def test_delayed_worker_ignores_non_price_revisions(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('MS_MODE', 'demo')
    app = api.create_app()
    with TestClient(app) as c:
        meta = c.get('/api/meta').json()
        key = {
            'version': meta['versions'][0],
            'symbol': meta['symbols'][0],
            'ts': meta['replay']['start'] + 63 * M,
        }
        # The close at index 68 is revised at 69. The first two labels mature together.
        assert detail(c, key)['label_available_at'] == key['ts'] + 7 * M
        key['ts'] += M
        assert detail(c, key)['label_available_at'] == key['ts'] + 6 * M
        bars = synthetic('001', 78)
        clock.ms = int(bars.timestamp.iloc[72]) + M
        (first,) = post(c, envelope(bars.iloc[9:73]))
        packet = envelope(bars.iloc[14:78])
        expected = clock.ms = int(bars.timestamp.iloc[-1]) + M
        post(c, packet)
        clock.ms += 2 * M
        packet['generatedAt'] = clock.ms
        packet['items'][0]['features'][-1][0] += 0.1
        packet['items'][0]['features'][-2][5] += 10
        assert post(c, packet)[0]['reason'] == 'duplicate'
        with write(app.state.runtime.db) as conn:
            evaluate(conn)
        params = {
            'symbol': '001',
            'version': first['model_version'],
            'ts': first['windowEndTimestamp'],
            'mode': 'api',
        }
        assert detail(c, params)['label_available_at'] == expected


def test_stale_tab_cannot_overwrite_new_run(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('MS_MODE', 'demo')
    app = api.create_app()
    with TestClient(app) as c:
        old = c.get('/api/meta').json()
        symbol = old['symbols'][0]
        version = old['versions'][0]
        lookup = {'run': old['run'], 'symbol': symbol, 'version': version}
        key = {**lookup, 'ts': old['replay']['cursor']}
        assert c.get('/api/series', params=lookup).status_code == 200
        assert c.get('/api/detail', params=key).status_code == 200
        new = c.post('/api/replay', json={'action': 'restart'}).json()
        assert old['run'] != new['run']
        assert c.post('/api/review', json={**key, 'review': 'wrong'}).status_code == 409
        assert c.get('/api/detail', params=key).status_code == 409
        assert c.get('/api/series', params=lookup).status_code == 409
        assert detail(c, {**key, 'run': new['run']})['review'] is None


def test_bad_engineered_features_are_local_to_an_item(client: TestClient) -> None:
    packet = envelope(synthetic('A', 64))
    good = packet['items'][0]
    bad = deepcopy(good)
    bad['symbol'] = 'BAD'
    bad['features'][-1][2] = bad['features'][-1][4] = 1e80
    packet['items'] = [good, bad, {**good, 'symbol': '007'}, {**bad, 'symbol': 'BAD2'}]
    a, error, b, error2 = post(client, packet)
    assert a['status'] == b['status'] == 'OK'
    assert a['state_probabilities'] == b['state_probabilities']
    assert a['event_probabilities'] == b['event_probabilities']
    assert error['reason'] == error2['reason'] == 'invalid_features'
    assert client.get('/api/meta').json()['symbols'] == ['007', 'A']


def test_model_failure_never_creates_a_prediction(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    app = api.create_app()
    with TestClient(app) as c:
        packet = envelope(synthetic('001', 64))
        packet['items'].append({'state': 'WARMUP', 'reason': 'stale_data'})

        def fail(*args: object, **kwargs: object) -> None:
            raise RuntimeError('private model details')

        with monkeypatch.context() as patch:
            patch.setattr(app.state.runtime.engine, 'pair', fail)
            failed, skip = post(c, packet)
            assert failed['status'] == 'ERROR' and failed['reason'] == 'model_error'
            assert 'private' not in str(failed)
            assert skip['status'] == 'SKIP'
            assert c.get('/api/meta').json()['symbols'] == []
        assert post(c, packet)[0]['status'] == 'OK'


def test_primary_has_decision_and_comparison_stays_independent(
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('MS_MODE', 'demo')
    with TestClient(api.create_app()) as c:
        meta = c.get('/api/meta').json()
        primary, comparison = meta['versions']
        eligible = 0
        for symbol in meta['symbols']:
            for version in [primary, comparison]:
                data = rows(c, version, symbol)
                assert any(row['state'] for row in data)
                assert all(row['actual_decision'] is None for row in data[-5:])
                for row in data:
                    if not row['state']:
                        assert row['decision_reason'] is None
                    elif version == comparison:
                        assert row['decision_reason'] == 'not_applicable'
                        assert row['decision'] is row['decision_model_version'] is None
                    else:
                        assert row['decision_model_version']
                        assert row['decision_reason'] in (
                            'signal',
                            'below_threshold',
                            'no_turn',
                            'zero_atr',
                        )
                        assert (row['decision'] is not None) == (row['decision_reason'] == 'signal')
                        if row['actual_decision'] is not None and row['decision_reason'] != 'zero_atr':
                            eligible += 1
        with c.app.state.runtime.db.connect() as db:
            assert db.scalar(text('SELECT count(*) FROM ms_decision_quality')) == eligible > 0


def test_upgrade_preserves_old_run_and_resumes_existing_tape(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('MS_MODE', 'demo')
    with TestClient(api.create_app()) as client:
        rt = client.app.state.runtime
        rt.control('step')
        rt.control('speed', 3.5)
        old = client.get('/api/meta').json()
        digest = sha256(str(rt.versions).encode())
        for symbol, bars in rt.tape.items():
            digest.update(symbol.encode())
            digest.update(pd.util.hash_pandas_object(bars, index=False).to_numpy().tobytes())
        with write(rt.db) as c:
            c.execute(s.replay.update().values(fingerprint=digest.hexdigest()))
    with TestClient(api.create_app()) as client:
        new = client.get('/api/meta').json()
        assert new['run'] != old['run'] and new['replay'] == old['replay']
        with client.app.state.runtime.db.connect() as c:
            assert set(c.scalars(select(s.predictions.c.run).distinct())) == {old['run'], new['run']}
    with TestClient(api.create_app()) as client:
        assert client.get('/api/meta').json() == new


def test_upgrade_keeps_legacy_labels_separate_from_five_minute_returns() -> None:
    from alembic.config import Config
    from sqlalchemy import create_engine

    from alembic import command
    from prepare import ROOT

    db = create_engine('sqlite://')
    config = Config(str(ROOT / 'alembic.ini'))
    config.attributes['engine'] = db
    command.upgrade(config, '006')
    with db.begin() as c:
        c.execute(text("INSERT INTO labels(run,symbol,ts,actual_decision) VALUES ('api','T',0,'BUY')"))
    command.upgrade(config, 'head')
    with db.begin() as c:
        assert c.execute(text('SELECT actual_decision,decision_5m FROM labels')).one() == ('BUY', None)
        assert c.scalar(text('SELECT count(*) FROM ms_decision_quality')) == 0
    command.downgrade(config, '006')
    with db.connect() as c:
        assert c.scalar(text('SELECT actual_decision FROM labels')) == 'BUY'
    db.dispose()


def test_reconcile_export_by_symbol_and_utc_minute(clock: Clock, tmp_path: Path) -> None:
    from datetime import UTC, datetime
    from zipfile import ZipFile

    from stack.reconcile import reconcile

    app = api.create_app()
    with TestClient(app) as c:
        data = synthetic('001', 78)
        # One snapshot crosses midnight. The incomplete copy must not create fabricated comparisons.
        clock.ms = int(data.timestamp.iloc[-1]) + M
        packet = envelope(data.iloc[-64:])
        first = packet['items'][0]
        packet['items'] = [first, {**first, 'symbol': '002'}, {**first, 'symbol': '003'}]
        out = post(c, packet)
        assert [o['status'] for o in out] == ['OK'] * 3
        key = {'symbol': '001', 'version': out[0]['model_version'], 'ts': out[0]['windowEndTimestamp']}
        before = detail(c, key)
        archive = tmp_path / 'daily.zip'
        data.loc[data.index[-1], 'rd_value'] += 10
        data.loc[data.index[-1], 'close'] = (
            data.low.iloc[-1] if data.close.iloc[-1] != data.low.iloc[-1] else data.high.iloc[-1]
        )
        data.loc[data.index[-2], 'volume'] += 1
        data.loc[data.index[-1], 'volume'] += 1
        with ZipFile(archive, 'w') as z:
            day = datetime.fromtimestamp(key['ts'] / 1000, tz=UTC).date()
            for date, part in data.groupby(pd.to_datetime(data.timestamp, unit='ms', utc=True).dt.date):
                z.writestr(f'raw/{date}/001.csv', part.to_csv(index=False))
                z.writestr(
                    f'raw/{date}/002.csv',
                    part.drop(index=data.index[-2], errors='ignore')
                    .assign(symbol='002')
                    .to_csv(index=False),
                )
        rt = app.state.runtime
        with rt.db.connect() as conn:
            result = reconcile(conn, rt.engine, archive, day)['counts']
        assert result['windows'] == 3 and result['compared'] == 1
        assert result['missing_window'] == 2 and result['missing_rows'] == 65
        assert result['changed_rd_rows'] == 1
        assert result['changed_last_ohlcv'] == 1 and result['changed_earlier_ohlcv'] == 1
        assert result['changed_ohlcv_rows'] == 2
        # A flat revision removes Turn, but Direction is still comparable.
        flat = synthetic('ZERO', 78).assign(symbol='001')
        with ZipFile(archive, 'w') as z:
            for date, part in flat.groupby(pd.to_datetime(flat.timestamp, unit='ms', utc=True).dt.date):
                z.writestr(f'raw/{date}/001.csv', part.to_csv(index=False))
        with rt.db.connect() as conn:
            revised = reconcile(conn, rt.engine, archive, day)['counts']
        assert revised['revised_to_skip'] == 1
        assert revised['event_flips'] == 0
        assert revised['state_flips'] == revised['either_flips'] == 1
        assert detail(c, key) == before


def test_db_rollback_leaves_no_receipt_or_success_counter(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prometheus_client import REGISTRY
    from sqlalchemy.exc import SQLAlchemyError

    packet = envelope(synthetic('009', 64))

    def delivered() -> float:
        sample = REGISTRY.get_sample_value('ms_delivery_total', {'status': 'mock_accepted'})
        assert sample is not None
        return sample

    def fail(*args: object, **kwargs: object) -> None:
        raise SQLAlchemyError('private database details')

    initial = delivered()
    with monkeypatch.context() as patch:
        # Fail after the primary forecast and receipt have been staged.
        patch.setattr(runtime, 'evaluate', fail)
        r = client.post('/predict', json=packet)
        assert r.status_code == 503 and 'private' not in r.text
        assert delivered() == initial
    assert client.get('/api/meta').json()['symbols'] == []
    assert post(client, packet)[0]['status'] == 'OK'
    assert post(client, packet)[0]['reason'] == 'duplicate'
    assert delivered() == initial + 1


def test_release_checks_contract_and_accepts_repacked_models(tmp_path: Path) -> None:
    import json

    from prepare import ROOT

    (tmp_path / 'manifests').mkdir()
    manifest = json.loads((ROOT / 'manifests/model-manifest.json').read_text())
    path = tmp_path / 'manifests/model-manifest.json'
    manifest.pop('files', None)
    path.write_text(json.dumps(manifest))
    family = manifest['model_version'].partition('/')[0]
    runtime.verify_release(tmp_path, f'{family}/repacked')
    with pytest.raises(ValueError, match='incompatible_release'):
        runtime.verify_release(tmp_path, 'other')
    for field in ['label_version', 'schema', 'output_contract']:
        path.write_text(json.dumps({**manifest, field: 'other'}))
        with pytest.raises(ValueError, match='incompatible_release'):
            runtime.verify_release(tmp_path, manifest['model_version'])


def test_replay_uses_live_contract_and_virtual_clock(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('MS_MODE', 'demo')
    packets: list[Record] = []
    original = runtime.envelope_time

    def validate(body: Record, now: int) -> int:
        assert body['generatedAt'] == now
        packets.append(body)
        return original(body, now)

    monkeypatch.setattr(runtime, 'envelope_time', validate)
    with TestClient(api.create_app()) as client:
        meta = client.get('/api/meta').json()
        packet = packets[-1]
        clock.ms = packet['generatedAt']
        assert meta['replay']['cursor'] + M == clock.ms
        answers = post(client, packet)
        for answer in answers:
            assert answer['status'] == 'OK'
            replay = rows(client, meta['versions'][0], answer['symbol'], limit=1)[0]
            assert replay['ts'] == answer['windowEndTimestamp']
            assert replay['event'] == answer['predicted_turn_event']
            assert replay['decision'] == answer['decision']
            assert replay['decision_reason'] == answer['decision_reason']
            assert replay['decision_probability'] == answer['decision_probability']
            from mock_receiver import EXTERNAL

            assert EXTERNAL[replay['state']] == answer['predicted_turn_state']
