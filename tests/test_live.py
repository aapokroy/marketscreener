"""A synthetic minute feed, a real scoring engine and a private test database."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import httpx
import pytest

from check_period import envelope, synthetic
from features import inside_window
from labels_v1 import MINUTE_MS as M
from stack import live, live_evaluation, live_report, storage
from stack.live_report import momentum
from window64 import COLUMNS


def test_live_first_forecast_and_delayed_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bars = synthetic('S', 96)
    start = int(bars.timestamp.iat[63]) + M
    now = start - 1_000
    slots: list[int] = []

    def advance(seconds: float) -> None:
        nonlocal now
        assert seconds >= 0
        now += round(seconds * 1000)

    def upstream(req: httpx.Request) -> httpx.Response:
        assert req.method == 'GET'
        assert str(req.url) == str(httpx.URL(live.URL, params=live.PARAMS))
        i = (now - start) // M
        slots.append(i)
        if i == 2:
            return httpx.Response(503)
        if i == 3:
            return httpx.Response(200, json={'bad': 'invalid'})
        if i == 1:
            i = 0
        packet = envelope(bars.iloc[i : i + 64])
        packet['items'][0]['rdProvenance'] = {'source': 'test'}
        return httpx.Response(200, json=packet)

    for module in (live, live_evaluation, storage):
        monkeypatch.setattr(module, 'utc_ms', lambda: now)
    monkeypatch.setattr(live, 'time', SimpleNamespace(sleep=advance))
    monkeypatch.delenv('MS_MAX_DELAY_MS', raising=False)
    with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
        live.collect(tmp_path, client, 12)
        with pytest.raises(FileExistsError):
            live.collect(tmp_path, client, 12)
    assert slots == list(range(12 + live.TAIL))
    logs = [json.loads(line) for line in (tmp_path / 'polls.jsonl').read_text().splitlines()]
    assert logs[1]['outcomes'] == {'duplicate': 1}
    assert logs[2]['http'] == 503 and logs[3]['error'] == 'ValueError'
    assert all('features' not in line for line in logs)
    pilot = json.loads((tmp_path / 'first-10m.json').read_text())
    assert pilot['predictions'] == pilot['labeled'] == 7
    final = json.loads((tmp_path / 'final.json').read_text())
    assert final['start_ms'] == start and final['end_ms'] == start + 12 * M
    assert final['labeled'] == final['before_next_close']['labeled'] == 9
    assert final['direction']['windows'] == 9
    assert final['turn']['windows'] == final['decision']['windows'] == 9
    assert json.loads((tmp_path / 'finished.json').read_text())['reason'] == 'complete'
    monkeypatch.setattr('sys.argv', ['stack.live_report', str(tmp_path), '--watch'])
    live_report.main()
    assert not (tmp_path / 'final.md').exists()
    monkeypatch.setattr('sys.argv', ['stack.live_report', str(tmp_path)])
    live_report.main()
    assert not (tmp_path / 'first-10m.md').exists()
    assert (tmp_path / 'final.md').exists()
    details = json.loads((tmp_path / 'final-details.json').read_text())
    assert details['momentum_n'] == details['committed_before_next_close'] == 9
    assert sum(c['labeled'] for c in details['cohorts'].values()) == 9
    analysis = details['analysis']
    assert analysis['availability']['clean_polls'] == 9
    assert analysis['availability']['total']['exits'] == 0
    assert analysis['direction']['bounds']['macro_f1'] == pytest.approx(
        [final['direction']['macro_f1']] * 2
    )
    assert analysis['direction']['state'] == pytest.approx(final['direction']['macro_f1'])
    assert 'Доступность по времени суток' in (tmp_path / 'final.md').read_text()
    assert json.loads((tmp_path / 'final.json').read_text()) == final
    assert (tmp_path / 'latest.md').read_bytes() == (tmp_path / 'final.md').read_bytes()


def test_momentum_uses_october_feature_with_no_future() -> None:
    bars = synthetic('S', 84)
    frames = [bars.iloc[i : i + 64] for i in range(20)] + [synthetic('ZERO', 64)]
    expected = []
    for frame in frames:
        m = inside_window(frame).mom_5.iat[-1]
        expected.append('UP' if m >= 1 else 'DOWN' if m <= -1 else 'FLAT')
    assert set(expected) == {'UP', 'DOWN', 'FLAT'}
    assert momentum([frame[COLUMNS].values.tolist() for frame in frames]) == expected


@pytest.mark.parametrize('status', [301, 401, 403, 429])
def test_no_redirect_or_retry(status: int) -> None:
    def blocked(req: httpx.Request) -> httpx.Response:
        assert req.url.host == 'ms.2eng.ru'
        return httpx.Response(status, headers={'location': 'https://invalid.example/'})

    receiver = create_autospec(live.Runtime, instance=True)
    with httpx.Client(transport=httpx.MockTransport(blocked)) as client:
        assert live.request_once(client, receiver) == {'http': status}
    receiver.receive.assert_not_called()


def test_http_failure_leaves_no_final_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text='private response body')

    now = 70 * M

    def advance(seconds: float) -> None:
        nonlocal now
        now += round(seconds * 1000)

    monkeypatch.setattr(live, 'utc_ms', lambda: now)
    monkeypatch.setattr(live, 'time', SimpleNamespace(sleep=advance))
    monkeypatch.delenv('MS_MAX_DELAY_MS', raising=False)
    with (
        httpx.Client(transport=httpx.MockTransport(denied)) as client,
        pytest.raises(RuntimeError, match='http_or_contract_failure'),
    ):
        live.collect(tmp_path, client, 10)
    assert not (tmp_path / 'final.json').exists()
    assert not (tmp_path / 'first-10m.json').exists()
    assert json.loads((tmp_path / 'finished.json').read_text())['reason'] == 'http_or_contract_failure'
    log = (tmp_path / 'polls.jsonl').read_text()
    assert json.loads(log)['http'] == 401
    assert 'private response body' not in log
