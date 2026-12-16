"""Contract, timing, symmetry and point-in-time tests on public synthetic fixtures."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ds64 import read_item
from lab21.immediate import top
from lab21.path import RESULT, path_features
from lab21.selective import evaluate_group, oriented_meta, target
from lab21.shadow import Shadow
from labels_v1 import MINUTE_MS as M
from prepare import OUT

Record = dict[str, Any]


def example() -> Record:
    return json.loads((OUT / 'delivery/mock/request.json').read_text())


@pytest.fixture(scope='module')
def model() -> Shadow:
    return Shadow()


def test_reference_replay(model: Shadow) -> None:
    request = example()
    output = model.replay(request, request['generatedAt'])
    assert [r['status'] for r in output] == ['DRY_RUN', 'SKIP', 'ERROR']
    assert all(r['decision'] is None for r in output)
    assert output[0]['turn']['label'] == 'TURN_UP' and output[0]['reason'] == 'below_cut'
    fixture = json.loads((RESULT / 'demo.json').read_text())
    # CatBoost files may get a different internal identifier when refitted.
    for field in ('threshold', 'probabilityOfJointEvent'):
        assert output[0][field] == pytest.approx(fixture[0][field], abs=1e-12)
    assert output[0]['alternativeTurn']['score'] == pytest.approx(
        fixture[0]['alternativeTurn']['score'], abs=1e-12
    )


@pytest.mark.parametrize(
    ('close', 'label', 'action'),
    [(98, 'TURN_UP', 'BUY'), (102, 'TURN_DOWN', 'SELL'), (100, 'NO_TURN', None)],
)
def test_current_gate_and_repeats(model: Shadow, close: int, label: str, action: str | None) -> None:
    request = example()
    now = request['generatedAt']
    item = request['items'][0]
    item['features'][-1] = [0.0, close, close + 1, close - 0.01, close, 20.0]
    request['items'] = [item, deepcopy(item)]
    a, b = model.replay(request, now)
    assert a['turn']['label'] == label and a['decision'] == action
    assert b['status'] == 'SKIP' and b['reason'] == 'duplicate' and b['decision'] is None
    if label == 'NO_TURN':
        assert a['probabilityOfJointEvent'] is None and a['reason'] == 'no_turn'
    for row in item['features']:
        row[0] += 100
    assert model.replay(request, now)[0] == a


def test_separate_clocks(model: Shadow) -> None:
    request = example()
    now = request['generatedAt']
    request['items'][0]['features'][-1] = [0.0, 98.0, 99.0, 97.99, 98.0, 20.0]
    for d in (0, 2, 3, 5):
        row = model.replay(request, now + d * M)[0]
        prior = row['earlierEvent']
        assert prior['targetTimestamp'] == now - 3 * M
        assert prior['labelAvailableAt'] == now + 3 * M and prior['retrospective'] == (d >= 3)
        assert row['labelAvailableAt'] == now + 5 * M and row['retrospective'] == (d >= 5)
        assert row['decision'] == ('BUY' if d < 5 else None)
    for received in (now - 1, now + 5 * M + 1):
        assert model.replay(request, received)[0]['decision'] is None
    request['generatedAt'] -= 1
    assert model.replay(request, now)[0]['reason'] == 'open_bar'


def test_zero_atr_and_invalid_bars(model: Shadow) -> None:
    req = example()
    req['items'][0]['features'] = [[0.0, 10.0, 10.0, 10.0, 10.0, 0.0] for _ in range(64)]
    assert model.replay(req, req['generatedAt'])[0]['reason'] == 'zero_atr'
    req['items'][0]['features'][0][-1] = -1
    assert model.replay(req, req['generatedAt'])[0]['status'] == 'ERROR'


def test_past_observations_ignore_outside_context() -> None:
    req = example()
    now = req['generatedAt']
    bars = read_item(req['items'][0], now, now)
    context = bars.copy()
    context[['open', 'high', 'low', 'close']] *= 123.45
    full = pd.concat([context, bars, context], ignore_index=True)
    ref = path_features(bars).iloc[-1]
    assert ref.candidate == 1
    pd.testing.assert_series_equal(path_features(full).iloc[127], ref, check_names=False)
    assert np.isfinite(ref).all()


def test_joint_requires_both_and_move_accuracy_includes_opposites() -> None:
    move = np.array([1, -1, 0, 1, -1], dtype='int8')
    turn = np.array([1, 0, -1, -1, -1], dtype='int8')
    pred = np.array([1, 0, -1, -1, 0], dtype='int8')
    truth = target(move, turn)
    assert truth.tolist() == [1, 0, 0, 0, -1]
    result = evaluate_group(pd.DataFrame({'decision': move, 'turn': turn, 'joint': truth}), pred)
    assert result['move']['sign_accuracy'] == 0.5
    assert 'sign_accuracy' not in result['joint']
    assert result['joint']['hits'] == 1 and result['joint']['alarms'] == 3
    assert result['joint']['events'] == 2


def test_meta_orientation_ignores_labels() -> None:
    df = pd.DataFrame(
        {
            'side': [1, -1],
            'p_turn': [0.25, 0.25],
            'direction0': [0.1, 0.7],
            'direction2': [0.7, 0.1],
            'turn': [1, 0],
            'decision': [-1, 0],
        }
    )
    x = oriented_meta(df, False)
    np.testing.assert_array_equal(x.iloc[0], x.iloc[1])
    assert list(x) == ['p_turn', 'direction_agree', 'direction_oppose']
    with pytest.raises(ValueError):
        oriented_meta(df.assign(side=0), False)


def test_inclusive_threshold_and_unreachable_veto_quota() -> None:
    scores = np.array([0.0, 0.0, 0.2, 0.2, 0.3])
    assert top(scores, 2) == 0.2
    assert top(scores, 4) is None


def test_complete_dry_run(model: Shadow) -> None:
    req = json.loads((RESULT / 'demo-request.json').read_text())
    output = model.replay(req, req['generatedAt'])
    expected = json.loads((RESULT / 'demo.json').read_text())
    assert [row['decision'] for row in output] == [None, 'BUY', 'SELL', None, None, None, None]
    for obs, ref in zip(output, expected, strict=True):
        for key in ('status', 'decision', 'reason'):
            assert obs[key] == ref[key]
        if ref['status'] == 'DRY_RUN':
            assert obs['turn']['label'] == ref['turn']['label']
            assert obs['state']['label'] == ref['state']['label']
            assert obs['earlierEvent']['targetTimestamp'] == ref['earlierEvent']['targetTimestamp']
            if ref['probabilityOfJointEvent'] is not None:
                assert obs['probabilityOfJointEvent'] == pytest.approx(
                    ref['probabilityOfJointEvent'], abs=1e-12
                )
