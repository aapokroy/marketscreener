"""Decision parity between replay and the deployed service."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from check_period import synthetic
from labels_v1 import MINUTE_MS as M
from stack import frozen, secondary
from stack.engine import Engine
from stack.secondary import DECISION_POLICY, Secondary
from threshold_study.freeze import freeze
from threshold_study.validation import decision_scores


@pytest.fixture(scope='module')
def engine() -> Engine:
    return Engine()


@pytest.fixture(scope='module')
def model(engine: Engine) -> Secondary:
    return Secondary(engine)


def block(start: int) -> pd.DataFrame:
    raw = synthetic('001', 64 + start)
    return raw.iloc[start:].copy()


def test_against_validation_scores(engine: Engine, model: Secondary) -> None:
    raw = synthetic('001', 600)
    windows = [raw.iloc[i : i + 64] for i in range(len(raw) - 63)]
    primary = engine.predict(windows)
    results = model.predict(windows, primary)
    live = pd.DataFrame(
        [
            {
                'i': i,
                'p_turn': max(r['event_probabilities']['TURN_DOWN'], r['event_probabilities']['TURN_UP']),
                'side': 1 if r['predicted_turn_event'] == 'TURN_UP' else -1,
                'direction0': r['state_probabilities']['DOWN'],
                'direction2': r['state_probabilities']['UP'],
            }
            for i, r in enumerate(primary)
            if r and r['predicted_turn_event'] != 'NO_TURN'
        ]
    ).set_index('i')
    scores = decision_scores('late', live).joint
    for i, r in enumerate(results):
        assert r and set(r) == {'decision_info', 'decision'}
        info = r['decision_info']
        assert info['version'] == model.decision_version
        assert info['policy'] == DECISION_POLICY == 'joint-1m-p225'
        assert info['label_available_at'] == windows[i].timestamp.iloc[-1] + 6 * M
        if i not in scores.index:
            assert r['decision'] is info['threshold'] is info['score'] is None
            assert info['reason'] == 'no_turn'
        else:
            action = 'BUY' if live.side[i] == 1 else 'SELL'
            assert info['threshold'] == model.decision_cuts[action]
            assert info['score'] == pytest.approx(scores[i], abs=1e-12)
            assert r['decision'] == (action if scores[i] >= info['threshold'] else None)
    assert {r['decision'] for r in results if r} == {'BUY', 'SELL', None}
    assert model.predict(windows[::-1], primary[::-1]) == results[::-1]
    assert model.predict([synthetic('ZERO', 64)], [None]) == [None]
    assert model.predict([], []) == []


def test_side_specific_inclusive_thresholds(
    engine: Engine, model: Secondary, monkeypatch: pytest.MonkeyPatch
) -> None:
    windows = [block(i) for i in range(6)]
    primary = engine.predict(windows)
    side = np.array([1, -1] * 3, dtype=np.int8)
    cuts = np.array([model.decision_cuts['BUY'], model.decision_cuts['SELL']])
    values = np.concatenate([cuts, np.nextafter(cuts, 0), np.repeat(cuts.mean(), 2)])
    monkeypatch.setattr(model, '_decide', lambda rows, indices: (side, values))
    assert [r['decision'] for r in model.predict(windows, primary) if r] == [
        'BUY',
        'SELL',
        None,
        None,
        'BUY',
        None,
    ]


def test_frozen_validation_choice() -> None:
    assert json.loads(frozen.PATH.read_text()) == {fold: freeze(fold) for fold in ('early', 'late')}


def test_wrong_batch_or_version_rejected(engine: Engine, model: Secondary) -> None:
    w = block(3)
    with pytest.raises(ValueError, match='misaligned_windows'):
        model.predict([w], [])
    with pytest.raises(ValueError, match='incompatible_primary'):
        model.predict([w], engine.predict([w], baseline=True))
    gap = w.copy()
    gap.loc[gap.index[1], 'timestamp'] += M
    with pytest.raises(ValueError, match='invalid_window'):
        model.predict([gap], engine.predict([w]))


def test_verify_models_and_policy(
    engine: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(secondary, '_LAB', tmp_path)
    (tmp_path / 'late_select_joint.cbm').write_bytes(b'wrong')
    with pytest.raises(ValueError, match='decision_hash_mismatch'):
        Secondary(engine)
    policy = json.loads(frozen.PATH.read_text())
    policy['late']['policy']['cuts']['joint']['BUY'] = 0.01
    path = tmp_path / 'service-model.json'
    path.write_text(json.dumps(policy))
    monkeypatch.setattr(frozen, 'PATH', path)
    with pytest.raises(ValueError, match='incompatible_service_policy'):
        Engine()


def test_missing_buy_threshold_does_not_publish(
    engine: Engine, model: Secondary, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = block(0)
    primary = engine.predict([w])
    assert primary[0]
    primary[0]['predicted_turn_event'] = 'TURN_UP'
    monkeypatch.setattr(model, 'decision_cuts', {'SELL': 0.15})
    result = model.predict([w], primary)[0]
    assert result and result['decision'] is None
    assert result['decision_info']['reason'] == 'no_threshold'
