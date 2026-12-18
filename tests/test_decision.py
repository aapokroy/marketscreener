"""Independent checks of the five-minute alert policy and the fitted artifact."""

from __future__ import annotations

import json
from math import exp
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from decision_study import candidates, compare, cutoff
from prepare import ROOT
from stack.decision import MODEL, Decision


def test_training_serving_orientation() -> None:
    sample = pd.DataFrame(
        {
            'turn': [1, -1, 1, -1, 0, 1],
            'target': [1, 1, 0, -1, 1, 9],
            'down': [0.61] * 6,
            'up': [0.14] * 6,
            'prob': [0.33] * 6,
            'sign_prob': [0.75] * 6,
        }
    )
    alerts = candidates(sample)
    assert alerts.index.tolist() == [0, 1, 2, 3]
    assert alerts.hit.tolist() == [True, False, False, True]
    assert alerts.event_along.tolist() == pytest.approx([0.2475, 0.0825] * 2)
    assert alerts.state_against.tolist() == [0.61, 0.14] * 2
    policy = Decision()
    for side, event, action in [(1, 'TURN_UP', 'BUY'), (-1, 'TURN_DOWN', 'SELL')]:
        row: dict[str, Any] = {
            'turn_score': 2.6,
            'predicted_turn_event': event,
            'state_probabilities': {'DOWN': 0.61, 'FLAT': 0.25, 'UP': 0.14},
            'event_probabilities': {'TURN_DOWN': 0.0825, 'NO_TURN': 0.67, 'TURN_UP': 0.2475},
        }
        sample_row = alerts.loc[alerts.turn.eq(side)].iloc[0]
        a, b, c, d = policy.coef
        z = (
            policy.intercept
            + a * 2.6
            + b * sample_row.event_along
            + c * sample_row.state_along
            + d * sample_row.state_against
        )
        r = policy.predict(row)
        assert r['decision_probability'] == pytest.approx(1 / (1 + exp(-z)))
        assert r['decision'] == (action if r['decision_probability'] >= policy.threshold else None)


def test_inclusive_cutoff_and_rejections(tmp_path: Path) -> None:
    doc = json.loads(MODEL.read_text())
    doc.update(coef=[0.0, 0.0, 0.0, 0.0], intercept=0.0, threshold=0.5)
    model = tmp_path / 'decision.json'
    model.write_text(json.dumps(doc))
    p = Decision(model)
    assert p.predict({'predicted_turn_event': None})['decision_reason'] == 'zero_atr'
    assert p.predict({'predicted_turn_event': 'NO_TURN'})['decision'] is None
    info = {
        'turn_score': 2.0,
        'event_probabilities': {'TURN_DOWN': 0.4},
        'state_probabilities': {'UP': 0.2, 'DOWN': 0.1},
    }
    assert p.predict(dict(info, predicted_turn_event='TURN_DOWN'))['decision'] == 'SELL'
    repacked = p.base.partition('/')[0] + '/repacked'
    assert p.joint_version(repacked) != p.joint_version(p.base)
    with pytest.raises(ValueError, match='incompatible_decision_base'):
        p.joint_version('another-model')
    doc['features'].reverse()
    model.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='invalid_decision_model'):
        Decision(model)


def test_validation_budget_respects_ties() -> None:
    values = pd.Series([0.1, 0.2, 0.2, 0.4])
    assert values.ge(cutoff(values, 0.5)).sum() == 1


def test_daily_comparison_uses_the_matching_candidate_scores() -> None:
    rows = pd.DataFrame({'symbol': 'A', 'turn': [1, 0, -1, 1], 'target': [1, -1, 0, 9]}, index=[4, 7, 8, 9])
    ranks = pd.DataFrame({'decision': [0.1, 0.9, 0.5]}, index=[8, 2, 4])
    cuts = {'decision': 0.5}
    result = compare(rows, ranks, cuts)['decision']
    assert result['windows'] == 3
    assert result['signals'] == result['hits'] == 1
    assert result['recall_candidates'] == 1
    assert result['recall'] == 0.5
    empty = compare(rows.loc[[7]], ranks, cuts)['decision']
    assert empty['signals'] == 0
    assert empty['recall_candidates'] is None
    assert empty['ap_candidates'] is None


def test_frozen_experiment() -> None:
    report = json.loads((ROOT / 'experiment/validation/decision-results.json').read_text())
    assert report['model'] == json.loads(MODEL.read_text())
    r = report['evaluation']['0.25']['decision']
    assert r['windows'] == 1955670
    assert r['signals'] == r['buy']['count'] + r['sell']['count'] == 52593
    assert r['false'] == r['wrong_sign'] + r['flat'] == 31355
    assert r['hits'] == r['buy']['hits'] + r['sell']['hits'] == 21238
    for key in ('windows', 'opportunities', 'signals', 'hits', 'wrong_sign', 'flat'):
        assert r[key] == sum(day['decision'][key] for day in report['by_day'].values())
    assert r['recall'] == pytest.approx(r['hits'] / r['opportunities'])
