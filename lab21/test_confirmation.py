"""Regression cases for delayed publication, using single-window inference as the oracle."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ds64 import DSModel, one_anchor
from lab21.confirmation import Confirmation, Policy, bounce, bounds, calibrate, calls, metrics, score
from labels_v1 import DAY_MS, HISTORY, label_bars
from labels_v1 import MINUTE_MS as M


def sample(t: int) -> pd.DataFrame:
    close = 100 + np.arange(HISTORY + 5) * 0.01
    close[63:] = [98, 99, 100, 99, 99, 100]
    return pd.DataFrame(
        {
            'symbol': 'A',
            'timestamp': t + np.arange(-63, 6) * M,
            'rd_value': 0.0,
            'open': close,
            'high': close + 0.2,
            'low': close - 0.2,
            'close': close,
            'volume': 10.0,
        }
    )


@pytest.mark.parametrize('t', [10 * DAY_MS - M, 10 * DAY_MS - 6 * M])
def test_exact_support_and_window_parity(t: int) -> None:
    raw = sample(t)
    labels = label_bars(raw, cross_midnight=True)
    assert labels.turn.notna().sum() == 1
    assert labels.turn.iloc[63] == 1
    assert labels.label_available_timestamp.iloc[63] == t + 6 * M
    models = [DSModel('turn', aligned=d == 0, delay=d) for d in (0, 1, 2)]
    anchor = one_anchor(raw.iloc[:64], 0).assign(ts=t, next_1=99.0, next_2=100.0)
    scores = score(anchor, models).iloc[0]
    for delay, method in enumerate(('aligned', 'ml1', 'ml2')):
        start, end, issue = bounds(t, delay)
        window = raw.loc[raw.timestamp.between(start, end)].reset_index(drop=True)
        assert len(window) == HISTORY and issue == t + (1 + delay) * M
        assert issue < labels.label_available_timestamp.iloc[63]
        result = models[delay].predict(window)
        assert result['windowEndTimestamp'] == end
        assert result['eventTimestamp'] == t
        assert scores[method] == pytest.approx(result['probabilities'][2], abs=1e-12)
    # At t+2 reproduce the earlier gate without reading the first two bars of the t window.
    short = one_anchor(raw.iloc[2:66].reset_index(drop=True), 2).assign(ts=t)
    recomputed = score(short, models).iloc[0]
    for method in ('ml1', 'ml2', 'rule1', 'rule2', 'blend'):
        assert scores[method] == pytest.approx(recomputed[method], abs=1e-12)


def test_ties_and_retest_disqualify_both_signs() -> None:
    df = pd.DataFrame(
        {
            'side': [1, -1, 1, -1],
            'scale': [2.0] * 4,
            'close': [10.0] * 4,
            'next_1': [11.0, 9.0, 10.0, 8.0],
            'next_2': [12.0, 10.0, 11.0, 11.0],
        }
    )
    np.testing.assert_array_equal(bounce(df, 1), [0.5, 0.5, 0.0, 1.0])
    np.testing.assert_array_equal(bounce(df, 2), [1.0, 0.0, 0.0, 0.0])


def test_early_alert_survives_late_rejection_and_is_not_counted_twice() -> None:
    data = pd.DataFrame(
        {
            'ml1': [0.9, 0.9, 0.1, 0.1],
            'ml2': [0.0, 0.9, 0.9, 0.0],
            'truth': [False, True, True, False],
        }
    )
    policy = Policy('adaptive', 0.8, 0.8)
    issued, early = calls(data, policy)
    assert issued.tolist() == [True, True, True, False]
    assert early.tolist() == [True, True, False, False]
    stats = metrics(data, 10, policy)
    assert stats['tp'] == 2 and stats['alerts'] == 3
    assert stats['false_per_1000'] == 100
    assert stats['mean_extra_minutes'] == pytest.approx(4 / 3, abs=1e-4)


def test_validation_recall_includes_ties_and_counts_remaining_positives_only() -> None:
    frame = pd.DataFrame(
        {
            'ml1': [0.8, 0.7, 0.7, 0.3, 0.9],
            'ml2': [0.95, 0.84, 0.93, 0.87, 0.0],
            'truth': [True, True, True, True, False],
        }
    )
    assert calibrate(frame, 'ml1', 0.5) == Policy('ml1', 0.7)
    assert calibrate(frame, 'adaptive', 0.5) == Policy('adaptive', 0.93, 0.8)


@pytest.mark.parametrize('fold', ['early', 'late'])
@pytest.mark.parametrize('delay', [1, 2])
def test_confirmation_prediction_matches_offline_gate(fold: str, delay: int) -> None:
    t = 10 * DAY_MS - M
    head = Confirmation(delay=delay, fold=fold)
    models = [DSModel('turn', fold=fold, aligned=d == 0, delay=d) for d in (0, 1, 2)]
    up = sample(t)
    down = up.copy()
    down[['open', 'high', 'low', 'close']] = 200.0 - up[['open', 'low', 'high', 'close']].to_numpy()
    retest = up.copy()
    retest.loc[64, ['open', 'high', 'low', 'close']] = [98.0, 98.2, 97.8, 98.0]
    examples = (up, down, retest)
    rows = pd.concat(
        [
            one_anchor(raw.iloc[:64], 0).assign(ts=t, next_1=raw.close.iat[64], next_2=raw.close.iat[65])
            for raw in examples
        ],
        ignore_index=True,
    )
    p = score(rows, models)[f'ml{delay}'].to_numpy()
    predictions = np.where(p >= head.threshold, rows.side, 0)
    assert predictions.tolist() == [1, -1, 0]
    for i, raw in enumerate(examples):
        result = head.predict(raw.iloc[delay : delay + 64])
        assert result['targetTimestamp'] == result['eventTimestamp'] == t
        assert result['windowEndTimestamp'] == t + delay * M
        assert result['closedAt'] == t + (delay + 1) * M
        assert result['delayMinutes'] == delay
        assert result['score'] == pytest.approx(p[i], abs=1e-12)
        assert result['prediction'] == predictions[i]
        assert result['event'] == ('TURN_UP', 'TURN_DOWN', 'NO_TURN')[i]
    with pytest.raises(ValueError, match='expected_64_bars'):
        head.predict(up)
    with pytest.raises(ValueError, match='invalid observed UTC minutes'):
        head.predict(up.drop(index=31).iloc[:64])
