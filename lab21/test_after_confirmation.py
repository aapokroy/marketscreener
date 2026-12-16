"""Synthetic support, time-origin and denominator checks for post-confirmation diagnostics."""

import numpy as np
import pandas as pd
import pytest

from lab21.after_confirmation import distribution, outcomes, summarize
from labels_v1 import DAY_MS, label_bars
from labels_v1 import MINUTE_MS as M


def example(side: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = 10 * DAY_MS - M
    c = np.full(71, 100.0)
    c[63:] += side * np.array([-2, -1, 1, 0, -1, -1, -1, 0])
    raw = pd.DataFrame(
        {
            'symbol': 'A',
            'timestamp': t + np.arange(-63, 8) * M,
            'high': c + 0.5,
            'low': c - 0.5,
            'close': c,
        }
    )
    # A range spike at t must not affect any of the three thresholds.
    raw.loc[63, 'high'] = 250.0
    anchor = pd.DataFrame(
        {
            'symbol': ['A'],
            'ts': [t],
            'side': [side],
            'scale': [1.0],
            'close': [c[63]],
            'next_5': [c[68]],
        },
        index=[19],
    )
    return raw, anchor


@pytest.mark.parametrize('side', [-1, 1])
def test_true_turn_can_be_opposite_after_confirmation(side: int) -> None:
    raw, frame = example(side)
    labels = label_bars(raw, cross_midnight=True)
    assert labels.turn.iat[63] == side
    y = outcomes(frame, raw.sample(frac=1, random_state=10))
    # Both +/- one ATR are inclusive. At one minute the displacement is zero.
    assert y.loc[19].tolist() == [1, 0, -1]
    changed = raw.copy()
    changed.loc[70, ['high', 'close', 'low']] += 2 * side
    assert label_bars(changed, cross_midnight=True).turn.iat[63] == side
    assert outcomes(frame, changed).loc[19].tolist() == [1, 0, 1]


@pytest.mark.parametrize('pos', [0, 18, 69, 70])
def test_paired_support_rejects_gaps_and_other_symbols(pos: int) -> None:
    raw, frame = example()
    assert outcomes(frame, raw.drop(pos)).empty
    raw.loc[pos, 'symbol'] = 'another'
    assert outcomes(frame, raw).empty


def test_conditioning_keeps_neutral_in_rates_only() -> None:
    alarms = pd.DataFrame(
        {
            'truth': [True, False, True, False],
            'd0': [1, -1, 0, 1],
            'd2': [0, 1, 1, -1],
        }
    )
    summary = summarize(alarms, 2)
    assert summary['all_alerts']['from_issue']['same_rate'] == 0.5
    assert summary['all_alerts']['from_issue']['accuracy_given_move'] == pytest.approx(2 / 3)
    assert summary['true_turn_alerts']['from_issue']['accuracy_given_move'] == 1
    assert summary['false_turn_alerts']['from_issue']['accuracy_given_move'] == 0.5
    assert distribution(np.zeros(3, dtype='int8'))['accuracy_given_move'] is None
    aligned = summarize(alarms, 0)
    assert all(v['from_t'] == v['from_issue'] for v in aligned.values())
