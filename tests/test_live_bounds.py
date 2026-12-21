from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from mock_receiver import STATES
from stack.live_bounds import direction_bounds


def test_bounds_cover_all_completions() -> None:
    rows = pd.DataFrame(
        {
            'state': ['DOWN', 'DOWN', 'UP', 'UP', 'FLAT', 'DOWN', 'FLAT', 'UP', 'FLAT'],
            'momentum': ['UP', 'FLAT', 'DOWN', 'FLAT', 'UP', 'DOWN', 'DOWN', 'UP', 'UP'],
            'actual_state': ['DOWN', 'DOWN', 'UP', 'UP', 'FLAT', None, np.nan, None, None],
        }
    )
    scores: list[tuple[float, float]] = []
    for labels in product(STATES, repeat=4):
        actual = rows.actual_state.copy()
        actual.loc[actual.isna()] = labels
        model, baseline = (
            f1_score(actual, pred, labels=STATES, average='macro', zero_division=0)
            for pred in (rows.state, rows.momentum)
        )
        scores.append((model, model - baseline))

    bounds = direction_bounds(rows)
    # For this example both intervals happen to be sharp.
    macro_f1, gain = zip(*scores, strict=True)
    assert bounds['macro_f1'] == pytest.approx([min(macro_f1), max(macro_f1)])
    assert bounds['gain'] == pytest.approx([min(gain), max(gain)])


def test_empty_and_fully_labeled_with_absent_classes() -> None:
    assert direction_bounds(pd.DataFrame()) == {'macro_f1': None, 'gain': None}
    rows = pd.DataFrame({'state': ['UP'], 'momentum': ['DOWN'], 'actual_state': ['UP']})
    bounds = direction_bounds(rows)
    assert bounds['macro_f1'] == pytest.approx([1 / 3, 1 / 3])
    assert bounds['gain'] == pytest.approx([1 / 3, 1 / 3])


def test_identical_predictions_have_zero_gain_even_with_unknowns() -> None:
    rows = pd.DataFrame({'state': STATES, 'momentum': STATES, 'actual_state': [pd.NA, 'UP', None]})
    assert direction_bounds(rows)['gain'] == [0.0, 0.0]


def test_large_gap_allows_either_predictor_to_be_perfect() -> None:
    # Each class count is two above a bin boundary. The sum of the three
    # rounded-down counts loses two bins, including at the true extrema.
    rows = pd.DataFrame(
        {'state': STATES * 2732, 'momentum': ('FLAT', 'UP', 'DOWN') * 2732, 'actual_state': None}
    )
    assert direction_bounds(rows) == {'macro_f1': [0.0, 1.0], 'gain': [-1.0, 1.0]}
