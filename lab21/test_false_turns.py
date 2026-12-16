"""Small counterexamples for timing, strict extrema and the past-only alarm count."""

import numpy as np
import pandas as pd
import pytest

from lab21.false_turns import STRIDE, UNMATCHED, barriers, history, match
from labels_v1 import MINUTE_MS, label_bars
from signals64 import extra


def test_exact_first_nearest_one_to_one() -> None:
    key = np.array([13, 11, 12, 21, 22, 23, 24], dtype=np.int64)
    calls = np.isin(key, [11, 12, 13, 21, 22, 24])
    events = np.isin(key, [12, 23])
    a, e, near = match(key, calls, events)
    # Exact blocks both neighbours. An equally close early and late alert compete for 23.
    assert a.tolist() == [UNMATCHED, UNMATCHED, 0, UNMATCHED, -1, UNMATCHED, UNMATCHED]
    assert e[events].tolist() == [0, -1]
    assert np.array_equal(near, calls)
    ar, er, nr = match(key[::-1], calls[::-1], events[::-1])
    for original, reversed_result in ((a, ar), (e, er), (near, nr)):
        np.testing.assert_array_equal(original, reversed_result[::-1])


def test_late_nearer_than_early_and_radius() -> None:
    key = np.array([20, 23, 24, 50, 55, 80, 86], dtype=np.int64)
    events = np.isin(key, [23, 55, 86])
    a, e, near = match(key, ~events, events)
    assert a[~events].tolist() == [UNMATCHED, 1, -5, UNMATCHED]
    assert e[events].tolist() == [1, -5, UNMATCHED]
    assert near[~events].tolist() == [True, True, True, False]


def test_two_events_and_one_call_never_reuse_the_call() -> None:
    key = np.array([20, 23, 26], dtype=np.int64)
    a, e, near = match(key, key == 23, key != 23)
    assert a[1] == e[2] == -3 and e[0] == UNMATCHED
    assert near.tolist() == [False, True, False]


def test_sign_symbol_history_and_empty_tracks() -> None:
    key = np.array([100, 101, 105, 106, 105 + STRIDE, 105 + 2 * STRIDE], dtype=np.int64)
    events = key > STRIDE
    a, e, near = match(key, ~events, events)
    assert np.all(a == UNMATCHED) and np.all(e == UNMATCHED) and not near.any()
    np.testing.assert_array_equal(history(key, ~events), [0, 1, 2, 2, 0, 0])
    assert history(key, (key < 105))[2] == 2  # Neither t nor future alerts change the count.
    assert not match(key, ~events, np.zeros(len(key), dtype=bool))[2].any()
    with pytest.raises(ValueError, match='unique'):
        match(key * 0, ~events, events)


@pytest.mark.parametrize('side', [-1, 1])
def test_barrier_order_retest_threshold_and_sign(side: int) -> None:
    paths = np.array(
        [
            [1, 13, 2, 3, 5],  # exactly 0.65 ATR, strict on the right
            [1, 0, 13, 2, 1],  # tie then threshold
            [13, 0, -1, 3, 5],  # threshold, then tie and break
            [1, 12, 2, 3, 5],  # only a shortfall
        ]
    )
    table = pd.DataFrame(100 + side * paths, columns=[f'next_{i}' for i in range(1, 6)])
    result = barriers(table.assign(side=side, close=100, scale=20))
    assert result.wall.tolist() == [2, 1, 0, 2]
    assert result.span.tolist() == [True, True, True, False]
    assert result.first_touch.tolist() == [0, 2, 2, 0]
    assert result.span_first.tolist() == [False, False, True, False]


@pytest.mark.parametrize('side', [-1, 1])
def test_true_extremum_rules_out_late_candidates(side: int) -> None:
    close = 100.0 + side * np.abs(np.arange(74) - 63)
    bars = pd.DataFrame(
        {
            'symbol': 'A',
            'timestamp': MINUTE_MS * np.arange(len(close)),
            'open': close,
            'high': close + 0.5,
            'low': close - 0.5,
            'close': close,
            'volume': 1,
        }
    )
    labels = label_bars(bars, cross_midnight=True)
    candidates = extra(bars, use_rd=False).side
    assert labels.turn.iloc[63] == candidates.iloc[63] == side
    assert not candidates.iloc[64:69].eq(side).any()
